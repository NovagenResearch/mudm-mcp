"""Region reads of a 2D point layer: count the points of a box from the files whose tiles overlap it.

A level-wide count (``spatial.count_features`` over ``index.get_index``) reads the geometry of every file of a
level once. A transcript layer has billions of points, so that read is refused. This module answers a region
from the tiling instead: ``tile_table`` holds each file's tile range (from its footer statistics, read once
per level and cached), and a count reads the files whose range overlaps the box and no others. Where a file
holds several row groups the table has the tile range of each, and the read fetches the row groups that
overlap the box.

The tile grid is the one the catalog's 2D pipeline uses: the world is the raster's pixel grid (its tile size x
2**its max zoom, from 0, the same on both axes), and a tile of zoom z is that side / 2**z. A point is stored
in the tile that holds it; one near a tile edge is stored in the neighbouring tile too, so a count keeps one
row per ``feature_id``. The grid is checked against the data before it is used (``tile_table``): every point
of one file must lie within ``TOLERANCE`` of a tile side of its tile. The same tolerance grows the box when
its tiles are picked, so a point stored as that check allows is always read.

The read answers only where it gives the count the level's feature index would give, and steps aside
otherwise (``count_points`` lists the cases). It reads the selected files again on every call; nothing but the
tile table is cached.
"""
from __future__ import annotations

import json
import math
import queue
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import cost, index, levels
from .catalog_client import CatalogClient
from .levels import Level

if TYPE_CHECKING:
    import pyarrow as pa

TOLERANCE = 0.25   # of a tile side: how far outside its tile a stored point may lie (the tiler's buffer is 1/64)


def tile_um(descriptor: dict, zoom: int) -> float | None:
    """The side of a tile of ``zoom`` in micrometres: the raster asset's ``tile_size`` x 2**``max_zoom`` pixels,
    times the pixel size (the descriptor's scale), divided by 2**``zoom``. ``None`` when the descriptor lacks
    any of the three."""
    raster = next((a for a in descriptor.get("assets") or [] if a.get("role") == "raster"), None)
    scale = next((t["scale"][0] for t in (descriptor.get("multiscale") or {}).get("coordinateTransformations") or []
                  if t.get("type") == "scale" and t.get("scale")), None)
    try:
        side = float(raster["tile_size"]) * 2 ** int(raster["max_zoom"]) * float(scale)
    except (TypeError, KeyError, ValueError):
        return None
    return side / 2 ** int(zoom) if math.isfinite(side) and side > 0 else None


def tile_range(box_um: list[float], tile: float, zoom: int) -> tuple[int, int, int, int] | None:
    """``(x first, x last, y first, y last)``: the tiles of ``zoom`` that overlap ``box_um`` (``[xmin, ymin,
    xmax, ymax]``) grown by ``TOLERANCE`` of a tile side, clipped to the grid; ``None`` when none does."""
    last = 2 ** int(zoom) - 1
    grow = TOLERANCE * tile
    out = []
    for lo, hi in ((box_um[0], box_um[2]), (box_um[1], box_um[3])):
        first, final = math.floor((lo - grow) / tile), math.floor((hi + grow) / tile)
        if first > last or final < 0:
            return None
        out += [max(first, 0), min(final, last)]
    return tuple(out)


TILE_COLUMNS = ["part", "n_rows", "footer_bytes", "tx_min", "tx_max", "ty_min", "ty_max", "point_bytes",
                "tags_bytes", "groups"]
GROUP_COLUMNS = ["n_rows", "tx_min", "tx_max", "ty_min", "ty_max", "point_bytes", "tags_bytes"]   # of one row group
TILE_WORKERS = 32             # concurrent footer reads (live: 280 footers a second, against 80 with 8)
FOOTER_FETCH_BYTES = 20_000   # what one footer read fetches over HTTP: the footer and about 17 kB around it
UNSPLIT_SHARE = 0.5           # of a level's bytes: files that a one-tile box reads this much of are not split by tile
SKIPPED_SHARE = 0.1           # of a read's estimate: a read by tag whose files do not fit the limit whole and that
                              # skips row groups holding more does not read ahead
_TILE_UM, _FACTOR, _GRID, _TAG_KEYS = b"mudm:tile_um", b"mudm:um_per_unit", b"mudm:grid", b"mudm:tag_keys"
_POINT_COLUMNS = ("tile_x", "tile_y", "feature_id", "positions")


def tile_table(client: CatalogClient, level: Level, confirm_large: bool = False) -> pa.Table | dict | None:
    """The tile range of every file of ``level`` (``TILE_COLUMNS``, one row per file in ``level.parts`` order):
    its rows, its footer size, the smallest and largest ``tile_x`` and ``tile_y`` it holds (from the footer
    statistics; null for a file that has rows and no statistics) and the compressed bytes of the columns a
    region read fetches (``point_bytes``: tiles, ids and positions; ``tags_bytes``). ``groups`` lists the same
    for each row group of the file (``GROUP_COLUMNS``), in file order: a read fetches the row groups whose tiles
    overlap the box, so the size of a read is estimated from them.

    ``None``, with nothing read, when the descriptor does not give the tile grid (``tile_um``). Otherwise the
    cached table, else one built from every footer of the level and cached. A remote build passes the size gate
    on ``FOOTER_FETCH_BYTES`` per file.

    The table also carries a verdict on whether the level can be read by region (``grid_holds``). The ranges
    alone settle it when they rule a region read out (``_layout``). Otherwise the file whose tiles reach farthest
    from the origin is read once (its tiles, ids, positions and tags; a remote read passes the size gate on
    their bytes): every row must be one vertex inside its tile and every id must have one position
    (``_points_verdict``), and the tag keys of that file are noted (``tag_keys``). A ``needs_confirmation``
    result of either gate is returned unchanged; when the second gate refuses, the ranges stay cached without
    a verdict and the next call checks the grid without reading the footers again."""
    tile = tile_um(client.descriptor(level.dataset_id), level.zoom)
    if tile is None:
        return None
    path = levels.level_file(client, level, "tiles")
    table = _cached(path, _stamp(level, tile))
    if table is not None:
        cost.add(0, "cache")
    else:
        if not level.local:
            n = len(level.parts)
            refused = levels.gate(n * FOOTER_FETCH_BYTES, confirm_large, kept=True, options=[],
                                  what=f"the footers of zoom {level.zoom} of {level.dataset_id} "
                                       f"({levels.files_phrase(n)}), read once to learn which tiles each file holds,")
            if refused is not None:
                return refused
        con = levels.connect(level)
        try:
            table = _read_ranges(con, level)
        finally:
            cost.close(con)
        if level.local:
            cost.add(0, "cache")
        else:
            cost.add(sum(table["footer_bytes"].to_pylist()), "remote", estimated=True)
        table = table.replace_schema_metadata(_stamp(level, tile))
        levels.write_atomic(table, path)
    if _GRID in (table.schema.metadata or {}):
        return table
    verdict, keys = _layout(table), []
    if verdict is None:
        far = max((r for r in table.to_pylist() if r["n_rows"]), key=lambda r: r["tx_max"] + r["ty_max"])
        est = far["footer_bytes"] + far["point_bytes"] + far["tags_bytes"]
        if not level.local:
            refused = levels.gate(est, confirm_large, kept=True, options=[],
                                  what=f"one file of zoom {level.zoom} of {level.dataset_id} ({far['part']}), "
                                       "read once to check the tile grid of the level,")
            if refused is not None:
                return refused
        verdict, keys = _check_grid(level, far["part"], tile)
        if level.local:
            cost.add(0, "cache")
        else:
            cost.add(est, "remote", estimated=True)
    return _mark(path, table, verdict, keys)


def grid_holds(table: pa.Table) -> bool:
    """Whether ``table`` says its level can be read by region: its files are split by tile, the points of the
    file that was checked lie in their tiles, and no read has since found a row or an id that rules it out."""
    return (table.schema.metadata or {}).get(_GRID) == b"ok"


def tag_keys(table: pa.Table) -> list[str]:
    """The tag keys of the rows of the file the grid was checked on, sorted."""
    return json.loads((table.schema.metadata or {}).get(_TAG_KEYS) or b"[]")


def known_tag_keys(client: CatalogClient, level: Level) -> list[str]:
    """``tag_keys`` of the cached tile table of ``level`` when its grid holds; ``[]`` when there is no such
    table. Nothing is fetched."""
    tile = tile_um(client.descriptor(level.dataset_id), level.zoom)
    table = None if tile is None else _cached(levels.level_file(client, level, "tiles"), _stamp(level, tile))
    return tag_keys(table) if table is not None and grid_holds(table) else []


def _stamp(level: Level, tile: float) -> dict:
    """What a cached table must have been built for: the tile side and the unit factor."""
    return {_TILE_UM: repr(tile).encode(), _FACTOR: repr(float(level.units["um_per_unit"])).encode()}


def _mark(path: Path, table: pa.Table, verdict: str, keys: list[str] | None = None) -> pa.Table:
    """``table`` with ``verdict`` (and ``keys``, when given) in its metadata, written to ``path``."""
    meta = {**(table.schema.metadata or {}), _GRID: verdict.encode()}
    if keys is not None:
        meta[_TAG_KEYS] = json.dumps(keys).encode()
    table = table.replace_schema_metadata(meta)
    levels.write_atomic(table, path)
    return table


def _layout(table: pa.Table) -> str | None:
    """What in the tile ranges of ``table`` rules a region read out, or ``None``: ``"no rows"``; ``"no tile
    statistics"`` (a file with rows has no range); ``"files not split by tile"``, when the files whose range
    holds a given tile of the level's range make up ``UNSPLIT_SHARE`` of the level's bytes or more on average
    (rows dealt to files without regard to place, or one file: a small box would read most of the level, which
    the feature index reads once and keeps)."""
    rows = [r for r in table.to_pylist() if r["n_rows"]]
    if not rows:
        return "no rows"
    if any(r["tx_min"] is None for r in rows):
        return "no tile statistics"
    area = ((max(r["tx_max"] for r in rows) - min(r["tx_min"] for r in rows) + 1)
            * (max(r["ty_max"] for r in rows) - min(r["ty_min"] for r in rows) + 1))
    weight = "point_bytes" if any(r["point_bytes"] for r in rows) else "n_rows"
    held = sum(r[weight] * (r["tx_max"] - r["tx_min"] + 1) * (r["ty_max"] - r["ty_min"] + 1) for r in rows)
    return "files not split by tile" if held >= UNSPLIT_SHARE * area * sum(r[weight] for r in rows) else None


def _overlaps(ranges: dict, span: tuple[int, int, int, int]) -> bool:
    """Whether the tile range of ``ranges`` (a file or a row group) holds a tile of ``span`` (``tile_range``)."""
    return (ranges["tx_min"] <= span[1] and ranges["tx_max"] >= span[0]
            and ranges["ty_min"] <= span[3] and ranges["ty_max"] >= span[2])


def _cached(path: Path, stamp: dict) -> pa.Table | None:
    """The table cached at ``path`` when it has ``TILE_COLUMNS`` and was built for the same tile side and unit
    factor, else ``None`` (a table written before row groups were listed is built again)."""
    import pyarrow.parquet as pq  # lazy

    if not path.is_file():
        return None
    table = pq.read_table(path, partitioning=None)
    meta = table.schema.metadata or {}
    return table if table.column_names == TILE_COLUMNS and all(meta.get(k) == v for k, v in stamp.items()) else None


def _read_ranges(con, level: Level) -> pa.Table:
    """``TILE_COLUMNS`` of every part, from the Parquet footers only, by ``TILE_WORKERS`` concurrent cursors of
    ``con``. A row group without statistics for a tile column gets null ranges, and so does its file. The first
    unreadable part stops the reads and raises ``levels.unreadable``."""
    import duckdb  # lazy
    import pyarrow as pa

    top = "split_part(path_in_schema, ', ', 1)"
    low, high = "coalesce(stats_min_value, stats_min)", "coalesce(stats_max_value, stats_max)"
    stats = ", ".join(f"{fn}(TRY_CAST({value} AS BIGINT)) FILTER (WHERE {top} = '{column}')"
                      for column in ("tile_x", "tile_y") for fn, value in (("min", low), ("max", high)))
    points = ", ".join(map(levels.sql_literal, _POINT_COLUMNS))
    cursors = [con.cursor() for _ in range(min(TILE_WORKERS, len(level.parts)))]
    idle: queue.SimpleQueue = queue.SimpleQueue()
    for cur in cursors:
        idle.put(cur)

    def read(item: tuple[str, str]) -> tuple:
        part, f = item[0], levels.sql_literal(item[1])
        cur = idle.get()
        try:
            found = cur.execute(      # one row per row group; one row of nulls for a file without any
                f"SELECT fm.num_rows, fm.footer_size, g.* FROM parquet_file_metadata({f}) fm LEFT JOIN ("
                f"SELECT row_group_id, any_value(row_group_num_rows), {stats}, "
                f"count(*) FILTER (WHERE {top} IN ('tile_x', 'tile_y') AND "
                f"(TRY_CAST({low} AS BIGINT) IS NULL OR TRY_CAST({high} AS BIGINT) IS NULL)), "
                f"coalesce(sum(total_compressed_size) FILTER (WHERE {top} IN ({points})), 0), "
                f"coalesce(sum(total_compressed_size) FILTER (WHERE {top} = 'tags'), 0) "
                f"FROM parquet_metadata({f}) GROUP BY row_group_id) g ON true").fetchall()
        except duckdb.Error as exc:
            raise levels.unreadable(level, exc, part) from exc
        finally:
            idle.put(cur)
        n_rows, footer = found[0][:2]
        groups = []
        for _, _, _, rows_in_group, *ranges, unknown, point_bytes, tags_bytes in sorted(
                r for r in found if r[2] is not None):
            if unknown or any(v is None for v in ranges):
                ranges = [None] * 4
            groups.append(dict(zip(GROUP_COLUMNS, (int(rows_in_group or 0), *ranges, int(point_bytes),
                                                    int(tags_bytes)))))
        if not groups or any(g["tx_min"] is None for g in groups):
            ranges = [None] * 4
        else:
            ranges = [fn(g[c] for g in groups) for c, fn in (("tx_min", min), ("tx_max", max), ("ty_min", min),
                                                              ("ty_max", max))]
        return (part, int(n_rows or 0), int(footer or 0), *ranges, sum(g["point_bytes"] for g in groups),
                sum(g["tags_bytes"] for g in groups), groups)

    rows: list[tuple] = []
    if cursors:
        pool = ThreadPoolExecutor(max_workers=len(cursors))
        try:
            rows = list(pool.map(read, zip(level.parts, level.sources)))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            for cur in cursors:
                cur.close()
    types = {"part": pa.string(), "groups": pa.list_(pa.struct([(c, pa.int64()) for c in GROUP_COLUMNS]))}
    return pa.table({c: pa.array([r[i] for r in rows], types.get(c, pa.int64())) for i, c in enumerate(TILE_COLUMNS)})


def _check_grid(level: Level, part: str, tile: float) -> tuple[str, list[str]]:
    """``(verdict, tag keys)`` from one read of the tiles, ids, positions and tags of ``part``: ``"rows with
    several vertices"`` when a row is not one vertex, else ``_points_verdict`` (``tile`` micrometres a side);
    and the tag keys of its rows, sorted."""
    import duckdb  # lazy

    scan = f"read_parquet({levels.sql_literal(level.sources[level.parts.index(part)])}, hive_partitioning=false)"
    con = levels.connect(level)
    try:
        have = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {scan}").fetchall()}
        got = con.sql(f"SELECT tile_x, tile_y, feature_id, positions FROM {scan}").to_arrow_table()
        keys = sorted(str(r[0]) for r in con.execute(
            f"SELECT DISTINCT unnest(map_keys(tags)) FROM {scan}").fetchall()) if "tags" in have else []
    except duckdb.Error as exc:
        raise levels.unreadable(level, exc, part) from exc
    finally:
        cost.close(con)
    xy = _single_points(got["positions"])
    if xy is None:
        return "rows with several vertices", keys
    tiles = np.stack([got["tile_x"].to_numpy(), got["tile_y"].to_numpy()], axis=1)
    return _points_verdict(tiles, got["feature_id"].to_numpy(), xy * float(level.units["um_per_unit"]), tile), keys


def _points_verdict(tiles: np.ndarray, ids: np.ndarray, um: np.ndarray, tile: float) -> str:
    """``"ok"`` when every row lies within ``TOLERANCE`` of a tile side of its tile and every id has one
    position; else ``"points outside their tiles"`` or ``"ids at several positions"``. ``tiles`` and ``um`` are
    ``[n, 2]``: the tile index and the micrometre position of each row.

    A row may lie up to ``TOLERANCE`` before its tile and less than ``TOLERANCE`` beyond it. ``tile_range``
    grows a box by ``TOLERANCE``, so the tiles it picks then hold every such row whose point is in the box."""
    offset = um / tile - tiles                                # 0..1 inside the tile
    if not bool(((offset >= -TOLERANCE) & (offset < 1 + TOLERANCE)).all()):
        return "points outside their tiles"
    first, inverse = _by_id(ids)
    return "ok" if bool((um == um[first][inverse]).all()) else "ids at several positions"


def _by_id(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(first, inverse)``: the first row of each distinct id, in id order, and each row's place in that list."""
    _, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
    return first, inverse


def _single_points(positions) -> np.ndarray | None:
    """``[n, 2]`` float64 stored coordinates of a ``positions`` column in which every row is one 2D vertex (8
    bytes); ``None`` when a row holds anything else."""
    import pyarrow as pa  # lazy

    arr = positions.combine_chunks() if isinstance(positions, pa.ChunkedArray) else positions
    offsets, lengths, raw = index._buffers(arr)
    if len(lengths) == 0:
        return np.zeros((0, 2))
    if raw is None or not (lengths == 8).all():
        return None
    return raw[int(offsets[0]):int(offsets[-1])].view("<f4").reshape(-1, 2).astype(np.float64)


def _room(max_bytes: int | None) -> int:
    """The bytes a read may fetch inside the size limit (``max_bytes``, default ``tools.DEFAULT_MAX_BYTES``):
    the limit, less what the call has fetched, as ``levels.gate`` counts inside a call."""
    from . import tools  # lazy: tools imports levels

    full = int(tools.DEFAULT_MAX_BYTES if max_bytes is None else max_bytes)
    return min(full, int(tools.DEFAULT_MAX_BYTES) - cost.fetched())


def _no_read_ahead(con) -> None:
    """Have ``con`` fetch from a remote Parquet file what a scan asks for and nothing beyond it.

    DuckDB (2.0.0) otherwise reads ahead. A nested column read after a filter, as ``tags`` is, is fetched 1 MB
    at a time from the start of its chunk, and in a file of small row groups that brings in row groups the
    filter had skipped: 2.1 times the estimate on the test file of 8,192 rows a group, 1.24 times on the first
    live entry of 32,768 rows a group (2026-12-10). Without reading ahead a read takes several times the
    requests and, over a network, several times as long (6.7 s against 1.9 s on that entry). ``count_points``
    therefore asks for this only for a read by tag that could otherwise leave the size limit: the whole of the
    columns in its files does not fit what is left of the limit (``_room``), and the skipped row groups hold
    more than ``SKIPPED_SHARE`` of the estimate. A count without a tag fetches little beyond the row groups it
    reads, and reading ahead can fetch no more than what is skipped. The setting holds for every file of the
    read. A build without the setting reads as it reads; the measured bytes say what that cost."""
    import duckdb  # lazy

    try:
        con.execute("SET disable_parquet_prefetching=true")
    except duckdb.Error:
        pass


def is_point_layer(descriptor: dict, layer: str | None) -> bool:
    """Whether the descriptor declares ``layer`` a point layer (``mudm:type``, else ``description``, of its
    entry in ``vector_layers``)."""
    for entry in descriptor.get("vector_layers") or []:
        if layer is not None and entry.get("id") == layer:
            return (entry.get("mudm:type") or entry.get("description")) == "point"
    return False


def count_points(client: CatalogClient, level: Level, box_um: list[float], group_by: str | None = None,
                 confirm_large: bool = False, max_bytes: int | None = None) -> dict | None:
    """The points of ``level`` inside ``box_um`` (``[xmin, ymin, xmax, ymax]``, micrometres, edges included),
    read from the files whose tiles overlap the box.

    ``None`` when this read does not answer, and the caller counts through the level's feature index instead:
    the level is not 2D; the descriptor does not declare its layer a point layer or does not give the tile
    grid; the level cannot be read by region (``grid_holds``); ``group_by`` is not one of ``tag_keys``; every
    file with rows overlaps the box, so that the read would be the whole level, which the feature index reads
    once and keeps; or the rows read hold a row that is not one vertex or an id at several positions. The last
    is written into the cached tile table, so the level is not read by region again.

    Otherwise ``{"count", "repeats", "groups", "files_read", "files"}``: the distinct ``feature_id`` inside the
    box; the further rows that repeat one of them (a point near a tile edge is stored in both tiles); the count
    per value of the tag ``group_by`` (every value, the largest first, ``"(none)"`` for a point without the
    tag; ``None`` without ``group_by``); and how many of the level's files were read. The read of a remote
    level passes the size gate (``max_bytes``, default ``tools.DEFAULT_MAX_BYTES``) on an estimate: the footer
    of each of those files and the whole of the columns read in each row group whose tiles overlap the box.
    For a file of one row group that is the whole of those columns (most files of the catalog on 2026-12-09; a
    file of more than 1,048,576 rows held more), and live reads fetched between a fifth of the estimate and all
    of it. DuckDB's read-ahead fetches row groups a read skips when it reads ``tags``, so a read with
    ``group_by`` can fetch up to the whole of those columns in its files. Where that whole fits what is left of
    the limit (``_room``) the read keeps the read-ahead, which is the faster read over a network: on the first
    live entry of 32,768 rows a group (2026-12-10) a count per gene that skipped 3.6 times its estimate fetched
    1.24 of the estimate in 1.9 s. Where it does not fit, and the skipped row groups hold more than
    ``SKIPPED_SHARE`` of the estimate, the read is made without the read-ahead (``_no_read_ahead``): 0.60 of
    the estimate in 6.7 s on that entry, at 4.5 times the requests. On made-up files reads without it fetched
    0.5 to 1.12 of the estimate at 16,384 rows or more a group, up to 1.21 at 8,192 and 1.7 at 2,048 (about
    4 kB more is fetched after each page read). A count without a tag always keeps the read-ahead and fetched
    1.0 to 1.1 of the estimate at 8,192 rows or more a group, 0.92 on the live entry. A
    ``needs_confirmation`` result, of that gate or of ``tile_table``, is returned unchanged.

    A feature is taken to be one point: an id found at two positions among the rows read declines the read.
    An id with a second position in a tile that was not read is not seen, and is counted here when its point
    in the box is, whatever its centroid."""
    import duckdb  # lazy
    import pyarrow as pa
    import pyarrow.compute as pc

    if level.dims != 2 or not is_point_layer(client.descriptor(level.dataset_id), level.layer):
        return None
    table = tile_table(client, level, confirm_large)
    if table is None or isinstance(table, dict):
        return table
    if not grid_holds(table) or (group_by and group_by not in tag_keys(table)):
        return None
    files = table.drop_columns(["groups"]).to_pylist()
    tile = tile_um(client.descriptor(level.dataset_id), level.zoom)
    span = tile_range(box_um, tile, level.zoom)
    at = [] if span is None else [i for i, f in enumerate(files) if f["n_rows"] and _overlaps(f, span)]
    chosen = [files[i] for i in at]
    if chosen and len(chosen) == sum(1 for f in files if f["n_rows"]):
        return None
    out = {"count": 0, "repeats": 0, "groups": {} if group_by else None, "files_read": len(chosen),
           "files": len(files)}
    if not chosen:
        return out
    whole = sum(f["footer_bytes"] + f["point_bytes"] + (f["tags_bytes"] if group_by else 0) for f in chosen)
    skipped = sum(g["point_bytes"] + (g["tags_bytes"] if group_by else 0)       # only the chosen files' row groups
                  for groups in table["groups"].take(pa.array(at, pa.int64())).to_pylist()
                  for g in groups if not _overlaps(g, span))
    est = whole - skipped
    if not level.local:
        refused = levels.gate(est, confirm_large, max_bytes=max_bytes, options=["a smaller box"],
                              what=f"the points of {len(chosen):,} of the {levels.files_phrase(len(files))} of zoom "
                                   f"{level.zoom} of {level.dataset_id} (the files whose tiles overlap the box)")
        if refused is not None:
            return refused
    source = dict(zip(level.parts, level.sources))
    listed = ", ".join(levels.sql_literal(source[f["part"]]) for f in chosen)
    tag = f", list_extract(map_extract(tags, {levels.sql_literal(group_by)}), 1) AS tag" if group_by else ""
    con = levels.connect(level)
    try:
        if group_by and whole > _room(max_bytes) and skipped > SKIPPED_SHARE * est:
            _no_read_ahead(con)
        got = con.sql(f"SELECT feature_id, positions{tag} FROM read_parquet([{listed}], hive_partitioning=false) "
                      f"WHERE tile_x BETWEEN {span[0]} AND {span[1]} AND tile_y BETWEEN {span[2]} AND {span[3]}"
                      ).to_arrow_table()
    except duckdb.Error as exc:
        raise levels.unreadable(level, exc) from exc
    finally:
        cost.close(con)
    if level.local:
        cost.add(0, "cache")
    else:
        cost.add(est, "remote", estimated=True)
    xy = _single_points(got["positions"])
    first, inverse = _by_id(got["feature_id"].to_numpy())
    if xy is None or not bool((xy == xy[first][inverse]).all()):
        _mark(levels.level_file(client, level, "tiles"), table,
              "rows with several vertices" if xy is None else "ids at several positions")
        return None
    um = xy[first] * float(level.units["um_per_unit"])       # one row of each id
    inside = ((um[:, 0] >= box_um[0]) & (um[:, 0] <= box_um[2]) & (um[:, 1] >= box_um[1]) & (um[:, 1] <= box_um[3]))
    out["count"] = int(inside.sum())
    out["repeats"] = int(inside[inverse].sum()) - out["count"]
    if group_by:
        counts: dict[str, int] = {}
        for e in pc.value_counts(got["tag"].take(pa.array(first[inside], pa.int64()))).to_pylist():
            name = "(none)" if e["values"] is None else str(e["values"])
            counts[name] = counts.get(name, 0) + int(e["counts"])
        out["groups"] = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return out

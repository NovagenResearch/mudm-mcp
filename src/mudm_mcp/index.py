"""The feature index of a level: one row per feature with its fragment, vertex, triangle and byte counts, its
vertex centroid and bounding box in micrometres, its link-key value and the leaves that hold it. Region
queries, level comparisons and geometry selection read it.

Sources, in order: the index the catalog publishes (``published_index``; none is published yet), the local
cache ``<cache>/<id>/index/features_z<zoom>[_<layer>].parquet``, else a local build. A build reads the whole
geometry of the level, so a remote build passes the size gate on the level's geometry bytes plus the footers
it re-reads; a downloaded level is built from its local files without the gate. The same build also caches
the per-row statistics (``get_row_stats``: one row per stored fragment, so sums over a level stay exact).
Leaves are immutable per catalog build, so the cache is reused without an age check, but not when the unit
factor it was converted with has changed.
"""
from __future__ import annotations

import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import cost, levels, links, skeleton
from .catalog_client import CatalogClient
from .levels import Level

if TYPE_CHECKING:
    import pyarrow as pa

INDEX_COLUMNS = ["feature_id", "link", "n_rows", "n_vertices", "n_triangles", "n_bytes", "cx_um", "cy_um", "cz_um",
                 "xmin_um", "ymin_um", "zmin_um", "xmax_um", "ymax_um", "zmax_um", "parts"]
ROW_COLUMNS = ["part", "tile_x", "tile_y", "tile_d", "feature_id", "geom_type", "ordinal", "n_vertices", "n_triangles",
               "n_bytes"]
ROW_KEY = ROW_COLUMNS[:7]   # what identifies a stored row; ``ordinal`` separates rows equal in all the others
READ_WORKERS = 8
_UM_PER_UNIT = b"mudm:um_per_unit"   # file metadata: the factor the cached coordinates were converted with


def index_path(client: CatalogClient, level: Level) -> Path:
    """``<cache>/<id>/index/features_z<zoom>[_<layer>].parquet``."""
    return levels.level_file(client, level, "features")


def row_stats_path(client: CatalogClient, level: Level) -> Path:
    """``<cache>/<id>/index/rows_z<zoom>[_<layer>].parquet``."""
    return levels.level_file(client, level, "rows")


def published_index(client: CatalogClient, level: Level) -> pa.Table | None:
    """The index of ``level`` as published by the catalog. The catalog publishes none yet, so this returns
    ``None``; it is the one place that will look for it."""
    return None


def get_index(client: CatalogClient, level: Level, confirm_large: bool = False,
              build: bool = True, max_bytes: int | None = None) -> pa.Table | dict | None:
    """The feature index of ``level`` (``INDEX_COLUMNS``, sorted by ``feature_id``; coordinates are float64
    micrometres, null for a feature without vertices and z null for 2D; ``link`` is the link tag's value as
    text, null when the dataset has no link; ``parts`` lists the leaves holding the feature).

    Published, else cached, else built and cached; ``None`` when there is neither and ``build`` is false. A
    published or cached hit reports ``"index"`` to ``cost``. A build loads the skeleton first (a
    ``needs_confirmation`` result from it is returned unchanged), then, for a remote level and unless
    ``confirm_large``, returns the ``needs_confirmation`` result when the level's geometry bytes plus its
    footers exceed the size gate (``max_bytes``, default ``tools.DEFAULT_MAX_BYTES``). It caches ``get_row_stats`` too. An unreadable leaf fails the call with a
    ``ValueError`` naming it, and nothing is cached."""
    table = published_index(client, level)
    if table is not None:
        cost.add(0, "index")
        return table
    table = _cached(index_path(client, level), level)
    if table is not None or not build:
        return table
    built = _build_and_cache(client, level, confirm_large, max_bytes)
    return built if isinstance(built, dict) else built[0]


def get_row_stats(client: CatalogClient, level: Level, confirm_large: bool = False,
                  build: bool = True) -> pa.Table | dict | None:
    """Geometry statistics of every stored row of ``level`` (``ROW_COLUMNS``, leaf by leaf in file order): the
    row's key (``ROW_KEY``: leaf, tile, feature id, geometry type as read from the leaf, and ``ordinal``, its
    rank among rows equal in all of those, which only the pieces of one feature in one tile share) and that
    fragment's own ``n_vertices``, ``n_triangles`` and ``n_bytes``. A feature split over tiles has several
    rows, so sums over the level count every vertex once.

    Cached next to the index and written by the same build (one read of the geometry, the same gate); a cached
    hit reports ``"index"`` to ``cost``, ``None`` when it is not cached and ``build`` is false, and a
    ``needs_confirmation`` result is returned unchanged, as in ``get_index``. The build checks that the cached
    skeleton lists the same keys; if not, it caches the index only and raises a ``ValueError``."""
    table = _cached(row_stats_path(client, level), level)
    if table is not None or not build:
        return table
    built = _build_and_cache(client, level, confirm_large)
    if isinstance(built, dict):
        return built
    if isinstance(built[1], ValueError):
        raise built[1]
    return built[1]


def _cached(path: Path, level: Level) -> pa.Table | None:
    """The table cached at ``path`` when it was converted with the level's current unit factor (reports
    ``"index"`` to ``cost``), else ``None``."""
    import pyarrow.parquet as pq  # lazy

    if not path.is_file():
        return None
    table = pq.read_table(path, partitioning=None)
    if (table.schema.metadata or {}).get(_UM_PER_UNIT) != _factor_text(level):
        return None
    cost.add(0, "index")
    return table


def build_estimate(client: CatalogClient, level: Level) -> int:
    """Bytes a remote build of the level's index fetches: its geometry plus the footers it re-reads (from the
    cached footer table, which the skeleton build writes); 0 for a downloaded level."""
    if level.local:
        return 0
    footers = levels.footer_table(client, level)   # each leaf's footer is read again with its geometry
    return sum(levels.geometry_bytes(client, level).values()) + (
        sum(footers["footer_bytes"].to_pylist()) if footers is not None else 0)


def _build_and_cache(client: CatalogClient, level: Level, confirm_large: bool,
                     max_bytes: int | None = None) -> tuple[pa.Table, pa.Table | ValueError] | dict:
    """Build the index and the row statistics of ``level`` in one read of its geometry and cache both, or
    return the ``needs_confirmation`` result of the skeleton or of the size gate. When the cached skeleton
    does not list the rows the leaves hold, the index is still cached and the row statistics are a
    ``ValueError`` (not cached)."""
    sk = skeleton.load_skeleton(client, level, confirm_large or level.local)
    if isinstance(sk, dict):
        return sk
    est = build_estimate(client, level)
    if not level.local:
        coarser = [str(z) for z, _ in levels.coarser_levels(client, level)]
        refused = levels.gate(est, confirm_large, max_bytes=max_bytes, kept=True,
                              what=f"the geometry of zoom {level.zoom} of {level.dataset_id} "
                                   f"({levels.files_phrase(len(level.parts))}, with their footers), read once to "
                                   "build its cached feature index,",
                              options=[f"a coarser level (zoom {', '.join(coarser)})"] if coarser else [])
        if refused is not None:
            return refused
    table, rows, aligned = _build(client, level, sk)
    if level.local:
        cost.add(0, "cache")
    else:
        cost.add(est, "remote", estimated=True)
    levels.write_atomic(table, index_path(client, level))   # per feature: valid whatever the skeleton's rows
    if not aligned:
        return table, _misaligned(level)
    levels.write_atomic(rows, row_stats_path(client, level))
    return table, rows


def bounds_um(index: pa.Table) -> list[float] | None:
    """``[xmin, ymin, xmax, ymax]`` (2D) or ``[xmin, ymin, zmin, xmax, ymax, zmax]`` (3D) over the features
    of ``index``, in micrometres; ``None`` when no feature has vertices."""
    import pyarrow.compute as pc  # lazy

    axes = "xyz" if index["zmin_um"].null_count < index.num_rows else "xy"
    box = [pc.min(index[f"{a}min_um"]).as_py() for a in axes] + [pc.max(index[f"{a}max_um"]).as_py() for a in axes]
    return None if any(v is None for v in box) else box


def link_for(client: CatalogClient, dataset_id: str, tag_keys: list[str]) -> dict | None:
    """``links.resolve_link`` for a dataset whose features carry ``tag_keys``, against its first facet store
    and that store's real column names (one footer read per revision); ``None`` when it has no store or no tags."""
    from . import tools  # lazy, as in levels: tools imports the modules that build on the index

    if not tag_keys:
        return None
    stores = tools.facet_assets(client, dataset_id)
    store = stores[0] if stores else None
    columns = _store_columns(client, dataset_id, store["url"]) if store else []
    return links.resolve_link(client.entry(dataset_id), tag_keys, store, columns)


def row_stats(positions: pa.Array, indices: pa.Array | None, dims: int) -> dict[str, np.ndarray]:
    """Per-row geometry statistics of a (large_)binary array of packed little-endian float32 vertices and its
    packed uint32 triangle indices (``indices`` may be ``None``): ``n_vertices``, ``n_triangles``, ``n_bytes``
    (positions plus indices), and ``sums``, ``mins``, ``maxs`` (``[n, dims]``, stored units; bounds are NaN
    for a row without vertices). Null rows count as empty; bytes after the last whole vertex are ignored.
    Vectorised over the arrays' offset and data buffers."""
    offsets, pos_len, raw = _buffers(positions)
    n, stride = len(pos_len), 4 * dims
    idx_len = np.zeros(n, np.int64) if indices is None else _buffers(indices)[1]
    counts = pos_len // stride
    out = {"n_vertices": counts, "n_triangles": idx_len // 12, "n_bytes": pos_len + idx_len,
           "sums": np.zeros((n, dims)), "mins": np.full((n, dims), np.nan), "maxs": np.full((n, dims), np.nan)}
    nonempty = np.flatnonzero(counts)
    if raw is None or not len(nonempty):
        return out
    lo, hi = int(offsets[0]), int(offsets[-1])
    if hi - lo == int(counts.sum()) * stride:   # every row is whole vertices, back to back: one pass
        coords = raw[lo:hi].view("<f4").reshape(-1, dims)
        starts = (offsets[:-1][nonempty] - lo) // stride
        out["sums"][nonempty] = np.add.reduceat(coords, starts, axis=0, dtype=np.float64)
        out["mins"][nonempty] = np.minimum.reduceat(coords, starts, axis=0)
        out["maxs"][nonempty] = np.maximum.reduceat(coords, starts, axis=0)
    else:   # stray tail bytes, or bytes behind a null: row by row
        for i in nonempty:
            a = raw[offsets[i]:offsets[i] + counts[i] * stride].view("<f4").reshape(-1, dims)
            out["sums"][i], out["mins"][i], out["maxs"][i] = a.sum(axis=0, dtype=np.float64), a.min(0), a.max(0)
    return out


def per_feature(ids: np.ndarray, rows: dict[str, np.ndarray], dims: int, factor: float) -> dict[str, np.ndarray]:
    """Reduce per-row ``row_stats`` (``ids[i]`` is the feature of row ``i``) to one entry per feature, as the index
    stores it: ``feature_id`` (sorted unique ids), ``inverse`` (each row's position in it), ``n_rows``,
    ``n_vertices``, ``n_triangles``, ``n_bytes`` (int64 sums) and, in micrometres (``factor`` per stored unit),
    ``centroid`` (the mean of all the feature's vertices) and ``mins`` / ``maxs`` (its bounds over the rows that
    have vertices: the union of a split feature's fragments), each ``[k, dims]`` and NaN without vertices."""
    uniq, inverse = np.unique(ids, return_inverse=True)
    inverse = inverse.reshape(-1)
    k = len(uniq)

    def total(values: np.ndarray) -> np.ndarray:
        return np.rint(np.bincount(inverse, weights=values, minlength=k)).astype(np.int64)

    n_vertices = total(rows["n_vertices"])
    sums = np.stack([np.bincount(inverse, weights=rows["sums"][:, d], minlength=k) for d in range(dims)], axis=1)
    centroid = np.divide(sums, n_vertices[:, None], out=np.full((k, dims), np.nan), where=n_vertices[:, None] > 0)
    mins, maxs = np.full((k, dims), np.nan), np.full((k, dims), np.nan)
    has = rows["n_vertices"] > 0
    if has.any():
        order = np.argsort(inverse[has], kind="stable")
        group = inverse[has][order]
        starts = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
        mins[group[starts]] = np.minimum.reduceat(rows["mins"][has][order], starts, axis=0)
        maxs[group[starts]] = np.maximum.reduceat(rows["maxs"][has][order], starts, axis=0)
    return {"feature_id": uniq, "inverse": inverse, "n_rows": np.bincount(inverse, minlength=k).astype(np.int64),
            "n_vertices": n_vertices, "n_triangles": total(rows["n_triangles"]), "n_bytes": total(rows["n_bytes"]),
            "centroid": centroid * factor, "mins": mins * factor, "maxs": maxs * factor}


def _buffers(arr: pa.Array) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """``(offsets [n + 1], value lengths [n] with nulls as 0, data bytes or None)`` of a binary array."""
    import pyarrow as pa  # lazy

    if not (pa.types.is_binary(arr.type) or pa.types.is_large_binary(arr.type)):
        arr = arr.cast(pa.large_binary())
    n = len(arr)
    if n == 0:
        return np.zeros(1, np.int64), np.zeros(0, np.int64), None
    _validity, offsets_buf, data_buf = arr.buffers()
    off_t = np.int64 if pa.types.is_large_binary(arr.type) else np.int32
    offsets = np.frombuffer(offsets_buf, dtype=off_t)[arr.offset:arr.offset + n + 1].astype(np.int64)
    lengths = np.diff(offsets)
    if arr.null_count:
        lengths[~arr.is_valid().to_numpy(zero_copy_only=False)] = 0
    return offsets, lengths, (np.frombuffer(data_buf, np.uint8) if data_buf is not None else None)


def _factor_text(level: Level) -> bytes:
    return str(float(level.units["um_per_unit"])).encode()


def store_footer(client: CatalogClient, dataset_id: str, url: str) -> dict:
    """``{"bytes": {column: compressed bytes}, "text": [column, ...]}`` of an attribute table, from its Parquet
    footer: the top-level columns in file order, the sum of ``total_compressed_size`` over row groups (nested
    columns grouped by their first path component) and the columns stored as text. Kept per table URL in
    ``<index_dir>/store_columns.json``: a revision's files do not change, so there is no age check. An entry
    in an older format (a plain list of names) counts as absent."""
    import json

    import duckdb  # lazy

    remote = url.startswith(("http://", "https://"))   # a local table's footer is a file read: not kept
    path = (levels.index_dir(client, dataset_id, client.revision(dataset_id)) / "store_columns.json"
            if remote else None)
    try:
        known = json.loads(path.read_text()) if remote else {}
    except (OSError, ValueError):
        known = {}
    if not isinstance(known, dict):
        known = {}
    entry = known.get(url)
    if isinstance(entry, dict) and isinstance(entry.get("bytes"), dict) and isinstance(entry.get("text"), list):
        cost.add(0, "cache")
        return {"bytes": {str(k): int(v) for k, v in entry["bytes"].items()}, "text": [str(n) for n in entry["text"]]}
    src = levels.sql_literal(url)
    con = duckdb.connect()
    try:
        if remote:
            con.execute("INSTALL httpfs; LOAD httpfs")
            levels.prepare_http(con)
            con.execute("SET enable_http_metadata_cache=true; SET parquet_metadata_cache=true")
        described = con.execute(f"DESCRIBE SELECT * FROM read_parquet({src}, hive_partitioning=false)").fetchall()
        chunks = con.execute(f"SELECT path_in_schema, total_compressed_size FROM parquet_metadata({src})").fetchall()
        footer = con.execute(f"SELECT footer_size FROM parquet_file_metadata({src})").fetchone()[0]
    except duckdb.Error as exc:
        raise ValueError(f"{dataset_id}: cannot read the attribute table {url}: "
                         f"{str(exc).splitlines()[0]}") from exc
    finally:
        cost.close(con)
    cost.add(int(footer or 0), "remote", estimated=True)
    sizes = {str(r[0]): 0 for r in described}
    for column, size in chunks:
        chunk = str(column)   # "a" or "a, b, c" for a nested field; a name may itself contain ", "
        owners = [n for n in sizes if chunk == n or chunk.startswith(n + ", ")]   # several when names collide
        if not owners:   # never dropped: the estimate must not fall below what a read costs
            for n in sizes:
                sizes[n] += int(size or 0)
        else:
            for n in owners:
                sizes[n] += int(size or 0)
    found = {"bytes": sizes, "text": [str(r[0]) for r in described if str(r[1]).upper() == "VARCHAR"]}
    if not remote:
        return found
    known[url] = found
    tmp = path.with_name(f"{path.name}.part.{os.getpid()}.{threading.get_ident()}")
    try:
        tmp.write_text(json.dumps(known))
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)   # a cache that cannot be written is only slower
    return found


def store_column_bytes(client: CatalogClient, dataset_id: str, url: str) -> dict[str, int]:
    """The compressed bytes of each top-level column of an attribute table, in file order (``store_footer``)."""
    return store_footer(client, dataset_id, url)["bytes"]


def _store_columns(client: CatalogClient, dataset_id: str, url: str) -> list[str]:
    """The real column names of a facet store: the keys of ``store_column_bytes``."""
    return list(store_column_bytes(client, dataset_id, url))


def _build(client: CatalogClient, level: Level, sk: pa.Table) -> tuple[pa.Table, pa.Table, bool]:
    """``(index, row statistics, aligned)``: reduce every stored row of the level with ``row_stats``, then
    group the rows by ``feature_id``. ``aligned`` says whether the skeleton lists exactly the rows the leaves
    hold (``_row_keys``); the index does not depend on it, the row statistics' join does."""
    import pyarrow as pa  # lazy

    # the link first: a bad attribute table fails cheaply
    link = link_for(client, level.dataset_id, skeleton.tag_keys(sk))
    con = levels.connect(level)
    try:
        keys, leaf, rows = _read_geometry(con, level)
    finally:
        cost.close(con)
    agg = per_feature(keys["feature_id"].to_numpy(), rows, level.dims, float(level.units["um_per_unit"]))
    uniq, inverse, dims = agg["feature_id"], agg["inverse"], level.dims
    k, empty = len(uniq), agg["n_vertices"] == 0

    def um(values: np.ndarray, d: int) -> pa.Array:
        return pa.array(values[:, d], pa.float64(), mask=empty) if d < dims else pa.nulls(k, pa.float64())

    cols = {"feature_id": pa.array(uniq), "link": _link_values(sk, link, uniq),
            **{c: pa.array(agg[c], pa.int64()) for c in ("n_rows", "n_vertices", "n_triangles", "n_bytes")},
            "parts": _parts_column(level, inverse, leaf, k)}
    for d, a in enumerate("xyz"):
        cols[f"c{a}_um"], cols[f"{a}min_um"], cols[f"{a}max_um"] = (um(agg["centroid"], d), um(agg["mins"], d),
                                                                    um(agg["maxs"], d))
    table = pa.table({c: cols[c] for c in INDEX_COLUMNS})
    stamp = {_UM_PER_UNIT: _factor_text(level)}
    row_keys = _row_keys(pa.array(leaf, pa.int64()), keys)
    ordinal, geo_order = _ordinals(row_keys)
    sk_code = _part_codes(level, sk)
    aligned = sk_code is not None and sk.num_rows == keys.num_rows
    if aligned:   # the same multiset of keys on both sides: compare them sorted
        sk_keys = _row_keys(sk_code, sk)
        sk_order = _ordinals(sk_keys)[1]
        aligned = all(np.array_equal(a[sk_order], b[geo_order]) for a, b in zip(sk_keys, row_keys))
    part = pa.array(level.parts, pa.string()).take(pa.array(leaf, pa.int64()))
    rows_table = pa.table({"part": part, **{c: keys[c] for c in _KEY_COLUMNS}, "ordinal": pa.array(ordinal),
                           **{k: pa.array(rows[k], pa.int64()) for k in ("n_vertices", "n_triangles", "n_bytes")}})
    return table.replace_schema_metadata(stamp), rows_table.select(ROW_COLUMNS).replace_schema_metadata(stamp), aligned


_KEY_COLUMNS = ("tile_x", "tile_y", "tile_d", "feature_id", "geom_type")


def _part_codes(level: Level, sk: pa.Table) -> pa.Array | None:
    """Each skeleton row's leaf as an index into ``level.parts``; ``None`` when a row names another file."""
    import pyarrow as pa  # lazy
    import pyarrow.compute as pc

    code = pc.index_in(sk["part"], value_set=pa.array(level.parts, pa.string()))
    return None if code.null_count else code.combine_chunks() if isinstance(code, pa.ChunkedArray) else code


def _row_keys(code: pa.Array, t: pa.Table) -> list[np.ndarray]:
    """The join key of each stored row as int64 arrays: leaf, tile (a null ``tile_d`` as -1), feature id and
    geometry type."""
    import pyarrow as pa  # lazy

    return [np.asarray(code.to_numpy(zero_copy_only=False), np.int64),
            *(t[c].cast(pa.int64()).fill_null(-1).to_numpy() for c in _KEY_COLUMNS)]


def _ordinals(keys: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """``(ordinal, order)``: each row's rank among the rows with the same key, in input order, and the stable
    order that sorts the rows by key."""
    n = len(keys[0])
    order = np.lexsort([np.arange(n), *reversed(keys)])     # the last array is the primary key
    new = np.ones(n, bool)
    if n > 1:
        new[1:] = np.any([k[order][1:] != k[order][:-1] for k in keys], axis=0)
    start = np.maximum.accumulate(np.where(new, np.arange(n), 0))
    ordinal = np.empty(n, np.int64)
    ordinal[order] = np.arange(n) - start
    return ordinal, order


def _misaligned(level: Level) -> ValueError:
    return ValueError(f"{level.dataset_id} zoom {level.zoom}: the cached skeleton does not list the rows the leaves "
                      f"hold, so per-row statistics are not cached; delete {level.dataset_id}/index/ in the cache "
                      "and retry")


def _read_geometry(con, level: Level) -> tuple[pa.Table, np.ndarray, dict[str, np.ndarray]]:
    """``(keys, leaf number, row_stats)`` of every stored row of the level, leaf by leaf in file order:
    ``keys`` holds ``feature_id``, ``tile_x``, ``tile_y``, ``tile_d`` (null for 2D) and ``geom_type`` as read
    from the leaves. Read by ``READ_WORKERS`` concurrent cursors of ``con`` (over HTTP, range requests for those
    columns and the geometry only). The first unreadable leaf stops the reads and raises."""
    import duckdb  # lazy
    import pyarrow as pa

    try:
        first = levels.sql_literal(level.sources[0])
        have = {r[0] for r in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet({first}, hive_partitioning=false)").fetchall()}
    except duckdb.Error as exc:
        raise levels.unreadable(level, exc, level.parts[0]) from exc
    cols = ("feature_id, tile_x, tile_y, " + ("tile_d" if "tile_d" in have else "NULL::USMALLINT AS tile_d")
            + ", geom_type, positions, " + ("indices" if "indices" in have else "NULL::BLOB AS indices"))
    opened = [con.cursor() for _ in range(min(READ_WORKERS, len(level.parts)))]
    idle: queue.SimpleQueue = queue.SimpleQueue()
    for cur in opened:
        idle.put(cur)

    def read(i: int) -> tuple[pa.Table, dict[str, np.ndarray]]:
        cur = idle.get()
        try:
            t = cur.sql(f"SELECT {cols} FROM read_parquet({levels.sql_literal(level.sources[i])}, "
                        "hive_partitioning=false)").to_arrow_table()
        except duckdb.Error as exc:
            raise levels.unreadable(level, exc, level.parts[i]) from exc
        finally:
            idle.put(cur)
        stats = [row_stats(b.column("positions"), b.column("indices"), level.dims) for b in t.to_batches()]
        return t.select(["feature_id", "tile_x", "tile_y", "tile_d", "geom_type"]), _concat(stats, level.dims)

    pool = ThreadPoolExecutor(max_workers=len(opened))
    try:
        read_parts = list(pool.map(read, range(len(level.parts))))
    finally:
        pool.shutdown(wait=True, cancel_futures=True)   # after an error, skip the leaves not yet read
        for cur in opened:
            cur.close()
    keys = pa.concat_tables([r[0] for r in read_parts]).combine_chunks()
    leaf = np.repeat(np.arange(len(read_parts)), [r[0].num_rows for r in read_parts])
    return keys, leaf, _concat([r[1] for r in read_parts], level.dims)


def _concat(stats: list[dict[str, np.ndarray]], dims: int) -> dict[str, np.ndarray]:
    if not stats:
        return {"n_vertices": np.zeros(0, np.int64), "n_triangles": np.zeros(0, np.int64),
                "n_bytes": np.zeros(0, np.int64), **{k: np.zeros((0, dims)) for k in ("sums", "mins", "maxs")}}
    return {k: np.concatenate([s[k] for s in stats]) for k in stats[0]}


def _parts_column(level: Level, inverse: np.ndarray, leaf: np.ndarray, k: int) -> pa.Array:
    """Per feature, the distinct leaves holding its rows, in the level's leaf order."""
    import pyarrow as pa  # lazy
    import pyarrow.compute as pc

    n = len(level.parts)
    feature, which = np.divmod(np.unique(inverse.astype(np.int64) * n + leaf), n)
    offsets = np.zeros(k + 1, np.int32)
    np.cumsum(np.bincount(feature, minlength=k), out=offsets[1:])
    return pa.ListArray.from_arrays(pa.array(offsets, pa.int32()),
                                    pc.take(pa.array(level.parts, pa.string()), pa.array(which)))


def _link_values(sk: pa.Table, link: dict | None, ids: np.ndarray) -> pa.Array:
    """Per feature id, the link tag's value from the skeleton (its first row that has one), else null."""
    import pyarrow as pa  # lazy
    import pyarrow.compute as pc

    if link is None:
        return pa.nulls(len(ids), pa.string())
    values = pc.map_lookup(sk["tags"], link["tag"], "first").combine_chunks().cast(pa.string())
    have = values.is_valid().to_numpy(zero_copy_only=False)
    known, row = np.unique(sk["feature_id"].to_numpy()[have], return_index=True)
    if not len(known):
        return pa.nulls(len(ids), pa.string())
    at = np.minimum(np.searchsorted(known, ids), len(known) - 1)
    found = known[at] == ids
    return pc.take(values.filter(pa.array(have)), pa.array(row[at], pa.int64(), mask=~found))

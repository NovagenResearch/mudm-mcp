"""Region reads of a point layer: only the files whose tiles overlap the box are read.

The fixture ``points2d`` follows the catalog's 2D tile grid: the world is the raster's pixel grid (256 px x
2**raster max zoom, from 0), a tile of zoom z is that side / 2**z, and a point is stored in the tile that
holds it and again in each neighbour whose edge is within the tiler's buffer. Vertices are pixels at 0.5 um.
"""
import json
import struct
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import TAGS, _square, write_2d_leaf

UM_PER_PX = 0.5
WORLD_PX = 256 * 2**2          # raster max zoom 2
ZOOM = 3
TILE_PX = WORLD_PX / 2**ZOOM   # 128 px = 64 um
BUFFER_PX = 2.0
GENES = ["Gad1", "Slc17a7", "Aqp4", "Mbp", "Pdgfra"]
EDGE_POINTS = [(128.0, 300.0), (127.0, 300.0), (129.5, 300.0), (256.0, 256.0), (255.0, 257.0), (640.0, 640.0)]
# further points for ``add_points(extra=...)``: ``(id, x px, y px, gene)``
SAME_ID_FAR = [(9001, v, v, "Mbp") for v in (900.0, 950.0, 960.0, 970.0)]     # one id at four places of tile (7, 7)
SAME_ID_NEAR = [(9001, v, v, "Mbp") for v in (10.0, 20.0, 30.0, 40.0)]        # the same in tile (0, 0)
NO_TAGS_FIRST = [(0, 800.0, 10.0, None)]       # the first row of the file the grid is checked on; it has no tags
DENSE_ID0 = 1_000_000                          # the first id of ``dense_points``
GROUP_FIELDS = ["n_rows", "tx_min", "tx_max", "ty_min", "ty_max", "point_bytes", "tags_bytes"]


def make_points() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """``(ids, xy in pixels as float32, gene of each)``: 600 scattered points, then ``EDGE_POINTS``."""
    rng = np.random.default_rng(7)
    xy = np.vstack([rng.uniform(0, 1000, size=(600, 2)), EDGE_POINTS]).astype(np.float32)
    ids = np.arange(1, len(xy) + 1)
    return ids, xy, [GENES[i % len(GENES)] for i in ids]


def _tiles_of(value: float, tile: float, n: int, buffer: float) -> list[int]:
    return [k for k in range(n) if k * tile - buffer <= value < (k + 1) * tile + buffer]


def stored_rows(ids, xy, genes, zoom: int = ZOOM, buffer: float = BUFFER_PX) -> list[tuple]:
    """``(tile_x, tile_y, feature_id, x, y, gene)`` as the tiler stores them, sorted by tile."""
    tile, n = WORLD_PX / 2**zoom, 2**zoom
    rows = [(tx, ty, int(i), float(x), float(y), g)
            for i, (x, y), g in zip(ids, xy, genes)
            for tx in _tiles_of(x, tile, n, buffer) for ty in _tiles_of(y, tile, n, buffer)]
    return sorted(rows)


def write_point_leaf(path: Path, rows: list[tuple], vertices: int = 1, empty_group: bool = False,
                     **options) -> None:
    """One leaf of a point layer in the live 2D schema; ``vertices`` repeats each point in its row. Ids are
    stored as uint32, or as uint64 when one does not fit. ``empty_group`` adds a row group without rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wide = any(r[2] >= 2**32 for r in rows)
    table = pa.table({
        "tile_x": pa.array([r[0] for r in rows], pa.uint16()),
        "tile_y": pa.array([r[1] for r in rows], pa.uint16()),
        "feature_id": pa.array([r[2] for r in rows], pa.uint64() if wide else pa.uint32()),
        "geom_type": pa.array([1] * len(rows), pa.uint8()),
        "positions": pa.array([struct.pack("<2f", r[3], r[4]) * vertices for r in rows], pa.large_binary()),
        "indices": pa.array([b""] * len(rows), pa.large_binary()),
        "ring_lengths": pa.array([[] for _ in rows], pa.list_(pa.uint32())),
        "tags": pa.array([[("gene_name", r[5])] if r[5] is not None else [] for r in rows], TAGS),
    })
    row_group_size = options.pop("row_group_size", None)
    with pq.ParquetWriter(path, table.schema, **options) as writer:
        if rows:                                                    # without rows: a file without row groups
            writer.write_table(table, row_group_size=row_group_size)
        if empty_group:
            writer.write_table(table.slice(0, 0))


def dense_points(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(tiles [n, 2], ids, xy in pixels as float32 [n, 2], gene of each)``: ``n`` points of tile columns 0 and
    1, each stored once in the tile that holds it, in tile order. 500 gene names."""
    rng = np.random.default_rng(11)
    xy = np.minimum(rng.uniform(0, [2 * TILE_PX, WORLD_PX], size=(n, 2)),
                    [2 * TILE_PX - 0.01, WORLD_PX - 0.01]).astype(np.float32)
    tiles = np.floor(xy / TILE_PX).astype(np.int64)
    order = np.lexsort((tiles[:, 1], tiles[:, 0]))
    genes = np.array([f"GENE{k:03d}" for k in range(500)])[rng.integers(0, 500, n)]
    return tiles[order], np.arange(DENSE_ID0, DENSE_ID0 + n), xy[order], genes


def write_dense_leaf(path: Path, n: int, **options) -> None:
    """``dense_points(n)`` as one leaf of a point layer in the live 2D schema, ZSTD as the live files are."""
    tiles, ids, xy, genes = dense_points(n)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({
        "tile_x": pa.array(tiles[:, 0], pa.uint16()),
        "tile_y": pa.array(tiles[:, 1], pa.uint16()),
        "feature_id": pa.array(ids, pa.uint32()),
        "geom_type": pa.array(np.ones(n, np.uint8)),
        "positions": pa.LargeBinaryArray.from_buffers(pa.large_binary(), n, [
            None, pa.py_buffer(np.arange(0, 8 * n + 1, 8, dtype=np.int64)), pa.py_buffer(xy.astype("<f4").tobytes())]),
        "indices": pa.array([b""] * n, pa.large_binary()),
        "ring_lengths": pa.ListArray.from_arrays(np.zeros(n + 1, np.int32), pa.array([], pa.uint32())),
        "tags": pa.MapArray.from_arrays(np.arange(n + 1, dtype=np.int32), pa.array(["gene_name"] * n),
                                        pa.array(genes)),
    }), path, compression="zstd", **options)


def add_points(root: Path, base: str | None = None, name: str = "points2d", shift_px: float = 0.0,
               vertices: int = 1, statistics: bool | list[str] = True, raster: bool = True,
               two_vertex_part: int | None = None, id_offset: int = 0, split: bool = True,
               no_statistics_part: int | None = None, extra: list[tuple] = (),
               row_group_size: int | None = None, dense: int = 0, empty_part: int | None = None,
               empty_group_part: int | None = None) -> list[str]:
    """Add the dataset ``name`` to the fixture site under ``root`` and return its transcript parts of ``ZOOM``.

    Its transcripts are in 8 files: 4 strips of two tile columns, the rows of a strip dealt alternately into
    two files, so the tiles of a file overlap those of its twin. ``shift_px`` moves every stored point, so
    the tiles no longer hold them. ``vertices`` > 1 stores each point several times in its row, in every file;
    ``two_vertex_part`` does so in that one file only. ``id_offset`` is added to every stored id.
    ``split=False`` deals all rows over the eight files in turn, so that every file holds tiles from all over
    the grid; two of the files end one tile row short of the others, as files of a live entry do.
    ``no_statistics_part`` writes that one file without statistics. ``extra`` are further points of the finest
    level, ``(id, x px, y px, gene)`` (a gene of ``None`` stores the point without tags). ``row_group_size``
    writes every file in row groups of that many rows; a file is sorted by tile, so its row groups are too.
    ``dense`` adds a ninth file to the level: ``dense_points(dense)``, in the first strip. ``statistics`` may
    name the columns that get statistics. ``empty_part`` writes that one file without rows (and so without row
    groups); ``empty_group_part`` ends that one file with a row group of no rows."""
    base = str(root) if base is None else str(base).rstrip("/")
    feats = root / "tiles2d" / name / "features.parquet"
    ids, xy, genes = make_points()
    options = {} if statistics is True else {"write_statistics": statistics}
    if row_group_size:
        options["row_group_size"] = row_group_size
    parts = []
    rows = [(tx, ty, i + id_offset, x + shift_px, y + shift_px, g)
            for tx, ty, i, x, y, g in stored_rows([*ids, *(e[0] for e in extra)],
                                                  [*xy, *((e[1], e[2]) for e in extra)],
                                                  [*genes, *(e[3] for e in extra)])]
    dealt = [[r for r in rows if r[0] // 2 == k // 2][k % 2::2] if split else rows[k::8] for k in range(8)]
    if not split:
        for k in (1, 5):                                            # their top tile row goes to the next file
            dealt[k + 1] = sorted(dealt[k + 1] + [r for r in dealt[k] if r[1] == 7])
            dealt[k] = [r for r in dealt[k] if r[1] != 7]
    for k in range(8):
        parts.append(f"zoom={ZOOM}/transcripts_part_{k:03d}.mu.parquet")
        write_point_leaf(feats / parts[-1], [] if empty_part == k else dealt[k],
                         2 if two_vertex_part == k else vertices, empty_group_part == k,
                         **({"write_statistics": False} if no_statistics_part == k else options))
    if dense:
        parts.append(f"zoom={ZOOM}/transcripts_part_008.mu.parquet")
        write_dense_leaf(feats / parts[-1], dense, **options)
    coarse = f"zoom={ZOOM - 1}/transcripts_part_000.mu.parquet"       # every fourth point, tiles of 256 px
    keep = ids % 4 == 0
    write_point_leaf(feats / coarse, [(tx, ty, i + id_offset, x, y, g) for tx, ty, i, x, y, g in stored_rows(
        ids[keep], xy[keep], [g for g, k in zip(genes, keep) if k], zoom=ZOOM - 1)], **options)
    cells = f"zoom={ZOOM}/cells_part_000.mu.parquet"
    write_2d_leaf(feats / cells, [(0, 0, 1, _square(50, 50), 4, {"cell_id": "1"}),
                                  (3, 3, 2, _square(400, 400), 4, {"cell_id": "2"})])
    assets = [{"role": "features", "href": f"{base}/tiles2d/{name}/features.parquet/",
               "parts": [cells, coarse, *parts], "zooms": [ZOOM - 1, ZOOM], "full_res_zoom": ZOOM}]
    if raster:
        assets.append({"role": "raster", "href": f"{base}/tiles2d/{name}/raster/{{z}}/{{x}}/{{y}}.png",
                       "tile_size": 256, "max_zoom": 2})
    descriptor = {
        "tilejson": "3.0.0", "name": "Demo points", "minzoom": 0, "maxzoom": ZOOM, "mudm:kind": "2d",
        "mudm:platform": "xenium", "mudm:bounds_um": [0, 0, 500, 500],
        "vector_layers": [{"id": "cells", "description": "polygon", "mudm:type": "polygon", "fields": {}},
                          {"id": "transcripts", "description": "point", "mudm:type": "point", "fields": {}}],
        "multiscale": {"axes": [{"name": "x", "type": "space", "unit": "micrometer"},
                                {"name": "y", "type": "space", "unit": "micrometer"}],
                       "coordinateTransformations": [{"type": "scale", "scale": [UM_PER_PX, UM_PER_PX]}]},
        "assets": assets}
    (root / "datasets" / name).mkdir(parents=True, exist_ok=True)
    (root / "datasets" / name / "tilejson.json").write_text(json.dumps(descriptor))
    catalog = json.loads((root / "pyramids.json").read_text())
    catalog["pyramids"].append({"id": name, "label": "Demo points", "kind": "2d",
                                "tilejson": f"datasets/{name}/tilejson.json",
                                "features": f"tiles2d/{name}/features.parquet/", "feature_count": 2,
                                "organism": "Mus musculus", "technique": "Xenium", "tissue": "Brain"})
    (root / "pyramids.json").write_text(json.dumps(catalog))
    return parts


def _in_box(xy_px: np.ndarray, box_um: list[float]) -> np.ndarray:
    um = xy_px.astype(np.float64) * UM_PER_PX
    return (um[:, 0] >= box_um[0]) & (um[:, 0] <= box_um[2]) & (um[:, 1] >= box_um[1]) & (um[:, 1] <= box_um[3])


def inside(box_um: list[float]) -> np.ndarray:
    """Which of ``make_points`` lie in ``box_um`` (edges included), from the stored float32 pixels."""
    return _in_box(make_points()[1], box_um)


def dense_inside(box_um: list[float], n: int) -> np.ndarray:
    """Which of ``dense_points(n)`` lie in ``box_um``."""
    return _in_box(dense_points(n)[2], box_um)


def footer_bytes(path: Path) -> int:
    """The length of the Parquet footer of ``path``, from the four bytes before its closing magic."""
    return int.from_bytes(path.read_bytes()[-8:-4], "little")


def group_bytes(path: Path, span: tuple[int, int, int, int], tags: bool) -> int:
    """The compressed bytes of the tile, id and position columns (and of ``tags``) in the row groups of ``path``
    whose tile statistics overlap ``span`` (``x first, x last, y first, y last``), read with pyarrow."""
    md = pq.ParquetFile(path).metadata
    wanted = {"tile_x", "tile_y", "feature_id", "positions"} | ({"tags"} if tags else set())
    total = 0
    for g in range(md.num_row_groups):
        chunks = [md.row_group(g).column(i) for i in range(md.row_group(g).num_columns)]
        x, y = (next(ch.statistics for ch in chunks if ch.path_in_schema == name) for name in ("tile_x", "tile_y"))
        if x.min <= span[1] and x.max >= span[0] and y.min <= span[3] and y.max >= span[2]:
            total += sum(ch.total_compressed_size for ch in chunks if ch.path_in_schema.split(".")[0] in wanted)
    return total


@pytest.fixture
def points_site(site) -> Path:
    add_points(site)
    return site


# ---- the tile grid ------------------------------------------------------------------------------------------

def test_the_tile_side_comes_from_the_rasters_pixel_grid(points_site, tmp_path):
    from mudm_mcp import regions
    from mudm_mcp.catalog_client import CatalogClient
    d = CatalogClient(points_site, cache_dir=tmp_path / "cache").descriptor("points2d")
    assert regions.tile_um(d, 3) == 64.0        # 256 px x 2**2 x 0.5 um / 2**3
    assert regions.tile_um(d, 2) == 128.0
    assert regions.tile_um({**d, "assets": [a for a in d["assets"] if a["role"] != "raster"]}, 3) is None
    assert regions.tile_um({**d, "multiscale": {}}, 3) is None


def test_the_tile_range_of_a_box_is_grown_by_a_quarter_tile_and_clipped():
    from mudm_mcp import regions
    assert regions.tile_range([70, 70, 120, 120], 64.0, 3) == (0, 2, 0, 2)      # 70 - 16 < 64 and 120 + 16 > 128
    assert regions.tile_range([81, 81, 111, 111], 64.0, 3) == (1, 1, 1, 1)
    assert regions.tile_range([-500, 0, 10, 9000], 64.0, 3) == (0, 0, 0, 7)
    assert regions.tile_range([600, 600, 700, 700], 64.0, 3) is None             # outside the grid


# ---- the tile table -----------------------------------------------------------------------------------------

def _client(site, tmp_path):
    from mudm_mcp.catalog_client import CatalogClient
    return CatalogClient(site, cache_dir=tmp_path / "cache")


def _level(client, name="points2d", zoom="max"):
    from mudm_mcp import levels
    return levels.open_level(client, name, zoom, "transcripts")


def test_the_tile_table_lists_each_files_tile_range_and_sizes(points_site, tmp_path):
    from mudm_mcp import regions
    c = _client(points_site, tmp_path)
    table = regions.tile_table(c, _level(c))
    assert table.column_names == regions.TILE_COLUMNS and table.num_rows == 8
    rows = sorted(stored_rows(*make_points()))
    for strip in range(4):
        mine = [r for r in rows if r[0] // 2 == strip]
        for half in range(2):
            got = table.to_pylist()[2 * strip + half]
            dealt = mine[half::2]
            assert got["part"] == f"zoom=3/transcripts_part_{2 * strip + half:03d}.mu.parquet"
            assert got["n_rows"] == len(dealt)
            assert (got["tx_min"], got["tx_max"]) == (min(r[0] for r in dealt), max(r[0] for r in dealt))
            assert (got["ty_min"], got["ty_max"]) == (min(r[1] for r in dealt), max(r[1] for r in dealt))
            assert got["footer_bytes"] > 0 and got["point_bytes"] > 0 and got["tags_bytes"] > 0
            assert got["groups"] == [{k: got[k] for k in GROUP_FIELDS}]       # one row group: the file itself
    assert regions.grid_holds(table) and regions.tag_keys(table) == ["gene_name"]


def test_the_tile_table_lists_the_row_groups_of_each_file(site, tmp_path):
    from mudm_mcp import regions
    parts = add_points(site, name="groups2d", row_group_size=16)
    c = _client(site, tmp_path)
    table = regions.tile_table(c, _level(c, "groups2d"))
    assert table.column_names == regions.TILE_COLUMNS and regions.grid_holds(table)
    leaves = site / "tiles2d" / "groups2d" / "features.parquet"
    for row, part in zip(table.to_pylist(), parts):
        stored = pq.read_table(leaves / part, columns=["tile_x", "tile_y"]).to_pylist()
        chunks = [stored[i:i + 16] for i in range(0, len(stored), 16)]
        assert len(chunks) > 1 and [g["n_rows"] for g in row["groups"]] == [len(chunk) for chunk in chunks]
        for g, chunk in zip(row["groups"], chunks):
            assert (g["tx_min"], g["tx_max"]) == (min(r["tile_x"] for r in chunk), max(r["tile_x"] for r in chunk))
            assert (g["ty_min"], g["ty_max"]) == (min(r["tile_y"] for r in chunk), max(r["tile_y"] for r in chunk))
            assert g["point_bytes"] > 0 and g["tags_bytes"] > 0
        for total in ("n_rows", "point_bytes", "tags_bytes"):
            assert sum(g[total] for g in row["groups"]) == row[total]


def test_a_file_without_rows_has_no_row_groups_and_is_not_read(site, tmp_path):
    from mudm_mcp import regions
    add_points(site, name="empty2d", empty_part=7)                  # one of the two files of the last strip
    c = _client(site, tmp_path)
    table = regions.tile_table(c, _level(c, "empty2d"))
    last = table.to_pylist()[7]
    assert (last["n_rows"], last["tx_min"], last["point_bytes"], last["groups"]) == (0, None, 0, [])
    assert last["footer_bytes"] > 0 and regions.grid_holds(table)
    box = [100.0, 100.0, 200.0, 200.0]                              # tile columns 1 to 3
    found = regions.count_points(c, _level(c, "empty2d"), box)
    assert found["count"] == int(inside(box).sum()) and (found["files_read"], found["files"]) == (4, 8)


def test_a_file_with_a_row_group_without_statistics_has_no_tile_range(site, tmp_path):
    from mudm_mcp import regions
    add_points(site, name="emptygroup2d", empty_group_part=2)       # a row group of no rows has no statistics
    c = _client(site, tmp_path)
    table = regions.tile_table(c, _level(c, "emptygroup2d"))
    third = table.to_pylist()[2]
    assert third["n_rows"] > 0 and [g["n_rows"] for g in third["groups"]] == [third["n_rows"], 0]
    assert third["groups"][0]["tx_min"] is not None and third["groups"][1]["tx_min"] is None
    assert third["tx_min"] is None and table.schema.metadata[b"mudm:grid"] == b"no tile statistics"


def test_statistics_on_one_tile_column_only_are_no_tile_statistics(site, tmp_path):
    from mudm_mcp import regions
    add_points(site, name="xonly2d", statistics=["tile_x", "feature_id"])
    c = _client(site, tmp_path)
    table = regions.tile_table(c, _level(c, "xonly2d"))
    assert all(r["tx_min"] is None and r["ty_max"] is None for r in table.to_pylist())
    assert all(g["tx_min"] is None and g["n_rows"] > 0 for r in table.to_pylist() for g in r["groups"])
    assert table.schema.metadata[b"mudm:grid"] == b"no tile statistics"


def test_a_table_cached_without_row_groups_is_built_again(points_site, tmp_path):
    from mudm_mcp import levels, regions
    c = _client(points_site, tmp_path)
    built = regions.tile_table(c, _level(c))
    path = levels.level_file(c, _level(c), "tiles")
    pq.write_table(built.select([name for name in built.column_names if name != "groups"]), path)
    again = regions.tile_table(c, _level(c))
    assert "groups" in again.column_names and again.equals(built) and regions.grid_holds(again)


def test_the_tile_table_is_cached(points_site, tmp_path):
    from mudm_mcp import cost, regions
    c = _client(points_site, tmp_path)
    first = regions.tile_table(c, _level(c))
    for part in (points_site / "tiles2d" / "points2d" / "features.parquet" / "zoom=3").glob("transcripts_*"):
        part.unlink()                                  # a second call must not need the leaves
    with cost.track() as tracker:
        again = regions.tile_table(c, _level(c))
    assert again.equals(first) and regions.grid_holds(again)
    assert "cache" in tracker.as_dict(0)["sources"]            # the descriptor read reports "remote"


def test_points_outside_their_tiles_fail_the_grid_check(site, tmp_path):
    from mudm_mcp import regions
    add_points(site, name="shifted2d", shift_px=100.0)         # 100 px of a 128 px tile
    c = _client(site, tmp_path)
    table = regions.tile_table(c, _level(c, "shifted2d"))
    assert table.num_rows == 8 and not regions.grid_holds(table)
    assert table.schema.metadata[b"mudm:grid"] == b"points outside their tiles"
    assert not regions.grid_holds(regions.tile_table(c, _level(c, "shifted2d")))   # the cached answer too


def test_files_without_tile_statistics_fail_the_grid_check(site, tmp_path):
    from mudm_mcp import regions
    add_points(site, name="nostats2d", statistics=False)
    c = _client(site, tmp_path)
    table = regions.tile_table(c, _level(c, "nostats2d"))
    assert not regions.grid_holds(table) and table.schema.metadata[b"mudm:grid"] == b"no tile statistics"


def test_files_are_split_by_tile_when_a_box_reads_less_than_half_the_level():
    from mudm_mcp import regions

    def layout(*ranges):
        return regions._layout(pa.table({
            "n_rows": [10] * len(ranges), "point_bytes": [100] * len(ranges),
            "tx_min": [r[0] for r in ranges], "tx_max": [r[1] for r in ranges],
            "ty_min": [r[2] for r in ranges], "ty_max": [r[3] for r in ranges]}))

    assert layout((0, 1, 0, 7), (2, 3, 0, 7), (4, 5, 0, 7), (6, 7, 0, 7)) is None      # a quarter each
    assert layout((0, 3, 0, 7), (4, 7, 0, 7)) == "files not split by tile"             # half each
    assert layout((0, 7, 0, 7)) == "files not split by tile"                           # one file
    assert layout((0, 7, 0, 7), (0, 7, 0, 6), (1, 7, 0, 7)) == "files not split by tile"
    assert layout((0, 0, 0, 0), (0, 0, 0, 0)) == "files not split by tile"             # one tile, as at zoom 0


def test_one_file_without_tile_statistics_fails_the_grid_check(site, tmp_path):
    from mudm_mcp import regions
    add_points(site, name="onenostats2d", no_statistics_part=5)
    c = _client(site, tmp_path)
    table = regions.tile_table(c, _level(c, "onenostats2d"))
    rows = table.to_pylist()
    assert rows[5]["tx_min"] is None and rows[5]["n_rows"] > 0 and rows[4]["tx_min"] is not None
    assert table.schema.metadata[b"mudm:grid"] == b"no tile statistics"


def test_files_that_each_hold_tiles_from_all_over_the_grid_are_not_read_by_region(site, tmp_path, monkeypatch):
    from mudm_mcp import regions
    add_points(site, name="unsplit2d", split=False)
    monkeypatch.setattr(regions, "_check_grid", lambda *a, **k: pytest.fail("a file was read to check the grid"))
    c = _client(site, tmp_path)
    table = regions.tile_table(c, _level(c, "unsplit2d"))
    assert {(r["tx_min"], r["tx_max"], r["ty_min"], r["ty_max"]) for r in table.to_pylist()} == {
        (0, 7, 0, 7), (0, 7, 0, 6)}
    assert table.schema.metadata[b"mudm:grid"] == b"files not split by tile" and not regions.grid_holds(table)
    assert regions.count_points(c, _level(c, "unsplit2d"), [0.0, 0.0, 50.0, 50.0]) is None


def test_an_id_stored_at_several_places_fails_the_grid_check(site, tmp_path):
    from mudm_mcp import regions
    add_points(site, name="multipoint2d", extra=SAME_ID_FAR)        # two of the four in each file of the far strip
    c = _client(site, tmp_path)
    table = regions.tile_table(c, _level(c, "multipoint2d"))
    assert table.schema.metadata[b"mudm:grid"] == b"ids at several positions" and not regions.grid_holds(table)


def test_a_point_must_lie_less_than_a_quarter_tile_beyond_its_tile():
    from mudm_mcp import regions
    tiles, ids = np.array([[0, 0], [1, 0]]), np.array([1, 2])

    def verdict(x_in_tile_0: float, x_in_tile_1: float) -> str:
        return regions._points_verdict(tiles, ids, np.array([[x_in_tile_0, 10.0], [x_in_tile_1, 10.0]]), 64.0)

    assert verdict(79.9, 48.0) == "ok"                      # 1.248 tiles into tile 0; a quarter tile before tile 1
    assert verdict(80.0, 100.0) == "points outside their tiles"     # 1.25 exactly: a box from x = 80 reads from
    assert regions.tile_range([80, 0, 90, 10], 64.0, 3)[:2] == (1, 1)      # tile 1 on, so tile 0 must not hold it
    assert verdict(10.0, 47.9) == "points outside their tiles"
    assert regions._points_verdict(np.array([[0, 0], [0, 0]]), np.array([7, 7]),
                                   np.array([[10.0, 10.0], [10.0, 10.5]]), 64.0) == "ids at several positions"


def test_the_tag_keys_are_those_of_the_checked_file_not_of_its_first_row(site, tmp_path):
    from mudm_mcp import regions
    add_points(site, name="notags2d", extra=NO_TAGS_FIRST)
    c = _client(site, tmp_path)
    first = pq.read_table(site / "tiles2d" / "notags2d" / "features.parquet" / "zoom=3" /
                          "transcripts_part_006.mu.parquet").slice(0, 1).to_pylist()[0]
    assert first["feature_id"] == 0 and first["tags"] == []
    assert regions.tag_keys(regions.tile_table(c, _level(c, "notags2d"))) == ["gene_name"]


def test_the_grid_check_passes_the_size_gate(points_site, tmp_path, monkeypatch):
    from mudm_mcp import cost, levels, regions, tools
    c = _client(points_site, tmp_path)
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 8 * regions.FOOTER_FETCH_BYTES + 100)   # the footers, no more
    with cost.track(), levels.budget():
        refused = regions.tile_table(c, _level(c))
    assert refused["status"] == "needs_confirmation" and "to check the tile grid" in refused["hint"]
    kept = pq.read_table(next((tmp_path / "cache").rglob("tiles_*.parquet")))
    assert kept.num_rows == 8 and b"mudm:grid" not in kept.schema.metadata
    monkeypatch.setattr(regions, "_read_ranges", lambda *a, **k: pytest.fail("the footers were read again"))
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 500_000_000)
    with cost.track(), levels.budget():
        assert regions.grid_holds(regions.tile_table(c, _level(c)))


def test_a_table_built_for_another_grid_is_not_reused(points_site, tmp_path):
    from mudm_mcp import levels, regions
    c = _client(points_site, tmp_path)
    regions.tile_table(c, _level(c))
    path = levels.level_file(c, _level(c), "tiles")
    assert regions._cached(path, {b"mudm:tile_um": b"64.0", b"mudm:um_per_unit": b"0.5"}) is not None
    assert regions._cached(path, {b"mudm:tile_um": b"32.0", b"mudm:um_per_unit": b"0.5"}) is None
    assert regions._cached(path, {b"mudm:tile_um": b"64.0", b"mudm:um_per_unit": b"0.25"}) is None


def test_a_file_that_cannot_be_read_is_named(points_site, tmp_path):
    from mudm_mcp import regions
    leaves = points_site / "tiles2d" / "points2d" / "features.parquet" / "zoom=3"
    (leaves / "transcripts_part_003.mu.parquet").write_bytes(b"not a parquet file")
    c = _client(points_site, tmp_path)
    with pytest.raises(ValueError, match="points2d zoom 3: cannot read zoom=3/transcripts_part_003"):
        regions.tile_table(c, _level(c))
    assert not list((tmp_path / "cache").rglob("tiles_*.parquet"))


def test_rows_with_several_vertices_fail_the_grid_check(site, tmp_path):
    from mudm_mcp import regions
    add_points(site, name="multi2d", vertices=2)
    c = _client(site, tmp_path)
    table = regions.tile_table(c, _level(c, "multi2d"))
    assert not regions.grid_holds(table) and table.schema.metadata[b"mudm:grid"] == b"rows with several vertices"


def test_no_tile_table_without_a_grid(site, tmp_path):
    from mudm_mcp import regions
    add_points(site, name="noraster2d", raster=False)
    c = _client(site, tmp_path)
    assert regions.tile_table(c, _level(c, "noraster2d")) is None
    assert not (tmp_path / "cache" / "noraster2d").exists()    # nothing was read or written


# ---- counting the points of a box ---------------------------------------------------------------------------

BOXES = [[0, 0, 300, 500], [100, 100, 200, 200], [64, 150, 64.75, 150], [63.5, 149, 64, 151],
         [128, 128, 128, 128], [300, 0, 310, 500], [480, 480, 520, 520], [0, 0, 16, 16]]


@pytest.mark.parametrize("box", BOXES)
def test_the_count_of_a_box_is_the_number_of_points_in_it(points_site, tmp_path, box):
    from mudm_mcp import regions
    c = _client(points_site, tmp_path)
    found = regions.count_points(c, _level(c), [float(v) for v in box])
    assert found["count"] == int(inside(box).sum())
    assert found["groups"] is None and found["files"] == 8


def test_a_point_stored_in_four_tiles_is_counted_once(points_site, tmp_path):
    from mudm_mcp import regions
    c = _client(points_site, tmp_path)
    found = regions.count_points(c, _level(c), [128.0, 128.0, 128.0, 128.0])    # (256, 256) px: a tile corner
    assert found["count"] == 1 and found["repeats"] == 3


def test_points_are_grouped_by_a_tag(points_site, tmp_path):
    import collections
    from mudm_mcp import regions
    c = _client(points_site, tmp_path)
    box = [100.0, 100.0, 300.0, 260.0]
    found = regions.count_points(c, _level(c), box, group_by="gene_name")
    _, _, genes = make_points()
    want = collections.Counter(g for g, keep in zip(genes, inside(box)) if keep)
    assert found["groups"] == dict(want) and sum(found["groups"].values()) == found["count"]
    assert list(found["groups"].values()) == sorted(want.values(), reverse=True)     # largest first


def test_a_group_that_is_not_a_tag_of_the_points_is_declined_before_a_read(points_site, tmp_path):
    from mudm_mcp import regions
    c = _client(points_site, tmp_path)
    regions.tile_table(c, _level(c))
    for part in (points_site / "tiles2d" / "points2d" / "features.parquet" / "zoom=3").glob("transcripts_*"):
        part.unlink()                                               # a read would fail
    assert regions.count_points(c, _level(c), [0.0, 0.0, 50.0, 50.0], group_by="gene") is None
    assert regions.known_tag_keys(c, _level(c)) == ["gene_name"]


def test_the_known_tag_keys_need_a_cached_table_whose_grid_holds(site, tmp_path):
    from mudm_mcp import regions
    add_points(site)
    add_points(site, name="shifted2d", shift_px=100.0)
    c = _client(site, tmp_path)
    assert regions.known_tag_keys(c, _level(c)) == []                # nothing cached, and nothing read for it
    assert not list((tmp_path / "cache").rglob("tiles_*.parquet"))
    regions.tile_table(c, _level(c, "shifted2d"))
    assert regions.known_tag_keys(c, _level(c, "shifted2d")) == []


def test_a_box_that_every_file_overlaps_is_left_to_the_feature_index(points_site, tmp_path):
    from mudm_mcp import regions
    c = _client(points_site, tmp_path)
    regions.tile_table(c, _level(c))
    for part in (points_site / "tiles2d" / "points2d" / "features.parquet" / "zoom=3").glob("transcripts_*"):
        part.unlink()                                               # a read would fail
    assert regions.count_points(c, _level(c), [0.0, 0.0, 500.0, 500.0]) is None
    assert regions.count_points(c, _level(c), [200.0, 0.0, 300.0, 500.0], max_bytes=10)["status"] == "needs_confirmation"


def test_only_the_files_whose_tiles_overlap_the_box_are_read(points_site, tmp_path):
    from mudm_mcp import regions
    c = _client(points_site, tmp_path)
    regions.tile_table(c, _level(c))                                # footers of all eight, once
    leaves = points_site / "tiles2d" / "points2d" / "features.parquet" / "zoom=3"
    for k in (4, 5, 6, 7):                                          # tile columns 4 to 7: beyond x = 256 um
        (leaves / f"transcripts_part_{k:03d}.mu.parquet").unlink()
    box = [100.0, 100.0, 200.0, 200.0]                              # tile columns 1 to 3
    found = regions.count_points(c, _level(c), box)
    assert found["count"] == int(inside(box).sum()) and found["files_read"] == 4
    assert regions.count_points(c, _level(c), [0.0, 0.0, 16.0, 16.0])["files_read"] == 2


def test_a_box_outside_the_grid_reads_nothing(points_site, tmp_path):
    from mudm_mcp import regions
    c = _client(points_site, tmp_path)
    regions.tile_table(c, _level(c))
    for part in (points_site / "tiles2d" / "points2d" / "features.parquet" / "zoom=3").glob("transcripts_*"):
        part.unlink()                                               # a read would fail
    found = regions.count_points(c, _level(c), [9000.0, 9000.0, 9500.0, 9500.0], group_by="gene_name")
    assert found["count"] == 0 and found["files_read"] == 0 and found["groups"] == {}


def test_the_read_passes_the_size_gate(points_site, tmp_path):
    from mudm_mcp import regions
    c = _client(points_site, tmp_path)
    box = [100.0, 100.0, 200.0, 200.0]
    refused = regions.count_points(c, _level(c), box, max_bytes=10)
    assert refused["status"] == "needs_confirmation" and refused["est_bytes"] > 10
    assert "4 of the 8 files" in refused["hint"] and "a smaller box" in refused["hint"]
    assert regions.count_points(c, _level(c), box, max_bytes=10, confirm_large=True)["count"] == int(inside(box).sum())


@pytest.mark.parametrize("tags", [False, True])
def test_the_estimate_counts_the_row_groups_whose_tiles_overlap_the_box(site, tmp_path, tags):
    from mudm_mcp import regions
    parts = add_points(site, name="groups2d", row_group_size=16)
    c = _client(site, tmp_path)
    leaves = [site / "tiles2d" / "groups2d" / "features.parquet" / part for part in parts[:2]]
    box = [81.0, 81.0, 111.0, 111.0]                                # tile (1, 1): the two files of the first strip
    refused = regions.count_points(c, _level(c, "groups2d"), box, group_by="gene_name" if tags else None,
                                   max_bytes=10)
    want = sum(footer_bytes(leaf) + group_bytes(leaf, (1, 1, 1, 1), tags) for leaf in leaves)
    whole = sum(footer_bytes(leaf) + group_bytes(leaf, (0, 7, 0, 7), tags) for leaf in leaves)
    assert refused["status"] == "needs_confirmation" and "2 of the 8 files" in refused["hint"]
    assert refused["est_bytes"] == want < whole


@pytest.mark.parametrize("box", BOXES)
def test_the_count_is_the_same_when_files_hold_several_row_groups(site, tmp_path, box):
    import collections
    from mudm_mcp import regions
    add_points(site, name="groups2d", row_group_size=16)
    c = _client(site, tmp_path)
    found = regions.count_points(c, _level(c, "groups2d"), [float(v) for v in box], group_by="gene_name")
    _, _, genes = make_points()
    assert found["count"] == int(inside(box).sum())
    assert found["groups"] == dict(collections.Counter(g for g, keep in zip(genes, inside(box)) if keep))


def test_the_footers_pass_the_size_gate(points_site, tmp_path, monkeypatch):
    from mudm_mcp import regions, tools
    c = _client(points_site, tmp_path)
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    refused = regions.count_points(c, _level(c), [0.0, 0.0, 50.0, 50.0])
    assert refused["status"] == "needs_confirmation" and refused["est_bytes"] == 8 * regions.FOOTER_FETCH_BYTES
    assert "footers" in refused["hint"]
    assert not list((tmp_path / "cache").rglob("tiles_*.parquet"))


@pytest.mark.parametrize("name, options", [("shifted2d", {"shift_px": 100.0}), ("nostats2d", {"statistics": False}),
                                           ("multi2d", {"vertices": 2}), ("noraster2d", {"raster": False}),
                                           ("unsplit2d", {"split": False}), ("multipoint2d", {"extra": SAME_ID_FAR})])
def test_a_level_that_cannot_be_read_by_region_is_declined(site, tmp_path, name, options):
    from mudm_mcp import regions
    add_points(site, name=name, **options)
    c = _client(site, tmp_path)
    assert regions.count_points(c, _level(c, name), [0.0, 0.0, 50.0, 50.0]) is None


def test_a_file_with_rows_of_several_vertices_declines_the_read(site, tmp_path):
    from mudm_mcp import regions
    add_points(site, name="mixed2d", two_vertex_part=0)             # the grid is checked on another file
    c = _client(site, tmp_path)
    assert regions.grid_holds(regions.tile_table(c, _level(c, "mixed2d")))
    assert regions.count_points(c, _level(c, "mixed2d"), [400.0, 0.0, 450.0, 50.0])["count"] == int(
        inside([400, 0, 450, 50]).sum())                            # tile columns 5 to 7: other files
    assert regions.count_points(c, _level(c, "mixed2d"), [0.0, 0.0, 50.0, 50.0]) is None
    table = regions.tile_table(c, _level(c, "mixed2d"))             # the level is not read by region again
    assert table.schema.metadata[b"mudm:grid"] == b"rows with several vertices"
    for part in (site / "tiles2d" / "mixed2d" / "features.parquet" / "zoom=3").glob("transcripts_*"):
        part.unlink()
    assert regions.count_points(c, _level(c, "mixed2d"), [400.0, 0.0, 450.0, 50.0]) is None


def test_an_id_at_several_places_found_in_a_read_declines_the_level(site, tmp_path):
    from mudm_mcp import regions
    add_points(site, name="multipoint2d", extra=SAME_ID_NEAR)       # the grid is checked on a file far from them
    c = _client(site, tmp_path)
    assert regions.grid_holds(regions.tile_table(c, _level(c, "multipoint2d")))
    assert regions.count_points(c, _level(c, "multipoint2d"), [0.0, 0.0, 8.0, 8.0]) is None
    table = regions.tile_table(c, _level(c, "multipoint2d"))
    assert table.schema.metadata[b"mudm:grid"] == b"ids at several positions"
    for part in (site / "tiles2d" / "multipoint2d" / "features.parquet" / "zoom=3").glob("transcripts_*"):
        part.unlink()
    assert regions.count_points(c, _level(c, "multipoint2d"), [400.0, 0.0, 450.0, 50.0]) is None


def test_a_file_of_the_box_that_cannot_be_read_is_named(points_site, tmp_path):
    from mudm_mcp import regions
    c = _client(points_site, tmp_path)
    regions.tile_table(c, _level(c))
    leaves = points_site / "tiles2d" / "points2d" / "features.parquet" / "zoom=3"
    (leaves / "transcripts_part_001.mu.parquet").write_bytes(b"not a parquet file")
    with pytest.raises(ValueError, match="points2d zoom 3: cannot read zoom=3/transcripts_part_001"):
        regions.count_points(c, _level(c), [0.0, 0.0, 16.0, 16.0])


def test_other_layers_are_declined_before_anything_is_read(points_site, tmp_path):
    from mudm_mcp import levels, regions
    c = _client(points_site, tmp_path)
    assert regions.count_points(c, levels.open_level(c, "points2d", "max", "cells"), [0.0, 0.0, 50.0, 50.0]) is None
    assert regions.count_points(c, levels.open_level(c, "demo3d"), [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]) is None
    assert not list((tmp_path / "cache").rglob("tiles_*.parquet"))


# ---- count_features on a point layer ------------------------------------------------------------------------

def _count(client, box=None, name="points2d", **kwargs):
    from mudm_mcp.spatial import count_features
    return count_features(client, name, bbox_um=box, layer="transcripts", zoom=kwargs.pop("zoom", "max"), **kwargs)


def _through_the_index(client, monkeypatch, box, **kwargs):
    """The same count with the region read switched off: the level-wide feature index answers."""
    from mudm_mcp import regions
    with monkeypatch.context() as m:
        m.setattr(regions, "count_points", lambda *a, **k: None)
        return _count(client, box, **kwargs)


def test_count_features_reads_a_point_layer_by_region(points_site, tmp_path):
    c = _client(points_site, tmp_path)
    box = [100, 100, 200, 200]
    r = _count(c, box)
    assert r["status"] == "ok" and r["count"] == int(inside(box).sum())
    assert (r["dataset"], r["layer"], r["zoom"]) == ("points2d", "transcripts", 3)
    assert r["region"] == {"bbox_um": [100.0, 100.0, 200.0, 200.0], "mode": "centroid", "zoom": 3,
                           "files_read": 4, "files": 8}
    assert r["level"] == {"zoom": 3, "layer": "transcripts", "complete": True, "n_features": None,
                          "n_features_total": None}
    assert r["total_features"] is None and r["count_distinct_links"] is None and r["extent_um"] is None
    assert r["bounds_um"] == [0, 0, 500, 500] and r["units"]["um_per_unit"] == 0.5 and r["groups"] is None
    assert "inside bbox_um" in r["method"] and "Read 4 of the 8 files of zoom 3" in r["note"]
    assert not list((tmp_path / "cache").rglob("skeleton_*.parquet"))        # no level-wide read


@pytest.mark.parametrize("box", BOXES)
def test_the_region_read_and_the_feature_index_give_the_same_count(points_site, tmp_path, monkeypatch, box):
    by_region = _count(_client(points_site, tmp_path / "a"), box, group_by="gene_name")
    by_index = _through_the_index(_client(points_site, tmp_path / "b"), monkeypatch, box, group_by="gene_name")
    assert by_index["total_features"] == 606 and by_region["total_features"] is None    # two different paths
    assert by_region["count"] == by_index["count"] == int(inside(box).sum())
    assert by_region["groups"] == by_index["groups"]
    assert (by_region["bbox_um"], by_region["mode"]) == (by_index["bbox_um"], by_index["mode"])
    assert set(by_region) == set(by_index)


def test_a_count_without_a_box_is_not_a_region_read(points_site, tmp_path):
    r = _count(_client(points_site, tmp_path))
    assert r["count"] == 606 and r["total_features"] == 606
    assert not list((tmp_path / "cache").rglob("tiles_*.parquet"))


def test_a_cached_feature_index_answers_before_a_region_read(points_site, tmp_path, monkeypatch):
    from mudm_mcp import regions
    c = _client(points_site, tmp_path)
    box = [100, 100, 200, 200]
    _through_the_index(c, monkeypatch, box)                         # builds and caches the index
    monkeypatch.setattr(regions, "count_points", lambda *a, **k: pytest.fail("the region read was used"))
    r = _count(c, box)
    assert r["count"] == int(inside(box).sum()) and r["total_features"] == 606


@pytest.mark.parametrize("name, options", [("shifted2d", {"shift_px": 100.0}), ("mixed2d", {"two_vertex_part": 0}),
                                           ("noraster2d", {"raster": False}), ("unsplit2d", {"split": False})])
def test_a_level_declined_by_the_region_read_is_counted_through_the_index(site, tmp_path, name, options):
    add_points(site, name=name, **options)
    r = _count(_client(site, tmp_path), [0, 0, 50, 50], name=name)
    assert r["status"] == "ok" and r["total_features"] == 606       # the index path's field
    shift_um = options.get("shift_px", 0.0) * UM_PER_PX
    assert r["count"] == int(inside([-shift_um, -shift_um, 50 - shift_um, 50 - shift_um]).sum())


def test_a_box_that_every_file_overlaps_is_counted_through_the_index(points_site, tmp_path):
    r = _count(_client(points_site, tmp_path), [0, 0, 500, 500], group_by="gene_name")
    assert r["count"] == 606 and r["total_features"] == 606 and "files_read" not in r["region"]


def test_a_feature_of_several_points_is_counted_where_its_centroid_lies(site, tmp_path):
    add_points(site, name="multipoint2d", extra=SAME_ID_NEAR)       # id 9001: centroid at (25, 25) px = 12.5 um
    c = _client(site, tmp_path)
    small, large = [0, 0, 8, 8], [0, 0, 16, 16]                     # one of its points lies in the small box
    r = _count(c, small, name="multipoint2d")
    assert r["total_features"] == 607 and r["count"] == int(inside(small).sum())
    assert _count(c, large, name="multipoint2d")["count"] == int(inside(large).sum()) + 1


@pytest.mark.parametrize("box", BOXES[:5])
def test_a_point_intersects_a_box_when_it_lies_in_it(points_site, tmp_path, monkeypatch, box):
    by_region = _count(_client(points_site, tmp_path / "a"), box, mode="intersects")
    by_index = _through_the_index(_client(points_site, tmp_path / "b"), monkeypatch, box, mode="intersects")
    assert by_region["total_features"] is None and by_index["total_features"] == 606
    assert by_region["count"] == by_index["count"] == int(inside(box).sum())
    assert by_region["mode"] == by_index["mode"] == "intersects"


def test_a_point_without_the_tag_is_grouped_as_none_on_both_paths(site, tmp_path, monkeypatch):
    add_points(site, name="notags2d", extra=NO_TAGS_FIRST)          # (800, 10) px = (400, 5) um, no tags
    box = [380, 0, 420, 60]
    by_region = _count(_client(site, tmp_path / "a"), box, name="notags2d", group_by="gene_name")
    by_index = _through_the_index(_client(site, tmp_path / "b"), monkeypatch, box, name="notags2d",
                                  group_by="gene_name")
    assert by_region["total_features"] is None and by_region["groups"]["(none)"] == 1
    assert (by_region["count"], by_region["groups"]) == (by_index["count"], by_index["groups"])


def test_a_refused_region_read_is_returned(points_site, tmp_path):
    r = _count(_client(points_site, tmp_path), [100, 100, 200, 200], max_bytes=10)
    assert r["status"] == "needs_confirmation" and "4 of the 8 files" in r["hint"]


def test_a_coarser_zoom_says_it_may_not_hold_every_point(points_site, tmp_path):
    ids, xy, _ = make_points()
    box = [100, 100, 300, 300]
    r = _count(_client(points_site, tmp_path), box, zoom=2)
    assert r["count"] == int((inside(box) & (ids % 4 == 0)).sum()) and r["level"]["complete"] is None
    assert "not known whether zoom 2 holds every feature of layer transcripts" in r["note"]
    assert "zoom 3 (full resolution) does" in r["note"]


def test_an_empty_box_says_where_the_data_is(points_site, tmp_path):
    c = _client(points_site, tmp_path)
    r = _count(c, [9000, 9000, 9500, 9500])
    assert r["count"] == 0 and "outside the dataset's bounds" in r["note"] and "not pixels" in r["note"]
    r = _count(c, [0.01, 0.01, 0.02, 0.02])
    assert r["count"] == 0 and "No point lies in the box" in r["note"] and "pixels" not in r["note"]


def test_repeated_rows_are_reported(points_site, tmp_path):
    r = _count(_client(points_site, tmp_path), [128, 128, 128, 128])
    assert r["count"] == 1 and "3 stored rows repeat" in r["note"]


def test_many_groups_are_cut_to_the_largest(points_site, tmp_path, monkeypatch):
    from mudm_mcp import spatial
    monkeypatch.setattr(spatial, "MAX_GROUPS", 2)
    r = _count(_client(points_site, tmp_path), [0, 0, 300, 500], group_by="gene_name")
    assert r["region"]["files_read"] == 6 and len(r["groups"]) == 2 and "the 2 largest of 5 values" in r["note"]
    assert list(r["groups"].values()) == sorted(r["groups"].values(), reverse=True)


def test_a_group_that_is_no_tag_and_no_table_column_is_an_error_without_a_level_wide_read(points_site, tmp_path):
    c = _client(points_site, tmp_path)
    with pytest.raises(ValueError, match=r"tags has no key 'gene' in points2d; available keys: gene_name\. "
                                         r"group_by also takes a column of a wide attribute table"):
        _count(c, [0, 0, 50, 50], group_by="gene")
    assert not list((tmp_path / "cache").rglob("skeleton_*.parquet"))


def test_a_column_of_a_wide_attribute_table_is_told_from_one_that_is_not(site, tmp_path):
    from mudm_mcp import spatial, tools
    c = _client(site, tmp_path)
    wide = tools.facet_assets(c, "demo3d")[0]
    assert wide["layout"] == "wide" and spatial._wide_column(c, "demo3d", wide["columns"][-1])
    assert not spatial._wide_column(c, "demo3d", "no_such_column")
    assert not spatial._wide_column(c, "demo2d", "gene")             # a long table
    add_points(site)
    assert not spatial._wide_column(c, "points2d", "gene")           # no table


def test_feature_ids_above_32_bits_are_counted_once_each(site, tmp_path, monkeypatch):
    add_points(site, name="wide2d", id_offset=2**32 + 5)            # as the largest live entry stores them
    box = [100, 100, 300, 260]
    r = _count(_client(site, tmp_path / "a"), box, name="wide2d", group_by="gene_name")
    assert r["count"] == int(inside(box).sum()) and sum(r["groups"].values()) == r["count"]
    assert _count(_client(site, tmp_path / "a"), [128, 128, 128, 128], name="wide2d")["count"] == 1
    by_index = _through_the_index(_client(site, tmp_path / "b"), monkeypatch, box, name="wide2d",
                                  group_by="gene_name")
    assert (by_index["count"], by_index["groups"]) == (r["count"], r["groups"])


# ---- over HTTP ----------------------------------------------------------------------------------------------

def test_over_http_a_region_read_fetches_the_selected_files_and_measures_it(http_site, tmp_path):
    from mudm_mcp import cost, levels
    from mudm_mcp.catalog_client import CatalogClient
    add_points(http_site.root, http_site.url)
    c = CatalogClient(http_site.url, tmp_path / "cache")
    box = [100, 100, 200, 200]                                      # tile columns 1 to 3: files 0 to 3
    http_site.reset()
    with cost.track() as tracker, levels.budget():
        first = _count(c, box, group_by="gene_name")
    measured = tracker.as_dict(0.0)
    assert first["count"] == int(inside(box).sum()) and first["region"]["files_read"] == 4
    assert measured["bytes_estimated"] is False and measured["bytes_fetched"] == http_site.bytes_sent > 0
    http_site.reset()
    with cost.track() as tracker, levels.budget():                  # the tile table is cached now
        second = _count(c, box, group_by="gene_name")
    assert (second["count"], second["groups"]) == (first["count"], first["groups"])
    leaves = {path.rsplit("/", 1)[-1] for path in http_site.paths if ".parquet" in path}
    assert leaves == {f"transcripts_part_{k:03d}.mu.parquet" for k in range(4)}
    again = tracker.as_dict(0.0)
    assert again["bytes_fetched"] == http_site.bytes_sent and again["bytes_fetched"] < measured["bytes_fetched"]


def test_the_answer_over_http_is_the_answer_from_a_directory(http_site, points_site, tmp_path):
    from mudm_mcp.catalog_client import CatalogClient
    add_points(http_site.root, http_site.url)
    box = [63.5, 100, 300, 260]
    over_http = _count(CatalogClient(http_site.url, tmp_path / "cache_http"), box, group_by="gene_name")
    on_disk = _count(_client(points_site, tmp_path), box, group_by="gene_name")
    for key in ("count", "groups", "region", "level", "note"):
        assert over_http[key] == on_disk[key], key


DENSE = 120_000                        # points of the dense file: 1.7 MB, the size at which reading ahead shows


def _dense_site(http_site, tmp_path, **options):
    """``(client, parts)`` of the HTTP site with ``DENSE`` further points in a ninth file, its tile table built."""
    from mudm_mcp import regions
    from mudm_mcp.catalog_client import CatalogClient
    parts = add_points(http_site.root, http_site.url, dense=DENSE, **options)
    c = CatalogClient(http_site.url, tmp_path / "cache")
    assert regions.grid_holds(regions.tile_table(c, _level(c)))
    return c, parts


def test_over_http_a_read_by_tag_whose_files_exceed_the_limit_is_fetched_without_reading_ahead(http_site, tmp_path):
    from mudm_mcp import cost, levels, regions
    c, parts = _dense_site(http_site, tmp_path, row_group_size=8_192)
    box = [81.0, 81.0, 111.0, 111.0]                                # tile (1, 1): 3 of the 15 row groups
    est = regions.count_points(c, _level(c), box, group_by="gene_name", max_bytes=10)["est_bytes"]
    dense_file = (http_site.root / "tiles2d" / "points2d" / "features.parquet" / parts[-1]).stat().st_size
    limit = int(1.2 * est)                                          # room for the estimate, not for the files whole
    assert est < dense_file / 2 and limit < dense_file
    http_site.reset()
    with cost.track() as tracker, levels.budget():
        found = regions.count_points(c, _level(c), box, group_by="gene_name", max_bytes=limit)
    assert found["count"] == int(inside(box).sum()) + int(dense_inside(box, DENSE).sum())
    assert found["files_read"] == 3 and sum(found["groups"].values()) == found["count"]
    assert tracker.as_dict(0.0)["bytes_fetched"] == http_site.bytes_sent <= 1.1 * est


def test_over_http_what_the_call_has_fetched_counts_against_the_limit(http_site, tmp_path):
    from mudm_mcp import cost, levels, regions, tools
    c, parts = _dense_site(http_site, tmp_path, row_group_size=8_192)
    box = [81.0, 81.0, 111.0, 111.0]
    est = regions.count_points(c, _level(c), box, group_by="gene_name", max_bytes=10)["est_bytes"]
    http_site.reset()
    with cost.track(), levels.budget():
        cost.add(tools.DEFAULT_MAX_BYTES - int(1.2 * est), "remote", http=True)     # as the footers a first call reads
        found = regions.count_points(c, _level(c), box, group_by="gene_name")       # the default limit
    assert found["count"] == int(inside(box).sum()) + int(dense_inside(box, DENSE).sum())
    assert http_site.bytes_sent <= 1.1 * est                        # what is left has no room for the files whole


def _dense_requests(http_site, parts) -> int:
    """The GET requests the site has had for the dense file."""
    return sum(1 for e in http_site.log if e[0] == "GET" and e[1].endswith(parts[-1].rsplit("/", 1)[-1]))


def test_over_http_a_read_by_tag_whose_files_fit_the_limit_keeps_reading_ahead(http_site, tmp_path):
    from mudm_mcp import regions
    c, parts = _dense_site(http_site, tmp_path, row_group_size=8_192)
    box = [81.0, 81.0, 111.0, 111.0]                                # tile (1, 1): 3 of the 15 row groups, as above
    leaves = [http_site.root / "tiles2d" / "points2d" / "features.parquet" / part for part in (*parts[:2], parts[-1])]
    http_site.reset()
    found = regions.count_points(c, _level(c), box, group_by="gene_name")   # the default limit: the files fit whole
    assert found["count"] == int(inside(box).sum()) + int(dense_inside(box, DENSE).sum())
    assert found["files_read"] == 3 and http_site.bytes_sent <= sum(leaf.stat().st_size for leaf in leaves)
    assert 0 < _dense_requests(http_site, parts) < 30               # 18 with 64 KiB blocks (9 with 256 KiB); 42 without reading ahead


def test_over_http_row_groups_that_are_all_read_are_read_ahead(http_site, tmp_path):
    from mudm_mcp import regions
    c, parts = _dense_site(http_site, tmp_path, row_group_size=8_192)
    box = [10.0, 0.0, 100.0, 512.0]                                 # tile columns 0 and 1, every tile row
    leaves = [http_site.root / "tiles2d" / "points2d" / "features.parquet" / part for part in (*parts[:2], parts[-1])]
    whole = sum(footer_bytes(leaf) + group_bytes(leaf, (0, 7, 0, 7), True) for leaf in leaves)
    assert regions.count_points(c, _level(c), box, group_by="gene_name", max_bytes=10)["est_bytes"] == whole
    http_site.reset()
    found = regions.count_points(c, _level(c), box, group_by="gene_name", max_bytes=10, confirm_large=True)
    assert found["count"] == int(inside(box).sum()) + int(dense_inside(box, DENSE).sum())
    assert found["files_read"] == 3 and http_site.bytes_sent <= 1.1 * whole     # over the limit, and nothing skipped
    assert 0 < _dense_requests(http_site, parts) < 80               # 52 with 64 KiB blocks (38 with 256 KiB); 261 without reading ahead


def test_over_http_a_read_that_skips_little_keeps_reading_ahead(http_site, tmp_path):
    from mudm_mcp import regions
    c, parts = _dense_site(http_site, tmp_path, row_group_size=114_000)     # two row groups: the last holds tile (1, 7)
    box = [10.0, 0.0, 100.0, 300.0]                                 # tile columns 0 and 1, tile rows 0 to 4
    leaves = [http_site.root / "tiles2d" / "points2d" / "features.parquet" / part for part in (*parts[:2], parts[-1])]
    whole = sum(footer_bytes(leaf) + group_bytes(leaf, (0, 7, 0, 7), True) for leaf in leaves)
    est = regions.count_points(c, _level(c), box, group_by="gene_name", max_bytes=10)["est_bytes"]
    assert 0 < whole - est < regions.SKIPPED_SHARE * est            # as a live file of over 1,048,576 rows
    http_site.reset()
    found = regions.count_points(c, _level(c), box, group_by="gene_name", max_bytes=est)   # no room for the files whole
    assert found["count"] == int(inside(box).sum()) + int(dense_inside(box, DENSE).sum())
    assert http_site.bytes_sent <= 1.1 * est
    assert 0 < _dense_requests(http_site, parts) < 45               # 28 with 64 KiB blocks (9 with 256 KiB); 62 without reading ahead


def test_over_http_a_count_without_a_tag_keeps_reading_ahead(http_site, tmp_path):
    from mudm_mcp import regions
    c, parts = _dense_site(http_site, tmp_path, row_group_size=8_192)
    box = [81.0, 0.0, 111.0, 512.0]                                 # tile column 1: about half of the row groups
    est = regions.count_points(c, _level(c), box, max_bytes=10)["est_bytes"]
    dense_leaf = http_site.root / "tiles2d" / "points2d" / "features.parquet" / parts[-1]
    assert est < 0.6 * dense_leaf.stat().st_size and est < group_bytes(dense_leaf, (0, 7, 0, 7), False)
    http_site.reset()
    found = regions.count_points(c, _level(c), box, max_bytes=est)  # no room for the files whole
    assert found["count"] == int(inside(box).sum()) + int(dense_inside(box, DENSE).sum())
    assert http_site.bytes_sent <= 1.1 * est                        # the ids and points are fetched exactly
    assert 0 < _dense_requests(http_site, parts) < 30               # 17 with 64 KiB blocks (9 with 256 KiB); 98 without reading ahead


def test_over_http_a_file_of_one_row_group_is_read_ahead_as_before(http_site, tmp_path):
    from mudm_mcp import regions
    c, parts = _dense_site(http_site, tmp_path)
    box = [81.0, 81.0, 111.0, 111.0]
    http_site.reset()
    found = regions.count_points(c, _level(c), box, group_by="gene_name", max_bytes=10, confirm_large=True)
    assert found["count"] == int(inside(box).sum()) + int(dense_inside(box, DENSE).sum())
    assert 0 < _dense_requests(http_site, parts) < 36               # 28 with 64 KiB blocks (9 with 256 KiB); 42 without reading ahead


def test_a_duckdb_build_without_the_setting_reads_as_it_reads():
    import duckdb
    from mudm_mcp import regions

    class Con:
        def execute(self, sql):
            raise duckdb.CatalogException("unrecognized configuration parameter")

    regions._no_read_ahead(Con())                                   # the read goes on; its bytes are measured

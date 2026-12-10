"""The per-level feature index: vertex counts, bytes, centroid and bounding box per feature, in micrometres."""
import struct

import numpy as np
import pyarrow as pa
import pytest

from mudm_mcp import cost, index, levels, tools
from mudm_mcp.catalog_client import CatalogClient


def test_index_coarse_level(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    ix = index.get_index(c, levels.open_level(c, "demo3d", zoom=0)).to_pylist()
    n1 = next(r for r in ix if r["feature_id"] == 1)
    assert (n1["link"], n1["n_rows"], n1["n_vertices"], n1["n_triangles"]) == ("1001", 1, 3, 1)
    assert n1["xmin_um"] == pytest.approx(1.0) and n1["xmax_um"] == pytest.approx(1.3)   # nanometres → µm
    assert n1["parts"] == ["zoom=0/part_000.mu.parquet"]


def test_split_feature_is_one_row(site, tmp_path):                         # Review Focus 4
    c = CatalogClient(site, tmp_path / "cache")
    ix = index.get_index(c, levels.open_level(c, "demo3d", zoom=1)).to_pylist()
    assert len(ix) == 5
    n1 = next(r for r in ix if r["feature_id"] == 1)
    assert (n1["n_rows"], n1["n_vertices"]) == (2, 6)
    assert n1["xmin_um"] == pytest.approx(1.0) and n1["xmax_um"] == pytest.approx(1.3)


def test_index_is_gated_and_cached(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=0)
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    assert index.get_index(c, lv)["status"] == "needs_confirmation"
    assert index.get_index(c, lv, build=False) is None
    assert index.get_index(c, lv, confirm_large=True).num_rows == 5
    assert index.get_index(c, lv).num_rows == 5          # cached: no gate


def test_2d_index_and_bounds(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    ix = index.get_index(c, levels.open_level(c, "demo2d", zoom=0))
    assert ix["cz_um"].null_count == 4 and ix["link"].to_pylist() == ["1", "2", "3", "4"]
    assert index.bounds_um(ix) == pytest.approx([95 * 0.2125, 95 * 0.2125, 2005 * 0.2125, 2005 * 0.2125])


# ---- beyond the brief: the reduction, the schema, the cache and the rulings of the addendum ----------------

@pytest.mark.parametrize("typ", [pa.large_binary(), pa.binary()])
def test_row_stats_handles_empty_null_sliced_and_ragged(typ):       # moved from test_spatial (_centroid_sums)
    tri = struct.pack("<6f", 0, 0, 3, 0, 0, 3)
    pt = struct.pack("<2f", 5, 7)
    arr = pa.array([tri, b"", None, pt, tri], typ)
    s = index.row_stats(arr, None, 2)
    assert s["n_vertices"].tolist() == [3, 0, 0, 1, 3] and s["n_triangles"].tolist() == [0] * 5
    assert s["sums"].tolist() == [[3, 3], [0, 0], [0, 0], [5, 7], [3, 3]]
    assert s["n_bytes"].tolist() == [24, 0, 0, 8, 24]
    assert s["mins"][0].tolist() == [0, 0] and s["maxs"][0].tolist() == [3, 3] and s["maxs"][3].tolist() == [5, 7]
    assert np.isnan(s["mins"][1:3]).all() and np.isnan(s["maxs"][1:3]).all()     # no vertices: no bounds
    s2 = index.row_stats(arr.slice(3), None, 2)                    # sliced arrays keep a buffer offset
    assert s2["n_vertices"].tolist() == [1, 3] and s2["sums"].tolist() == [[5, 7], [3, 3]]
    assert s2["mins"].tolist() == [[5, 7], [0, 0]]
    ragged = pa.array([tri + b"\x00\x00", pt], typ)               # 2 stray bytes after the last whole vertex
    s3 = index.row_stats(ragged, None, 2)
    assert s3["n_vertices"].tolist() == [3, 1] and s3["sums"].tolist() == [[3, 3], [5, 7]]
    assert s3["maxs"].tolist() == [[3, 3], [5, 7]] and s3["n_bytes"].tolist() == [26, 8]
    empty = index.row_stats(pa.array([], typ), None, 2)
    assert empty["n_vertices"].tolist() == [] and empty["sums"].shape == empty["mins"].shape == (0, 2)
    assert np.all(index.row_stats(pa.array([None, b""], typ), None, 2)["sums"] == 0)


def test_row_stats_counts_triangles_and_bytes_in_3d():
    pos = pa.array([struct.pack("<9f", 1, 2, 3, 4, 5, 6, 7, 8, 9), b""], pa.large_binary())
    idx = pa.array([struct.pack("<6I", 0, 1, 2, 0, 2, 1), None], pa.binary())
    s = index.row_stats(pos, idx, 3)
    assert s["n_vertices"].tolist() == [3, 0] and s["n_triangles"].tolist() == [2, 0]
    assert s["n_bytes"].tolist() == [36 + 24, 0] and s["sums"][0].tolist() == [12, 15, 18]
    assert s["mins"][0].tolist() == [1, 2, 3] and s["maxs"][0].tolist() == [7, 8, 9]


def test_row_stats_ignores_the_bytes_behind_a_null():
    validity = pa.array([False, True]).buffers()[1]                # row 0 is null but its offsets span 8 bytes
    offsets = pa.py_buffer(np.array([0, 8, 16], np.int32).tobytes())
    arr = pa.Array.from_buffers(pa.binary(), 2, [validity, offsets, pa.py_buffer(struct.pack("<4f", 1, 2, 3, 4))])
    s = index.row_stats(arr, None, 2)
    assert s["n_vertices"].tolist() == [0, 1] and s["n_bytes"].tolist() == [0, 8]
    assert s["sums"].tolist() == [[0, 0], [3, 4]] and np.isnan(s["mins"][0]).all()


def test_split_features_merge_bounds_and_weight_the_centroid(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    n1 = next(r for r in index.get_index(c, levels.open_level(c, "demo3d", zoom=1)).to_pylist()
              if r["feature_id"] == 1)
    # vertices x 1000, 1150, 1000 | 1150, 1300, 1150 nm; y and z 0, 0, 300 in each half
    assert (n1["cx_um"], n1["cy_um"], n1["cz_um"]) == pytest.approx((1.125, 0.1, 0.1))
    assert (n1["zmin_um"], n1["zmax_um"], n1["n_triangles"], n1["n_bytes"]) == (0, pytest.approx(0.3), 2, 96)
    assert n1["parts"] == ["zoom=1/part_000.mu.parquet"]
    c3 = next(r for r in index.get_index(c, levels.open_level(c, "demo2d", zoom=1)).to_pylist()
              if r["feature_id"] == 3)                              # halves x 995..1000 and 1000..1005 px
    assert c3["n_rows"] == 2 and (c3["xmin_um"], c3["xmax_um"]) == pytest.approx((995 * 0.2125, 1005 * 0.2125))
    assert c3["cx_um"] == pytest.approx(1000 * 0.2125) and c3["zmin_um"] is None


def test_index_schema_and_path(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo2d", zoom=1)
    ix = index.get_index(c, lv)
    assert ix.column_names == index.INDEX_COLUMNS and ix["feature_id"].to_pylist() == [1, 2, 3, 4]
    assert ix.schema.field("link").type == pa.string() and ix.schema.field("parts").type == pa.list_(pa.string())
    assert all(ix.schema.field(n).type == pa.int64() for n in ("n_rows", "n_vertices", "n_triangles", "n_bytes"))
    assert all(ix.schema.field(n).type == pa.float64() for n in index.INDEX_COLUMNS[6:15])
    assert index.index_path(c, lv) == tmp_path / "cache" / "demo2d" / "index" / c.revision("demo2d") / "features_z1_cells.parquet"
    assert index.index_path(c, lv).is_file()
    assert index.bounds_um(index.get_index(c, levels.open_level(c, "demo3d"))) == pytest.approx(
        [1.0, 0, 0, 5.3, 0.3, 0.3])


def test_no_link_and_metres(site, tmp_path):                          # anatomy3d: no link key, vertices in m
    c = CatalogClient(site, tmp_path / "cache")
    ix = index.get_index(c, levels.open_level(c, "anatomy3d")).to_pylist()
    assert [r["link"] for r in ix] == [None, None]
    assert (ix[0]["xmax_um"], ix[1]["xmin_um"]) == pytest.approx((1e5, 2e5))


def test_a_feature_without_vertices_keeps_null_coordinates(site, tmp_path):
    from conftest import write_3d_leaf
    write_3d_leaf(site / "tiles" / "demo3d" / "features.parquet" / "zoom=0" / "part_001.mu.parquet",
                  [(4, [4000, 0, 0, 4300, 0, 0, 4000, 300, 300], {"body_id": "1004"}),
                   (5, [], {"body_id": "1005"}, (0, 0, 0), [])])
    c = CatalogClient(site, tmp_path / "cache")
    ix = index.get_index(c, levels.open_level(c, "demo3d", zoom=0))
    n5 = ix.to_pylist()[4]
    assert (n5["feature_id"], n5["link"], n5["n_rows"], n5["n_vertices"], n5["n_bytes"]) == (5, "1005", 1, 0, 0)
    assert all(n5[k] is None for k in index.INDEX_COLUMNS[6:15])
    assert index.bounds_um(ix) == pytest.approx([1.0, 0, 0, 4.3, 0.3, 0.3])


def test_hits_report_index_and_a_published_index_wins(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=0)
    assert index.published_index(c, lv) is None
    built = index.get_index(c, lv)
    with cost.track() as hit:
        assert index.get_index(c, lv).equals(built)
    assert hit.as_dict(0.0)["sources"] == ["index"] and hit.as_dict(0.0)["bytes_fetched"] == 0
    published, fine = built.slice(0, 1), levels.open_level(c, "demo3d", zoom=1)
    monkeypatch.setattr(index, "published_index", lambda client, level: published)
    with cost.track() as pub:
        assert index.get_index(c, fine, build=False) is published
    assert pub.as_dict(0.0)["sources"] == ["index"]


def test_a_build_reports_its_geometry_as_remote(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    with cost.track() as first:
        index.get_index(c, lv)
    d = first.as_dict(0.0)
    geometry = sum(levels.geometry_bytes(c, lv).values())
    assert "remote" in d["sources"] and d["bytes_estimated"] is True and d["bytes_fetched"] > geometry


def test_a_downloaded_level_is_built_without_the_gate(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    tools.download(c, "demo3d", zoom=1)
    lv = levels.open_level(c, "demo3d", zoom=1)
    assert lv.local
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    monkeypatch.setattr(levels, "MAX_SCAN_FILES", 1)
    with cost.track() as t:
        ix = index.get_index(c, lv)
    # the leaves are local; resolving the link still reads the catalog's attribute-table footer
    assert ix.num_rows == 5 and "cache" in t.as_dict(0.0)["sources"]


def test_a_skeleton_refusal_is_passed_through(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = index.get_index(c, levels.open_level(c, "big3d", zoom=0))      # 12,000 parts, none exist
    assert r["status"] == "needs_confirmation" and "12,000 files" in r["hint"]


def test_the_gate_names_a_coarser_level(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    lv = levels.open_level(c, "demo3d", zoom=1)
    r = index.get_index(c, lv)
    footers = sum(levels.footer_table(c, lv)["footer_bytes"].to_pylist())   # the build re-reads every footer
    assert footers > 0 and r["est_bytes"] == sum(levels.geometry_bytes(c, lv).values()) + footers
    assert "feature index" in r["hint"] and "a coarser level (zoom 0)" in r["hint"]
    assert not index.index_path(c, levels.open_level(c, "demo3d", zoom=1)).exists()


def test_an_unreadable_part_fails_naming_it_and_caches_nothing(site, tmp_path):
    from mudm_mcp import skeleton
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    skeleton.load_skeleton(c, lv)                                     # cheap stage fine, then a leaf goes bad
    (site / "tiles" / "demo3d" / "features.parquet" / "zoom=1" / "part_001.mu.parquet").write_bytes(b"PAR1 junk")
    with pytest.raises(ValueError, match="zoom=1/part_001.mu.parquet"):
        index.get_index(c, lv)
    assert not index.index_path(c, lv).exists()


def test_a_cached_index_built_with_other_units_is_rebuilt(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=0)
    assert index.get_index(c, lv)["xmin_um"][0].as_py() == pytest.approx(1.0)
    lv.units = {**lv.units, "vertex_unit": "micrometre", "um_per_unit": 1.0}   # e.g. the descriptor now states it
    assert index.get_index(c, lv, build=False) is None
    assert index.get_index(c, lv)["xmin_um"][0].as_py() == pytest.approx(1000.0)


def test_camelcase_link_tags_fill_the_link_column(site, tmp_path):     # hemibrain tags bodyId, not body_id
    from conftest import write_3d_leaf
    leaves = site / "tiles" / "demo3d" / "features.parquet" / "zoom=0"
    rows = [(i, [1000 * i, 0, 0, 1000 * i + 300, 0, 0, 1000 * i, 300, 300], {"bodyId": str(1000 + i), "cellType": "x"})
            for i in (1, 2, 3)]
    write_3d_leaf(leaves / "part_000.mu.parquet", rows)
    c = CatalogClient(site, tmp_path / "cache")
    ix = index.get_index(c, levels.open_level(c, "demo3d", zoom=0))
    assert ix["link"].to_pylist() == ["1001", "1002", "1003", None, None]   # part_001 still tags body_id


def test_an_unreadable_attribute_table_fails_and_caches_nothing(site, tmp_path):
    (site / "tiles" / "demo3d" / "facets" / "properties.parquet").write_bytes(b"not parquet")
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=0)
    with pytest.raises(ValueError, match="demo3d: cannot read the attribute table"):
        index.get_index(c, lv)
    assert not index.index_path(c, lv).exists()


# ---- per-row statistics (Task 6 addendum A) -------------------------------------------------------------------------

def test_row_stats_are_per_stored_row_and_built_with_the_index(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    reads = []
    real = index._read_geometry
    monkeypatch.setattr(index, "_read_geometry", lambda con, level: reads.append(level.zoom) or real(con, level))
    rs = index.get_row_stats(c, lv)
    assert rs.column_names == index.ROW_COLUMNS and rs.num_rows == 6
    assert rs["n_vertices"].to_pylist() == [3, 3, 6, 6, 6, 6]
    assert rs["part"].to_pylist() == ["zoom=1/part_000.mu.parquet"] * 4 + ["zoom=1/part_001.mu.parquet"] * 2
    assert rs["ordinal"].to_pylist() == [0] * 6 and rs["feature_id"].to_pylist() == [1, 1, 2, 3, 4, 5]
    assert rs["tile_d"].to_pylist() == [0] * 6 and index.ROW_KEY == index.ROW_COLUMNS[:7]
    assert rs["tile_x"].to_pylist() == [0, 1, 0, 0, 0, 0] and rs["n_triangles"].to_pylist() == [1, 1, 2, 2, 2, 2]
    assert index.row_stats_path(c, lv).name == "rows_z1.parquet" and index.index_path(c, lv).is_file()
    with cost.track() as hit:
        assert index.get_index(c, lv).num_rows == 5 and index.get_row_stats(c, lv).equals(rs)
    assert reads == [1] and hit.as_dict(0.0)["sources"] == ["index"]        # one geometry read for both files


def test_row_stats_contract(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo2d", zoom=1)
    assert index.get_row_stats(c, lv, build=False) is None
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    assert index.get_row_stats(c, lv)["status"] == "needs_confirmation"
    assert not index.row_stats_path(c, lv).exists() and not index.index_path(c, lv).exists()
    rs = index.get_row_stats(c, lv, confirm_large=True)
    assert rs["tile_d"].null_count == 5 and rs["n_vertices"].to_pylist() == [4, 4, 4, 4, 4]
    index.index_path(c, lv).unlink()                                     # an index alone is rebuilt with its rows
    assert index.get_index(c, lv, build=False) is None and index.get_row_stats(c, lv).num_rows == 5
    lv.units = {**lv.units, "um_per_unit": 1.0}                         # stamped like the index
    assert index.get_row_stats(c, lv, build=False) is None


def test_row_stats_match_the_skeleton_on_the_row_key_not_on_order(site, tmp_path):
    import pyarrow.parquet as pq
    from mudm_mcp import skeleton
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    sk = skeleton.load_skeleton(c, lv)
    pq.write_table(sk.take(pa.array(range(sk.num_rows - 1, -1, -1))), skeleton.skeleton_path(c, lv))
    assert index.get_row_stats(c, lv).num_rows == 6                      # order alone does not matter
    index.row_stats_path(c, lv).unlink()
    index.index_path(c, lv).unlink()
    i = sk.schema.get_field_index("tile_x")
    moved = sk.set_column(i, "tile_x", pa.array([9] + sk["tile_x"].to_pylist()[1:], sk.schema.field(i).type))
    pq.write_table(moved, skeleton.skeleton_path(c, lv))
    with pytest.raises(ValueError, match="does not list the rows"):
        index.get_row_stats(c, lv)
    assert not index.row_stats_path(c, lv).exists() and index.index_path(c, lv).is_file()   # the index is kept

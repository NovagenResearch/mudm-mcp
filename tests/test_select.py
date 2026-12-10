"""Selection (by ids, by an attribute expression, by a region) and get_geometry: only the leaves that hold the
selected features are read."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from mudm_mcp import facets, levels, select, tools
from mudm_mcp.catalog_client import CatalogClient


def test_get_geometry_by_attribute_at_two_levels(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    coarse = select.get_geometry(c, "demo3d", where="fa.cell_type LIKE 'KC%'")
    fine = select.get_geometry(c, "demo3d", where="fa.cell_type LIKE 'KC%'", zoom="max")
    assert (coarse["zoom"], coarse["n_selected"], coarse["totals"]["n_vertices"]) == (0, 3, 9)
    assert (fine["zoom"], fine["n_selected"], fine["totals"]["n_vertices"]) == (1, 3, 18)
    f1 = next(f for f in fine["features"] if f["feature_id"] == 1)
    assert (f1["link"], f1["n_rows"]) == (1001, 2) and f1["bbox_um"][0] == pytest.approx(1.0)
    assert coarse["level"]["complete"] is True and coarse["n_distinct_links"] == 3


def test_get_geometry_fetches_only_needed_parts(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    seen = []
    real = levels.geometry_bytes
    monkeypatch.setattr(levels, "geometry_bytes", lambda cl, lv, parts=None: seen.append(parts) or real(cl, lv, parts))
    select.get_geometry(c, "demo3d", feature_ids=[5])
    assert seen[-1] == ["zoom=0/part_001.mu.parquet"]


def test_save_writes_a_loadable_training_file(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = select.get_geometry(c, "demo3d", where="fa.pre >= 30", zoom=1, save=True)
    t = pq.read_table(r["saved"]["path"])
    assert sorted(set(t["feature_id"].to_pylist())) == [3, 4, 5] and "cell_type" in t.column_names
    assert t.schema.metadata[b"mudm:um_per_unit"] == b"0.001" and t.schema.metadata[b"mudm:zoom"] == b"1"
    assert t.schema.metadata[b"mudm:revision"] == c.revision("demo3d").encode()
    assert "tags" in t.column_names
    xyz = np.frombuffer(t["positions"][0].as_py(), "<f4").reshape(-1, 3)
    assert xyz.shape[1] == 3


@pytest.mark.parametrize("where", ["1=1; DROP VIEW features", "SELECT 1", "fa.cell_type", ""])
def test_bad_where_is_rejected(site, tmp_path, where):                      # Review Focus 3
    c = CatalogClient(site, tmp_path / "cache")
    with pytest.raises(ValueError, match="where must be one boolean SQL expression"):
        select.get_geometry(c, "demo3d", where=where)


def test_region_modes_3d(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    box = [0.9, -1, -1, 1.05, 1, 1]            # touches neuron 1's box; its centroid (x = 1.1) is outside
    r = select.get_geometry(c, "demo3d", bbox_um=box)
    assert r["n_selected"] == 1                                                       # default: intersects
    assert r["region"] == {"bbox_um": box, "mode": "intersects", "zoom": 0}
    assert "tested against geometry at zoom 0" in r["note"]
    assert select.get_geometry(c, "demo3d", bbox_um=box, mode="centroid")["n_selected"] == 0
    fine = select.get_geometry(c, "demo3d", bbox_um=box, zoom="max")
    assert fine["n_selected"] == 1 and "tested against geometry" not in (fine["note"] or "")


def test_selection_needs_something_or_is_bounded(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = select.get_geometry(c, "demo3d")       # no selection: whole level, still bounded
    assert r["n_selected"] == 5 and r["n_returned"] <= 20 and len(json.dumps(r)) <= 20_000


def test_where_without_a_link(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = select.get_geometry(c, "anatomy3d", where="f.feature_id >= 0")
    assert r["n_selected"] == 2 and r["n_distinct_links"] is None
    with pytest.raises(ValueError, match="no attribute table linked to its features"):
        select.get_geometry(c, "anatomy3d", where="fa.organ = 'x'")


# ---- beyond the brief: boxes, the selection rules, gates, local copies, the sandbox and the saved file ----------

@pytest.mark.parametrize("box,dims,msg", [
    ([0, 0, 1, 1], 3, r"\[xmin, ymin, zmin, xmax, ymax, zmax\]"),
    ([0, 0, 0, 1, 1, 1], 2, r"\[xmin, ymin, xmax, ymax\]"),
    ([5, 5, 1, 1], 2, "xmin <= xmax"),
    ([0, 0, 2, 1, 1, 1], 3, "zmin <= zmax"),
    ([0, 0, float("nan"), 1], 2, "bbox_um must be"),
    ("0,0,1,1", 2, "bbox_um must be"),
])
def test_check_bbox_rejects_malformed_boxes(box, dims, msg):
    with pytest.raises(ValueError, match=msg):
        select.check_bbox(box, dims)


def test_check_bbox_returns_floats():
    assert select.check_bbox(None, 3) is None
    assert select.check_bbox([0, 1, 2, 3], 2) == [0.0, 1.0, 2.0, 3.0]
    assert select.check_bbox((0, 0, 0, 1, 1, 1), 3) == [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]


def test_selection_arguments_combine_with_and(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d")
    s = select.select_features(c, lv, feature_ids=[1, 3, 5, 99], where="fa.pre >= 30")   # 99 is not stored
    assert s["ids"].tolist() == [3, 5] and s["skeleton"]["feature_id"].to_pylist() == [3, 5]
    assert s["index"] is None and s["mode"] is None and s["level"]["complete"] is True
    assert select.select_features(c, lv)["ids"].tolist() == [1, 2, 3, 4, 5]             # nothing given: every feature
    assert select.select_features(c, lv, feature_ids=[])["ids"].tolist() == []          # an empty list selects none
    boxed = select.select_features(c, lv, where="f.feature_id > 1", bbox_um=[0, -1, -1, 3.5, 1, 1])
    assert boxed["ids"].tolist() == [2, 3] and boxed["mode"] == "intersects" and boxed["index"].num_rows == 5
    with pytest.raises(ValueError, match="mode must be"):
        select.select_features(c, lv, bbox_um=[0, -1, -1, 3.5, 1, 1], mode="inside")
    with pytest.raises(ValueError, match="feature_ids must be"):
        select.select_features(c, lv, feature_ids=["one"])


def test_2d_regions_use_centroids_and_a_split_cell_is_one_entry(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    # cell 3 at zoom 1: halves x 995..1000 and 1000..1005 px (0.2125 um/px); its centroid is 1000 px = 212.5 um
    r = select.get_geometry(c, "demo2d", zoom=1, bbox_um=[210, 210, 215, 215])
    assert (r["n_selected"], r["region"]["mode"], r["layer"]) == (1, "centroid", "cells")
    c3 = r["features"][0]
    assert (c3["feature_id"], c3["link"], c3["geom_type"], c3["n_rows"], c3["n_vertices"]) == (3, 3, 3, 2, 8)
    assert c3["bbox_um"] == pytest.approx([995 * 0.2125, 995 * 0.2125, 1005 * 0.2125, 1005 * 0.2125], abs=1e-3)
    assert c3["centroid_um"] == pytest.approx([212.5, 212.5]) and c3["tags"]["cell_type"] == "B"
    assert "tested against geometry" not in (r["note"] or "")                         # 2D: no level caveat


def test_the_feature_list_is_capped_and_totals_cover_the_selection(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = select.get_geometry(c, "demo3d", zoom=1, max_features=2)
    assert (r["n_selected"], r["n_returned"], r["truncated"]) == (5, 2, True)
    assert [f["feature_id"] for f in r["features"]] == [1, 2] and "first 2 of 5" in r["note"]
    assert r["totals"] == {"n_vertices": 30, "n_triangles": 10, "n_bytes": 96 + 4 * (72 + 24)}
    assert r["units"]["um_per_unit"] == 0.001 and r["n_distinct_links"] == 5


def test_many_features_with_long_tags_stay_within_budget(site, tmp_path):
    from conftest import _square, write_2d_leaf
    leaf = site / "tiles2d" / "demo2d" / "features.parquet" / "zoom=0" / "cells_part_000.mu.parquet"
    write_2d_leaf(leaf, [(0, 0, i, _square(10 + i, 10), 4, {"cell_type": "t" * 400, "cell_id": str(i)})
                         for i in range(1, 501)])
    c = CatalogClient(site, tmp_path / "cache")
    r = select.get_geometry(c, "demo2d", max_features=500, save=True)
    assert r["n_selected"] == 500 and 1 <= r["n_returned"] < 200 and r["truncated"]
    assert len(json.dumps(r)) <= 20_000


def test_an_empty_selection_fetches_nothing(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    monkeypatch.setattr(select, "_read_fragments", lambda *a: pytest.fail("nothing to fetch"))
    r = select.get_geometry(c, "demo3d", feature_ids=[99])
    assert (r["status"], r["n_selected"], r["n_returned"], r["features"]) == ("ok", 0, 0, [])
    assert r["totals"] == {"n_vertices": 0, "n_triangles": 0, "n_bytes": 0} and "No feature" in r["note"]


def test_gates_are_returned_not_raised(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    r = select.get_geometry(c, "big3d")                                      # 12,000 files: the skeleton gate
    assert r["status"] == "needs_confirmation" and "12,000 files" in r["hint"]
    facets.query_facets(c, "demo3d", "SELECT count(*) FROM facets")   # attribute reads are gated too: cache the typing first
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    r = select.get_geometry(c, "demo3d", zoom=1, bbox_um=[0, -1, -1, 9, 1, 1])      # the index gate
    assert r["status"] == "needs_confirmation" and "feature index" in r["hint"]
    r = select.get_geometry(c, "demo3d", zoom=1, where="f.feature_id >= 3")               # the geometry gate
    assert r["status"] == "needs_confirmation" and (r["n_selected"], r["zoom"]) == (3, 1)
    assert "3 selected features" in r["hint"] and "a coarser level (zoom 0)" in r["hint"]
    assert "smaller selection" in r["hint"] and r["level"]["complete"] is True
    ok = select.get_geometry(c, "demo3d", zoom=1, where="f.feature_id >= 3", confirm_large=True)
    assert ok["status"] == "ok" and ok["totals"]["n_vertices"] == 18


def test_a_downloaded_level_is_read_locally(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    tools.download(c, "demo3d", zoom=1)
    for leaf in (site / "tiles" / "demo3d" / "features.parquet" / "zoom=1").glob("*.parquet"):
        leaf.unlink()                                                        # the catalog's copies are gone
    r = select.get_geometry(c, "demo3d", zoom=1, feature_ids=[1])
    assert r["totals"]["n_vertices"] == 6 and r["features"][0]["n_rows"] == 2


def test_where_runs_in_the_sandbox(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    with pytest.raises(Exception, match="(?i)permission|disabled"):
        select.get_geometry(c, "demo3d", where="f.feature_id IN (SELECT 1 FROM read_csv('/etc/hosts'))")
    with pytest.raises(ValueError, match="aggregates"):
        select.get_geometry(c, "demo3d", where="count(*) > 1")
    with pytest.raises(ValueError, match="where must be one boolean SQL expression"):
        select.get_geometry(c, "demo3d", where="true) UNION SELECT true --")
    r = select.get_geometry(c, "demo3d", where="f.feature_id IN (SELECT 2 FROM facets) -- trailing comment")
    assert r["n_selected"] == 1


def test_saved_rows_are_fragments_with_typed_links_and_attributes(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = select.get_geometry(c, "demo3d", zoom=1, feature_ids=[1, 5], save=True)
    t = pq.read_table(r["saved"]["path"])
    assert t["feature_id"].to_pylist() == [1, 1, 5] and t["link"].to_pylist() == [1001, 1001, 1005]
    assert t["tile_x"].to_pylist() == [0, 1, 0] and t["pre"].to_pylist() == [10, 10, 50]
    assert t["post"].to_pylist() == [1, 1, None]                             # "n/a" is null in the typed view
    assert t.schema.metadata[b"mudm:dims"] == b"3" and b"mudm:layer" not in t.schema.metadata
    assert t.column_names[:9] == ["feature_id", "link", "tile_x", "tile_y", "tile_d", "geom_type", "tags",
                                  "positions", "indices"]
    assert t["tags"].to_pylist()[0] == [("body_id", "1001")]                 # the stored map, unchanged


def test_saved_tags_keep_labels_without_a_link(site, tmp_path):              # pre-review ruling 2
    c = CatalogClient(site, tmp_path / "cache")
    t = pq.read_table(select.get_geometry(c, "anatomy3d", save=True)["saved"]["path"])
    assert "tags" in t.column_names and "organ" in dict(t["tags"][0].as_py())


def test_the_geometry_gate_counts_the_footers_of_the_parts_it_reads(site, tmp_path, monkeypatch):   # ruling 1
    from mudm_mcp import skeleton
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    skeleton.load_skeleton(c, lv)                                            # caches the footer table
    part = "zoom=1/part_001.mu.parquet"                                      # holds neuron 5
    geometry = levels.geometry_bytes(c, lv, [part])[part]
    footer = next(r["footer_bytes"] for r in levels.footer_table(c, lv).to_pylist() if r["part"] == part)
    assert footer > 0
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", geometry)                # geometry alone would pass
    r = select.get_geometry(c, "demo3d", zoom=1, feature_ids=[5])
    assert r["status"] == "needs_confirmation" and r["est_bytes"] == geometry + footer
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", geometry + footer)
    assert select.get_geometry(c, "demo3d", zoom=1, feature_ids=[5])["status"] == "ok"


def test_save_2d_keeps_rings_and_layer_and_skips_a_long_table(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = select.get_geometry(c, "demo2d", zoom=1, feature_ids=[3], save=True)
    t = pq.read_table(r["saved"]["path"])
    assert t.num_rows == 2 and t["link"].to_pylist() == [3, 3] and t["ring_lengths"].to_pylist() == [[4], [4]]
    assert "gene" not in t.column_names                                      # a long attribute table is not joined
    assert t.schema.metadata[b"mudm:layer"] == b"cells" and t.schema.metadata[b"mudm:dims"] == b"2"
    assert r["saved"]["n_rows"] == 2 and r["saved"]["columns"] == t.column_names
    path = Path(r["saved"]["path"])
    assert path.parent == levels.dataset_cache_dir(c, "demo2d") / "exports" and path.name.startswith("1_")
    assert "pq.read_table" in r["saved"]["read_with"] and len(r["saved"]["read_with"].splitlines()) == 2
    assert select.get_geometry(c, "demo2d", zoom=1, feature_ids=[3], save=True)["saved"]["path"] == str(path)
    assert select.get_geometry(c, "demo2d", zoom=1, feature_ids=[3, 4], save=True)["saved"]["path"] != str(path)


# ---- fix round 1 ------------------------------------------------------------------------------------------------

def test_geometry_is_reduced_batch_by_batch_and_never_combined(site, tmp_path, monkeypatch):          # G1
    import pyarrow as pa
    from mudm_mcp import index
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    frags = select._read_fragments(lv, list(lv.parts), np.arange(1, 6, dtype=np.int64), True)
    assert frags.schema.field("positions").type == pa.large_binary()        # 64-bit offsets: no 2 GiB limit
    one = pa.table({n: (col.cast(pa.binary()) if col.type == pa.large_binary() else col).combine_chunks()
                    for n, col in zip(frags.column_names, frags.columns)})   # one chunk, 32-bit offsets
    many = pa.Table.from_batches(frags.to_batches(max_chunksize=2))         # several chunks, large_binary
    assert one["positions"].num_chunks == 1 and many["positions"].num_chunks == 3
    seen, written = [], []
    real_stats, real_write = index.row_stats, levels.write_atomic
    monkeypatch.setattr(index, "row_stats", lambda p, i, d: seen.append(len(p)) or real_stats(p, i, d))
    monkeypatch.setattr(levels, "write_atomic", lambda t, path: written.append(t) or real_write(t, path))
    results = []
    for table in (one, many):
        seen.clear()
        monkeypatch.setattr(select, "_read_fragments", lambda *a, table=table: table)
        r = select.get_geometry(c, "demo3d", zoom=1, save=True)
        results.append({k: r[k] for k in ("features", "totals")})
    assert results[0] == results[1] and results[0]["totals"]["n_vertices"] == 30
    assert seen == [2, 2, 2]                                                 # one call per record batch
    assert [written[-1][k].num_chunks for k in ("positions", "indices")] == [3, 3]   # saved as read


def test_where_joins_the_attribute_table_only_when_it_uses_fa(site, tmp_path):                        # G2
    import duckdb
    from mudm_mcp import cost
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d")
    # an attribute-table read is the one remote read of unknown size here (catalog JSON has a known size)
    with cost.track() as spent:
        assert select.select_features(c, lv, where="fa.pre >= 30")["ids"].tolist() == [3, 4, 5]
    assert spent.as_dict(0)["bytes_fetched"] is None
    (site / "tiles" / "demo3d" / "facets" / "properties.parquet").write_bytes(b"not a parquet file")
    with cost.track() as spent:                                              # the table's typing is cached
        assert select.select_features(c, lv, where="f.feature_id > 1")["ids"].tolist() == [2, 3, 4, 5]
    assert spent.as_dict(0)["bytes_fetched"] is not None
    for where in ("fa.pre >= 30", "FA.pre >= 30"):                           # fa is used: the table is read
        with pytest.raises(duckdb.Error):
            select.select_features(c, lv, where=where)


def test_a_saved_wide_table_with_long_names_keeps_the_response_within_budget(site, tmp_path, monkeypatch):   # G3
    import pyarrow as pa
    from conftest import write_3d_leaf
    n = 400
    write_3d_leaf(site / "tiles" / "demo3d" / "features.parquet" / "zoom=0" / "part_000.mu.parquet",
                  [(i, [1000 * i, 0, 0, 1000 * i + 300, 0, 0, 1000 * i, 300, 300],
                    {"body_id": str(1000 + i), "note": "t" * 400}) for i in range(1, n + 1)])
    names = [f"{k:02d}_" + "m" * 197 for k in range(60)]                     # 60 columns, 200-character names
    pq.write_table(pa.table({"body_id": pa.array([1000 + i for i in range(1, n + 1)], pa.int64()),
                             **{name: [float(k)] * n for k, name in enumerate(names)}}),
                   site / "tiles" / "demo3d" / "facets" / "properties.parquet")
    c = CatalogClient(site, tmp_path / "cache")
    r = select.get_geometry(c, "demo3d", max_features=200, save=True)
    assert r["n_selected"] == n and r["truncated"] and r["n_returned"] >= 1
    assert r["saved"]["n_columns"] == 70 and len(r["saved"]["columns"]) < 70          # 9 fragment + 61 attribute
    assert max(map(len, r["saved"]["columns"])) < 200 and "saved.columns lists" in r["note"]
    assert pq.read_table(r["saved"]["path"]).column_names[-1] == names[-1]     # the file keeps the full names
    assert len(json.dumps(r, separators=(",", ":"))) <= 20_000
    monkeypatch.setattr(select, "RESPONSE_BUDGET_CHARS", 10_000)             # less than the rest plus 14,000:
    small = select.get_geometry(c, "demo3d", max_features=200, save=True)   # the list gets what the rest leaves
    assert 1 <= small["n_returned"] < r["n_returned"] and len(json.dumps(small, separators=(",", ":"))) <= 10_000


def test_a_downloaded_level_skips_the_byte_gate(site, tmp_path, monkeypatch):                         # G4
    from mudm_mcp import skeleton
    local, remote = CatalogClient(site, tmp_path / "cache"), CatalogClient(site, tmp_path / "other")
    tools.download(local, "demo3d", zoom=1)
    for c in (local, remote):                                                # skeletons cached before the limit drops
        skeleton.load_skeleton(c, levels.open_level(c, "demo3d", zoom=1))
        select.get_geometry(c, "demo3d", zoom=1, feature_ids=[1], confirm_large=True)   # typing the remote attribute table is gated too
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)                      # below the geometry of neuron 1
    ok = select.get_geometry(local, "demo3d", zoom=1, feature_ids=[1])
    assert ok["status"] == "ok" and ok["totals"]["n_vertices"] == 6
    r = select.get_geometry(remote, "demo3d", zoom=1, feature_ids=[1])      # the same level, read in place
    assert r["status"] == "needs_confirmation" and "1 selected feature" in r["hint"]


def test_a_repeated_link_key_takes_the_first_row_in_a_fixed_order(site, tmp_path):                  # G5
    import pyarrow as pa
    pq.write_table(pa.table({"id": ["Z (1003)", "B (1001)", "A (1003)"],
                             "body_id": pa.array([1003, 1001, 1003], pa.int64()),
                             "cell_type": ["late", "KCg-m", "early"], "pre": ["35", "10", "30"],
                             "post": ["9", "1", "3"]}), site / "tiles" / "demo3d" / "facets" / "properties.parquet")
    c = CatalogClient(site, tmp_path / "cache")
    values = []
    for _ in range(2):
        r = select.get_geometry(c, "demo3d", feature_ids=[1, 3], save=True)
        values.append(pq.read_table(r["saved"]["path"]).select(["id", "cell_type", "pre", "post"]).to_pylist())
        assert "1 selected feature had more than one attribute row" in r["note"]
    assert values[0] == values[1]
    assert [v["id"] for v in values[0]] == ["B (1001)", "A (1003)"]          # by body_id, then id: A before Z

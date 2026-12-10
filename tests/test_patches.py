"""get_lod + sample_patches over a synthetic parquet with real (decodable) geometry."""
import struct

import pyarrow as pa
import pyarrow.parquet as pq

import pytest

from mudm_mcp import tools
from mudm_mcp.catalog_client import CatalogClient


def _write(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    poly = struct.pack("<6f", 0, 0, 10, 0, 5, 10)  # 3-vertex polygon ring
    point = struct.pack("<2f", 3, 4)               # 1 vertex
    t = pa.table({
        "tile_x": pa.array([0, 0], pa.uint16()),
        "tile_y": pa.array([0, 0], pa.uint16()),
        "feature_id": pa.array([1, 2], pa.uint32()),
        "geom_type": pa.array([3, 1], pa.uint8()),
        "positions": pa.array([poly, point], pa.large_binary()),
        "indices": pa.array([b"", b""], pa.large_binary()),
        "ring_lengths": pa.array([[3], []], pa.list_(pa.uint32())),
        "tags": pa.array([[("layer_type", "cells")], [("layer_type", "transcripts")]],
                         pa.map_(pa.string(), pa.string())),
        "zoom": pa.array([9, 9], pa.int32()),
    })
    pq.write_table(t, path)


def test_get_lod_summary(tmp_path):
    c = CatalogClient(tmp_path / "site", cache_dir=tmp_path / "cache")
    _write(c.cache_dir / "demo" / "features" / "zoom=9" / "part.mu.parquet")
    r = tools.get_lod(c, "demo", zoom="max")
    assert r["zoom"] == 9 and r["features"] == 2 and r["tiles"] == 1 and r["unique_features"] == 2
    assert r["geom_types"] == {1: 1, 3: 1}


def test_sample_patches_decodes_geometry(tmp_path):
    c = CatalogClient(tmp_path / "site", cache_dir=tmp_path / "cache")   # no catalog: offline directory use
    _write(c.cache_dir / "demo" / "features" / "zoom=9" / "part.mu.parquet")
    r = tools.sample_patches(c, "demo", zoom="max", dims=2, include_coords=True)
    assert r["n_patches"] == 1 and r["units"]["basis"].startswith("unknown") and r["coords_unit"] == "micrometre"
    p = r["patches"][0]
    assert p["tile_x"] == 0 and p["tile_y"] == 0 and p["n_features"] == 2 and len(p["features"]) == 2
    by_id = {f["feature_id"]: f for f in p["features"]}
    assert by_id[1]["geom_type"] == 3 and by_id[1]["n_rings"] == 1 and len(by_id[1]["coords"]) == 3
    assert by_id[1]["coords"][1] == [10.0, 0.0]
    assert by_id[1]["tags"]["layer_type"] == "cells"
    assert by_id[2]["geom_type"] == 1 and by_id[2]["coords"] == [[3.0, 4.0]]


def _downloaded(site, tmp_path, dataset, **kw):
    c = CatalogClient(site, cache_dir=tmp_path / "cache")
    tools.download(c, dataset, **kw)
    return c


def test_sample_patches_summarises_in_micrometres_by_default(site, tmp_path):
    c = _downloaded(site, tmp_path, "demo2d", zoom=0)
    r = tools.sample_patches(c, "demo2d")
    assert r["units"]["um_per_unit"] == 0.2125 and "coords_unit" not in r
    by_id = {f["feature_id"]: f for f in r["patches"][0]["features"]}
    f1 = by_id[1]                                   # square centred at pixel (100, 100), half-side 5 px
    assert "coords" not in f1 and f1["n_vertices"] == 4 and f1["tags"] == {"cell_type": "A", "cell_id": "1", "layer_type": "cells"}
    assert f1["centroid_um"] == [21.25, 21.25]
    assert f1["bbox_um"] == [20.188, 20.188, 22.312, 22.312]


def test_sample_patches_include_coords_are_stored_units(site, tmp_path):
    c = _downloaded(site, tmp_path, "demo2d", zoom=0)
    r = tools.sample_patches(c, "demo2d", include_coords=True)
    f1 = {f["feature_id"]: f for f in r["patches"][0]["features"]}[1]
    assert r["coords_unit"] == "pixel" and f1["coords"][0] == [95.0, 95.0]


def test_sample_patches_3d_nanometres(site, tmp_path):
    c = _downloaded(site, tmp_path, "demo3d")
    f = {x["feature_id"]: x for x in tools.sample_patches(c, "demo3d")["patches"][0]["features"]}[1]
    assert f["n_triangles"] == 1 and f["tags"] == {"body_id": "1001"}
    assert f["bbox_um"] == [1.0, 0.0, 0.0, 1.3, 0.3, 0.3]            # 1000..1300 nm -> 1.0..1.3 um


def test_sample_patches_clamps_and_stays_small(site, tmp_path):
    import json
    c = _downloaded(site, tmp_path, "demo2d", layers=["cells", "nuclei"])
    r = tools.sample_patches(c, "demo2d", n=10**6, max_features=10**6, include_coords=True)
    assert r["n_patches"] <= 16 and len(json.dumps(r)) < 20_000
    assert tools.sample_patches(c, "demo2d", n=0, max_features=0)["patches"][0]["features"].__len__() == 1


def test_sample_patches_3d_schema_no_ring_lengths(tmp_path, monkeypatch):
    import numpy as np, pyarrow as pa, pyarrow.parquet as pq
    from mudm_mcp import tools
    # one mesh feature: 3 verts (x,y,z) + 1 triangle. NO ring_lengths AND NO in-file `zoom` column —
    # zoom lives only in the zoom=4/ path, so _open_features picks hive=true and _resolve_zoom must
    # CAST (the DuckDB-1.5.4 fix); an in-file `zoom` column would mask that regression.
    verts = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0], dtype="<f4").tobytes()
    tris = np.array([0, 1, 2], dtype="<u4").tobytes()
    t = pa.table({"tile_x": pa.array([0], pa.uint16()),
                  "tile_y": pa.array([0], pa.uint16()), "tile_d": pa.array([0], pa.uint16()),
                  "feature_id": pa.array([1], pa.uint32()), "geom_type": pa.array([7], pa.uint8()),
                  "positions": pa.array([verts], pa.large_binary()), "indices": pa.array([tris], pa.large_binary()),
                  "tags": pa.array([[("cell_type", "MN")]], pa.map_(pa.utf8(), pa.utf8()))})
    root = tmp_path / "demo" / "features" / "zoom=4"; root.mkdir(parents=True)
    pq.write_table(t, root / "default_part_000.mu.parquet")
    class _C:  # minimal client: descriptor says 3d, features root = tmp
        def descriptor(self, _id): return {"mudm:kind": "3d"}
    r = tools.sample_patches(_C(), "demo", zoom="max", dims=None, downloaded_dir=str(tmp_path / "demo"))
    feat = r["patches"][0]["features"][0]
    assert len(feat["centroid_um"]) == 3         # 3D geometry summary
    assert feat.get("n_triangles") == 1          # mesh decoded


# --- get_lod and sample_patches in place (nothing downloaded) -----------------------------------------
def test_get_lod_whole_dataset_in_place(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.get_lod(c, "demo3d")
    assert [(l["zoom"], l["n_files"], l["rows"]) for l in r["levels"]] == [(0, 2, 5), (1, 2, 6)]
    est = [l["est_vertices"] for l in r["levels"]]
    assert all(e >= v for e, v in zip(est, (15, 30))) and est[1] > est[0]   # an upper estimate
    assert r["levels"][1]["geometry_bytes"] > r["levels"][0]["geometry_bytes"]
    assert not any(l["estimated"] for l in r["levels"])
    assert r["full_res_zoom"] == 1 and r["note"]


def test_get_lod_for_a_selection(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.get_lod(c, "demo3d", where="fa.cell_type LIKE 'KC%'")
    assert [(l["zoom"], l["n_features"], l["n_vertices"], l["ratio_to_finest"]) for l in r["levels"]] == [
        (0, 3, 9, 0.5), (1, 3, 18, 1.0)]
    assert [(l["n_rows"], l["n_triangles"]) for l in r["levels"]] == [(3, 3), (4, 6)]
    assert r["levels"][0]["rows"] == 5          # the footer numbers stay


def test_get_lod_single_level_keeps_old_keys(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.get_lod(c, "demo3d", zoom="max")
    assert (r["zoom"], r["features"], r["unique_features"]) == (1, 6, 5)
    assert r["level"]["complete"] is True
    assert r["tiles"] == 2 and r["geom_types"] == {7: 6}
    assert [l["zoom"] for l in r["levels"]] == [1]


def test_get_lod_coarsest_names_one_level(site, tmp_path):
    r = tools.get_lod(CatalogClient(site, tmp_path / "cache"), "demo3d", zoom="coarsest")
    assert r["zoom"] == 0 and r["features"] == 5


def test_get_lod_lists_the_layers_levels(site, tmp_path):
    r = tools.get_lod(CatalogClient(site, tmp_path / "cache"), "demo2d", layer="nuclei")
    assert [l["zoom"] for l in r["levels"]] == [1]
    assert r["layer"] == "nuclei"


def test_get_lod_selection_says_where_it_was_resolved(site, tmp_path):
    r = tools.get_lod(CatalogClient(site, tmp_path / "cache"), "sparse3d", feature_ids=[1, 2, 3])
    assert r["selection_level"] == {"zoom": 0, "layer": None, "complete": False, "n_features": 2,
                                    "n_features_total": 3}
    assert "Zoom 0 holds 2 of 3 features" in r["note"]
    assert [(l["zoom"], l["n_features"]) for l in r["levels"]] == [(0, 2), (1, 2)]


def test_get_lod_samples_footers_and_marks_estimates(site, tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "LOD_SAMPLE_FILES", 1)
    r = tools.get_lod(CatalogClient(site, tmp_path / "cache"), "demo3d")
    assert all(l["estimated"] for l in r["levels"]) and all(l["n_files"] == 2 for l in r["levels"])


def test_get_lod_reads_the_cached_footers_after_a_selection(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    tools.get_lod(c, "demo3d", feature_ids=[1])                 # builds both skeletons and their footers
    monkeypatch.setattr(tools, "LOD_SAMPLE_FILES", 1)
    r = tools.get_lod(c, "demo3d")
    assert not any(l["estimated"] for l in r["levels"])         # the cached table covers every leaf


def test_get_lod_gates_each_level_separately(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 1)
    r = tools.get_lod(c, "demo3d", feature_ids=[1, 2, 3])
    assert [(l["zoom"], l["status"]) for l in r["levels"]] == [(0, "needs_confirmation"), (1, "needs_confirmation")]
    assert all(l["est_bytes"] > 1 and l["ratio_to_finest"] is None for l in r["levels"])
    assert ("Zooms 0, 1 were not read because of their size (see est_bytes); pass zoom=<that zoom> to read one "
            "level alone, or confirm_large=true.") in r["note"]
    assert r["note"].endswith("page headers and statistics.")    # a selection was given: no advice to select
    ok = tools.get_lod(c, "demo3d", feature_ids=[1, 2, 3], confirm_large=True)
    assert [l["n_vertices"] for l in ok["levels"]] == [9, 18]


def test_get_lod_returns_a_gated_skeleton(site, tmp_path, monkeypatch):
    from mudm_mcp import levels
    monkeypatch.setattr(levels, "MAX_SCAN_FILES", 1)
    r = tools.get_lod(CatalogClient(site, tmp_path / "cache"), "demo3d", zoom="max")
    assert r["status"] == "needs_confirmation"


def test_get_lod_uses_a_downloaded_directory_and_ignores_a_stale_one(site, tmp_path):
    from mudm_mcp import levels
    c = CatalogClient(site, tmp_path / "cache")
    tools.download(c, "demo3d", zoom=1, dest=str(tmp_path / "mine"))
    lv = levels.open_level(c, "demo3d", 1)
    assert tools._lod_level(c, "demo3d", 1, None, str(tmp_path / "mine")).local is True
    levels.write_stamp(tmp_path / "mine", 1, "other-revision", "demo3d")
    assert tools._lod_level(c, "demo3d", 1, None, str(tmp_path / "mine")).local is False
    assert lv.local is False
    assert tools.get_lod(c, "demo3d", zoom=1, downloaded_dir=str(tmp_path / "mine"))["features"] == 6


def test_sample_patches_in_place(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.sample_patches(c, "demo2d", n=1)
    assert r["zoom"] == 0 and len(r["patches"]) == 1 and r["patches"][0]["features"][0]["bbox_um"]
    assert r["level"]["zoom"] == 0 and r["layer"] == "cells"


def test_sample_patches_picks_the_densest_tiles_and_fetches_only_their_rows(site, tmp_path, monkeypatch):
    from mudm_mcp import select
    c = CatalogClient(site, tmp_path / "cache")
    seen = []
    real = select._read_fragments
    monkeypatch.setattr(select, "_read_fragments", lambda level, parts, ids, tags=False: (
        seen.append(sorted(ids.tolist())), real(level, parts, ids, tags))[1])
    r = tools.sample_patches(c, "demo2d", n=2, zoom="max", max_features=1)
    assert [(p["tile_x"], p["tile_y"], p["n_features"]) for p in r["patches"]] == [(0, 0, 3), (1, 0, 1)]
    assert seen == [[1, 3]]                                # one chosen row per patch, nothing else is fetched


def test_sample_patches_is_gated_like_get_geometry(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 1)
    r = tools.sample_patches(c, "demo3d", n=1)
    assert r["status"] == "needs_confirmation" and r["est_bytes"] > 1
    assert tools.sample_patches(c, "demo3d", n=1, confirm_large=True)["patches"]


def test_sample_patches_of_a_split_feature_reads_the_fragment_of_its_tile(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.sample_patches(c, "demo2d", zoom="max", n=4)
    by_tile = {(p["tile_x"], p["tile_y"]): {f["feature_id"]: f for f in p["features"]} for p in r["patches"]}
    assert by_tile[(0, 0)][3]["bbox_um"][2] == pytest.approx(1000 * 0.2125)
    assert by_tile[(1, 0)][3]["bbox_um"][0] == pytest.approx(1000 * 0.2125)


def test_get_lod_note_says_what_est_vertices_is(site, tmp_path):
    r = tools.get_lod(CatalogClient(site, tmp_path / "cache"), "demo3d")
    assert r["note"] == (
        "geometry_bytes are the compressed bytes of positions and indices. est_vertices is the uncompressed size "
        "of positions divided by 4 x dimensions: an upper estimate, because that size includes Parquet page "
        "headers and statistics. Pass feature_ids or where for exact counts.")


def test_est_vertices_is_close_on_realistic_leaves(site, tmp_path):
    import random
    from conftest import write_3d_leaf
    rnd = random.Random(1)
    rows = [(i, [rnd.uniform(0, 1e5) for _ in range(3 * 4000)], {"body_id": str(i)}, (0, 0, 0),
             [0, 1, 2]) for i in (1, 2, 3)]
    write_3d_leaf(site / "tiles" / "sparse3d" / "features.parquet" / "zoom=1" / "part_000.mu.parquet", rows)
    r = tools.get_lod(CatalogClient(site, tmp_path / "cache"), "sparse3d")
    true = 3 * 4000
    est = r["levels"][1]["est_vertices"]
    assert est >= true and est == pytest.approx(true, rel=0.02)


def test_3d_patches_are_tiles_of_the_3d_grid(site, tmp_path):
    from conftest import write_3d_leaf
    tri = [0, 0, 0, 300, 0, 0, 0, 300, 300]
    write_3d_leaf(site / "tiles" / "sparse3d" / "features.parquet" / "zoom=0" / "part_000.mu.parquet",
                  [(1, tri, {"body_id": "1"}, (0, 0, 0)), (2, tri, {"body_id": "2"}, (0, 0, 1))])
    r = tools.sample_patches(CatalogClient(site, tmp_path / "cache"), "sparse3d", n=4)
    assert [(p["tile_x"], p["tile_y"], p["tile_d"], p["n_features"], [f["feature_id"] for f in p["features"]])
            for p in r["patches"]] == [(0, 0, 0, 1, [1]), (0, 0, 1, 1, [2])]
    flat = tools.sample_patches(CatalogClient(site, tmp_path / "cache"), "demo2d")
    assert "tile_d" not in flat["patches"][0]


# --- fix round 1 ------------------------------------------------------------------------------------------
def test_get_lod_selection_at_a_named_level(site, tmp_path):
    r = tools.get_lod(CatalogClient(site, tmp_path / "cache"), "sparse3d", feature_ids=[1, 2, 3], zoom=1)
    assert r["selection_level"] == {"zoom": 1, "layer": None, "complete": True, "n_features": 3,
                                    "n_features_total": 3}
    assert [(l["zoom"], l["n_features"]) for l in r["levels"]] == [(1, 3)]
    assert "holds" not in r["note"]


def test_get_lod_note_does_not_repeat_the_completeness_sentence(site, tmp_path):
    r = tools.get_lod(CatalogClient(site, tmp_path / "cache"), "sparse3d", zoom=0, feature_ids=[1, 2, 3])
    assert r["note"].count("Zoom 0 holds 2 of 3 features") == 1
    assert r["selection_level"]["zoom"] == 0


def test_get_lod_note_drops_the_selection_advice_when_a_selection_was_given(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    assert tools.get_lod(c, "demo3d")["note"].endswith("Pass feature_ids or where for exact counts.")
    for kw in ({"feature_ids": [1]}, {"where": "f.feature_id = 1"}):
        note = tools.get_lod(c, "demo3d", **kw)["note"]
        assert "exact counts" not in note and note.endswith("page headers and statistics.")
        assert note.startswith("geometry_bytes are the compressed bytes")


def test_get_lod_keeps_the_footers_it_reads(site, tmp_path, monkeypatch):
    from mudm_mcp import levels
    c = CatalogClient(site, tmp_path / "cache")
    first = tools.get_lod(c, "demo3d")
    monkeypatch.setattr(levels, "read_footers", lambda *a, **k: pytest.fail("footers were read again"))
    assert tools.get_lod(c, "demo3d")["levels"] == first["levels"]
    assert levels.footer_table(c, levels.open_level(c, "demo3d", 1)) is not None


def test_get_lod_keeps_a_sample_apart_from_the_footer_table(site, tmp_path, monkeypatch):
    from mudm_mcp import levels
    c = CatalogClient(site, tmp_path / "cache")
    monkeypatch.setattr(tools, "LOD_SAMPLE_FILES", 1)
    first = tools.get_lod(c, "demo3d")
    monkeypatch.setattr(levels, "read_footers", lambda *a, **k: pytest.fail("footers were read again"))
    second = tools.get_lod(c, "demo3d")
    assert second["levels"] == first["levels"] and all(l["estimated"] for l in second["levels"])
    assert all(levels.footer_table(c, levels.open_level(c, "demo3d", z)) is None for z in (0, 1))


def test_sample_patches_tiles_are_not_packed_into_16_bits(site, tmp_path):
    import struct
    import pyarrow as pa
    import pyarrow.parquet as pq
    sq = struct.pack("<8f", 0, 0, 1, 0, 1, 1, 0, 1)
    rows = [(0, 70_000, 1), (1, 4_464, 2)]            # (0, 70000) and (1, 4464) share one 16-bit packed key
    path = site / "tiles2d" / "demo2d" / "features.parquet" / "zoom=0" / "cells_part_000.mu.parquet"
    pq.write_table(pa.table({
        "tile_x": pa.array([r[0] for r in rows], pa.uint32()), "tile_y": pa.array([r[1] for r in rows], pa.uint32()),
        "feature_id": pa.array([r[2] for r in rows], pa.uint32()), "geom_type": pa.array([3, 3], pa.uint8()),
        "positions": pa.array([sq, sq], pa.large_binary()), "indices": pa.array([b"", b""], pa.large_binary()),
        "ring_lengths": pa.array([[4], [4]], pa.list_(pa.uint32())),
        "tags": pa.array([[], []], pa.map_(pa.string(), pa.string()))}), path)
    r = tools.sample_patches(CatalogClient(site, tmp_path / "cache"), "demo2d", n=4)
    assert [(p["tile_x"], p["tile_y"], [f["feature_id"] for f in p["features"]]) for p in r["patches"]] == [
        (0, 70_000, [1]), (1, 4_464, [2])]

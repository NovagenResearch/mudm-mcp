"""search_datasets / describe_dataset / get_access over the local `site` fixture (no network)."""
import json

from mudm_mcp import tools
from mudm_mcp.catalog_client import CatalogClient


# --- search_datasets -------------------------------------------------------------------------------
def test_search_without_arguments_lists_everything_featured_first(site):
    r = tools.search_datasets(CatalogClient(site))
    assert r["count"] == 5 and r["returned"] == 5 and r["offset"] == 0
    assert [d["id"] for d in r["datasets"]] == ["demo2d", "anatomy3d", "big3d", "demo3d", "sparse3d"]
    assert set(r["datasets"][0]) == {"id", "label", "kind", "organism", "technique", "tissue", "feature_count"}


def test_search_tokens_are_anded_case_insensitive(site):
    c = CatalogClient(site)
    assert [d["id"] for d in tools.search_datasets(c, q="MOUSE brain")["datasets"]] == ["demo2d"]
    assert tools.search_datasets(c, q="mouse kidney")["count"] == 0


def test_search_matches_common_organism_names(site):
    c = CatalogClient(site)          # the catalog says "Mus musculus" / "Drosophila melanogaster"
    assert tools.search_datasets(c, q="fly connectome")["count"] == 3
    assert tools.search_datasets(c, q="human")["count"] == 0


def test_search_filters_are_case_insensitive_substrings(site):
    c = CatalogClient(site)
    assert tools.search_datasets(c, technique="xenium")["count"] == 1
    assert tools.search_datasets(c, modality="3d")["count"] == 4
    assert tools.search_datasets(c, organism="drosophila", tissue="cns")["count"] == 3
    assert tools.search_datasets(c, q="demo fly", modality="3D")["datasets"][0]["id"] == "demo3d"


def test_search_limit_caps_pages_and_says_so(site):
    c = CatalogClient(site)
    r = tools.search_datasets(c, limit=1)
    assert r["count"] == 5 and r["returned"] == 1 and "4 more match" in r["note"] and "offset=1" in r["note"]
    page2 = tools.search_datasets(c, limit=1, offset=1)
    assert [d["id"] for d in page2["datasets"]] == ["anatomy3d"] and page2["offset"] == 1
    assert tools.search_datasets(c, limit=1, offset=4).get("note") is None
    assert tools.search_datasets(c, offset=99)["returned"] == 0
    assert tools.search_datasets(c, limit=10**6)["returned"] == 5          # clamped, not an error


def test_search_organism_filter_accepts_common_names(site):
    c = CatalogClient(site)          # catalog stores "Mus musculus" / "Drosophila melanogaster"
    assert tools.search_datasets(c, organism="mouse")["count"] == 1
    assert tools.search_datasets(c, organism="Mus")["count"] == 1
    assert tools.search_datasets(c, organism="fly", q="connectome")["count"] == 3
    assert tools.search_datasets(c, organism="human")["count"] == 0


def test_search_overview_and_empty_result_help(site):
    c = CatalogClient(site)
    r = tools.search_datasets(c)
    assert r["overview"]["modality"] == {"3d": 4, "2d": 1}
    assert r["overview"]["technique"] == {"EM connectomics": 3, "3D reference anatomy": 1, "Xenium": 1}
    assert r["overview"]["organism"] == {"Drosophila melanogaster": 3, "Mus musculus": 1, "unspecified": 1}
    empty = tools.search_datasets(c, q="zebrafish retina")
    assert empty["count"] == 0 and "fewer" in empty["note"] and "overview" not in empty
    assert empty["catalog_overview"]["tissue"] == {"Brain / CNS": 3, "Brain": 1, "Whole body": 1}


def test_search_sort_by_size(site):
    c = CatalogClient(site)
    assert [d["id"] for d in tools.search_datasets(c, sort="size")["datasets"]] == ["big3d", "demo3d", "demo2d", "sparse3d", "anatomy3d"]
    import pytest
    with pytest.raises(ValueError, match="sort must be"):
        tools.search_datasets(c, sort="newest")


# --- describe_dataset ------------------------------------------------------------------------------
def test_describe_reports_units_columns_facets_lod(site):
    d = tools.describe_dataset(CatalogClient(site), "demo2d")
    assert d["kind"] == "2d" and d["organism"] == "Mus musculus" and d["technique"] == "Xenium"
    assert d["units"]["vertex_unit"] == "pixel" and d["units"]["um_per_unit"] == 0.2125
    assert d["bounds_um"] == [0, 0, 500, 500]
    assert [c["name"] for c in d["parquet_columns"]] == [
        "tile_x", "tile_y", "feature_id", "geom_type", "positions", "indices", "ring_lengths", "tags"]
    assert d["tag_keys"] == ["cell_type", "cell_id", "layer_type"]
    assert d["facets"] == [{"name": "expression", "about": "gene", "layout": "long", "key": "cell_id",
                            "n_columns": 3, "columns": ["cell_id", "gene", "count"]}]
    assert [l["zoom"] for l in d["lod"]] == [0, 1] and [l["n_parts"] for l in d["lod"]] == [1, 2]
    assert all(l["est_bytes"] > 0 for l in d["lod"]) and d["full_res_zoom"] == 1
    assert d["layers"] == [{"id": "cells", "geometry": "polygon", "zooms": [0, 1]},
                           {"id": "nuclei", "geometry": "polygon", "zooms": [1]}]
    assert any("multiply by 0.2125" in c for c in d["caveats"])


def test_describe_attributes_say_where_they_live_and_are_bounded(site):
    d = tools.describe_dataset(CatalogClient(site), "demo2d")
    by = {a["name"]: a for a in d["attributes"]}
    assert set(by) == {"cell_type", "gene"}            # real parquet columns and `zoom` are not attributes
    assert by["cell_type"]["in"] == "tags" and by["cell_type"]["examples"] == ["A", "B"]
    assert by["gene"]["in"] == "facet:expression"
    assert by["gene"]["n_values"] == 5000 and len(by["gene"]["examples"]) == 8
    assert len(json.dumps(d)) < 20_000


def test_describe_3d_uses_viewer_fallback_and_flags_mismatched_names(site):
    d = tools.describe_dataset(CatalogClient(site), "demo3d")
    assert d["units"]["vertex_unit"] == "nanometre" and d["bounds_um"] is None
    assert [l["zoom"] for l in d["lod"]] == [0, 1]
    assert "tile_d" in {c["name"] for c in d["parquet_columns"]} and d["tag_keys"] == ["body_id"]
    by = {a["name"]: a for a in d["attributes"]}
    assert by["cell_type"]["in"] == "facet:properties"      # the descriptor's name is the FACET column
    assert by["pre"]["range"] == [10, 50]
    assert d["layers"] == [{"id": "default", "geometry": "mesh", "zooms": [0, 1]}]


def test_describe_survives_unreadable_parts(site):
    d = tools.describe_dataset(CatalogClient(site), "big3d")     # 60,000 part names, no files
    assert d["parquet_columns"] is None and any("footer" in c for c in d["caveats"])
    assert [l["n_parts"] for l in d["lod"]] == [12_000] * 5 and d["lod"][0]["est_bytes"] is None
    assert d["attributes"][0]["n_values"] == 6000 and len(json.dumps(d)) < 20_000


# --- get_access -------------------------------------------------------------------------------------
def test_get_access_2d(site):
    a = tools.get_access(CatalogClient(site), "demo2d")
    f = a["features"]
    assert f["base_url"] == f"{site}/tiles2d/demo2d/features.parquet"
    assert f["url_template"].endswith("/zoom={zoom}/{part_file}") and f["full_res_zoom"] == 1
    assert [(z["zoom"], z["n_parts"]) for z in f["zooms"]] == [(0, 1), (1, 2)]
    assert f["layers"] == ["cells", "nuclei"] and f["example_parts"] == ["zoom=0/cells_part_000.mu.parquet"]
    assert a["facets"][0]["url"].endswith("facets/expression.parquet")
    assert a["raster"][0]["max_zoom"] == 1 and a["units"]["vertex_unit"] == "pixel"
    assert "reshape(-1, 2) * 0.2125" in a["python_snippet"] and "decode_geometry" in a["decode_note"]


def test_get_access_never_lists_parts(site):
    a = tools.get_access(CatalogClient(site), "big3d")
    assert len(json.dumps(a)) < 20_000 and "parts" not in a["features"] and "assets" not in a
    assert sum(z["n_parts"] for z in a["features"]["zooms"]) == 60_000
    assert len(a["features"]["example_parts"]) == 3 and "tilejson.json" in a["features"]["part_list"]
    assert a["tiles3d"]["tileset_url"].endswith("tileset.json")


def test_get_access_3d_via_viewer_descriptor(site):
    a = tools.get_access(CatalogClient(site), "demo3d")
    assert a["features"]["part_list"].endswith("tiles/demo3d/tilejson.json")     # where the parts really are
    assert a["facets"][0]["url"].endswith("tiles/demo3d/facets/properties.parquet")
    assert "reshape(-1, 3) * 0.001" in a["python_snippet"]


def test_describe_reports_link_and_bounds_after_index(site, tmp_path):
    from mudm_mcp import spatial
    c = CatalogClient(site, tmp_path / "cache")
    d = tools.describe_dataset(c, "demo3d")
    assert d["link"]["tag"] == "body_id" and d["bounds_um"] is None and [l["rows"] for l in d["lod"]] == [5, 6]
    assert d["revision"] == c.revision("demo3d") and [l["zooms"] for l in d["layers"]] == [[0, 1]]
    assert not any("rows_estimated" in l for l in d["lod"])
    spatial.count_features(c, "demo3d")
    assert len(tools.describe_dataset(c, "demo3d")["bounds_um"]) == 6
    assert next(a for a in d["attributes"] if a["name"] == "pre")["type"] == "number"
    d2 = tools.describe_dataset(c, "demo2d")
    assert {l["id"]: l["zooms"] for l in d2["layers"]} == {"cells": [0, 1], "nuclei": [1]}
    assert tools.get_access(c, "demo3d")["link"]["tag"] == "body_id"
    assert tools.get_access(c, "demo3d")["revision"] == c.revision("demo3d")


def test_describe_without_index_names_count_features(site, tmp_path):
    d = tools.describe_dataset(CatalogClient(site, tmp_path / "cache"), "demo3d")
    assert any("count_features" in x for x in d["caveats"]) and "get_geometry" in " ".join(d["caveats"])
    assert not list((tmp_path / "cache").rglob("skeleton_*")) and not list((tmp_path / "cache").rglob("features_z*"))
    assert not list((tmp_path / "cache").rglob("rows_z*"))   # no skeleton, no index; sampled footers are kept


def test_describe_samples_rows_on_a_level_with_many_leaves(site, tmp_path, monkeypatch):
    import json
    import shutil
    from pathlib import Path
    from mudm_mcp import levels
    root = Path(site)
    zdir = root / "tiles" / "demo3d" / "features.parquet" / "zoom=0"
    names = [f"part_{i:03d}.mu.parquet" for i in range(2, 9)]
    for n in names:
        shutil.copy(zdir / "part_000.mu.parquet", zdir / n)
    tj = root / "tiles" / "demo3d" / "tilejson.json"
    desc = json.loads(tj.read_text())
    asset = next(a for a in desc["assets"] if a.get("role") == "features")
    asset["parts"] = asset["parts"] + [f"zoom=0/{n}" for n in names]
    tj.write_text(json.dumps(desc))
    asked = []
    real = levels.read_footers
    monkeypatch.setattr(levels, "read_footers", lambda con, level, parts: (asked.append((level.zoom, list(parts))),
                                                                          real(con, level, parts))[1])
    d = tools.describe_dataset(CatalogClient(site, tmp_path / "cache"), "demo3d")
    assert max(len(p) for z, p in asked if z == 0) <= 3
    row = next(l for l in d["lod"] if l["zoom"] == 0)
    assert row["rows_estimated"] is True and row["n_parts"] == 9 and row["rows"] > 0


def test_describe_keeps_the_footers_it_samples(site, tmp_path, monkeypatch):
    from mudm_mcp import levels
    c = CatalogClient(site, tmp_path / "cache")
    first = tools.describe_dataset(c, "demo3d")["lod"]
    monkeypatch.setattr(levels, "read_footers", lambda *a, **k: pytest.fail("footers were read again"))
    assert tools.describe_dataset(c, "demo3d")["lod"] == first


def test_describe_reports_the_typed_type_of_a_text_numeric_column(site, tmp_path):
    from mudm_mcp import spatial
    c = CatalogClient(site, tmp_path / "cache")
    kind = lambda: {a["name"]: a["type"] for a in tools.describe_dataset(c, "demo3d")["attributes"]}   # noqa: E731
    assert kind()["pre"] == "number"                       # the descriptor's word, nothing typed yet
    spatial.count_features(c, "demo3d", group_by="cell_type")   # reads and types the attribute table
    typed = kind()
    assert typed["pre"] == "integer" and typed["post"] == "integer"   # text holding whole numbers: BIGINT
    assert typed["cell_type"] == "string"


def test_describe_marks_an_unreadable_level_and_says_so_once(site, tmp_path):
    from pathlib import Path
    (Path(site) / "tiles" / "demo3d" / "features.parquet" / "zoom=1" / "part_001.mu.parquet").unlink()
    d = tools.describe_dataset(CatalogClient(site, tmp_path / "cache"), "demo3d")
    rows = {l["zoom"]: l["rows"] for l in d["lod"]}
    assert rows[1] is None and rows[0] == 5
    assert sum("row count" in c for c in d["caveats"]) == 1

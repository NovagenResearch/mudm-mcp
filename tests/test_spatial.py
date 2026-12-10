"""count_features: micrometre boxes over stored-pixel geometry (offline `site` fixture)."""
import pytest

from mudm_mcp import spatial
from mudm_mcp.catalog_client import CatalogClient
from mudm_mcp.spatial import count_features


def _c(site, tmp_path):
    return CatalogClient(site, cache_dir=tmp_path / "cache")


def test_count_converts_pixels_to_um(site, tmp_path):
    r = count_features(_c(site, tmp_path), "demo2d", bbox_um=[0, 0, 50, 50])
    # cell centroids: (21.25, 21.25), (42.5, 21.25), (212.5, 212.5), (425, 425) µm. Read as µm, the stored
    # pixel values (100, 100) … would put NO cell in this box.
    assert r["status"] == "ok" and r["count"] == 2 and r["total_features"] == 4
    assert r["layer"] == "cells" and r["zoom"] == 0 and r["units"]["um_per_unit"] == 0.2125
    assert r["extent_um"] == [21.25, 21.25, 425.0, 425.0] and r["bounds_um"] == [0, 0, 500, 500]
    assert r["note"] is None and r["groups"] is None


def test_count_everything_and_box_edges_are_inclusive(site, tmp_path):
    c = _c(site, tmp_path)
    assert count_features(c, "demo2d")["count"] == 4
    assert count_features(c, "demo2d", bbox_um=[21.25, 21.25, 42.5, 21.25])["count"] == 2
    assert count_features(c, "demo2d", bbox_um=[200, 200, 450, 450])["count"] == 2


def test_count_merges_features_split_across_tiles(site, tmp_path):
    r = count_features(_c(site, tmp_path), "demo2d", zoom=1)      # zoom 1: cell 3 is stored as two halves
    assert r["count"] == 4 and r["total_features"] == 4 and "5 rows for 4 features" in r["note"]
    assert count_features(_c(site, tmp_path), "demo2d", zoom=1, bbox_um=[212, 212, 213, 213])["count"] == 1


def test_count_other_layer(site, tmp_path):
    r = count_features(_c(site, tmp_path), "demo2d", layer="nuclei", zoom=1, bbox_um=[0, 0, 50, 50])
    assert r["layer"] == "nuclei" and r["count"] == 2
    # the layer is chosen first: its coarsest zoom is 1 (nuclei have no zoom 0)
    r = count_features(_c(site, tmp_path), "demo2d", layer="nuclei", bbox_um=[0, 0, 50, 50])
    assert r["zoom"] == 1 and r["count"] == 2
    with pytest.raises(ValueError, match="no files at zoom 0.*exists at zooms: 1"):
        count_features(_c(site, tmp_path), "demo2d", layer="nuclei", zoom=0)


def test_count_group_by_tag(site, tmp_path):
    c = _c(site, tmp_path)
    assert count_features(c, "demo2d", group_by="cell_type")["groups"] == {"A": 2, "B": 2}
    assert count_features(c, "demo2d", group_by="cell_type", bbox_um=[0, 0, 300, 300])["groups"] == {"A": 2, "B": 1}
    assert count_features(c, "demo2d", group_by="cell_type", zoom=1)["groups"] == {"A": 2, "B": 2}
    with pytest.raises(ValueError, match=r"no key 'celltype'.*available keys: cell_type.*query_facets"):
        count_features(c, "demo2d", group_by="celltype")


@pytest.mark.parametrize("bbox", [[0, 0, 50], [50, 0, 0, 50], [0, 50, 50, 0], [0, 0, float("nan"), 5],
                                  [0, 0, 0, 1, 1, 1], "0,0,5,5", ["a", 0, 1, 1], []])
def test_count_rejects_bad_bbox(site, tmp_path, bbox):
    with pytest.raises(ValueError, match="bbox_um must be"):
        count_features(_c(site, tmp_path), "demo2d", bbox_um=bbox)
    assert not (tmp_path / "cache").exists()                     # rejected before anything is fetched


def test_count_outside_bounds_explains(site, tmp_path):
    r = count_features(_c(site, tmp_path), "demo2d", bbox_um=[9000, 9000, 9500, 9500])
    assert r["count"] == 0 and "outside the data" in r["note"] and "not pixels" in r["note"]
    r = count_features(_c(site, tmp_path), "demo2d", bbox_um=[100, 100, 110, 110])
    assert r["count"] == 0 and "No centroid falls in the box" in r["note"] and "pixels" not in r["note"]


def test_count_respects_the_index_gate(site, tmp_path):
    from mudm_mcp import index, levels
    c = _c(site, tmp_path)
    r = count_features(c, "demo2d", bbox_um=[0, 0, 1000, 1000], max_bytes=10)
    assert r["status"] == "needs_confirmation"
    assert index.get_index(c, levels.open_level(c, "demo2d"), build=False) is None
    r = count_features(c, "demo2d", max_bytes=10)
    assert r["status"] == "ok" and r["count"] == 4 and r["extent_um"] is None
    assert "extent_um was not computed" in r["note"]
    assert index.get_index(c, levels.open_level(c, "demo2d"), build=False) is None
    r = count_features(c, "demo2d", max_bytes=10, confirm_large=True)
    assert r["count"] == 4 and len(r["extent_um"]) == 4


def test_count_reads_no_attribute_table(site, tmp_path):
    from mudm_mcp import cost
    with cost.track() as spent:
        assert count_features(_c(site, tmp_path), "demo2d")["count"] == 4
    assert isinstance(spent.as_dict(0.0)["bytes_fetched"], int)            # no read of unknown size
    assert not (tmp_path / "cache" / "demo2d" / "index" / "attributes.json").exists()


@pytest.mark.live
@pytest.mark.parametrize("dataset", ["xenium-mouse-ileum", "cosmx-melanoma", "mibi-uterus", "visium-ffpe-breast"])
def test_live_units_calibration(dataset, tmp_path):
    """Coarsest zoom holds every catalogued feature once, and centroids (in µm) fall inside bounds_um."""
    c = CatalogClient("https://ngrf.mudm.io", tmp_path)
    r = count_features(c, dataset)
    assert r["zoom"] == 0 and r["note"] is None
    assert r["count"] == r["total_features"] == c.entry(dataset)["feature_count"]
    (x0, y0, x1, y1), (bx0, by0, bx1, by1) = r["extent_um"], r["bounds_um"]
    assert bx0 - 1 <= x0 and by0 - 1 <= y0 and x1 <= bx1 + 1 and y1 <= by1 + 1
    assert (x1 - x0) > 0.5 * (bx1 - bx0)          # and they fill it: the unit factor is not too small


# --- 3D regions, attribute groups, levels (Task 9) -------------------------------------------------
def test_count_3d_region_and_group_by_attribute(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = spatial.count_features(c, "demo3d", bbox_um=[0, -1, -1, 3.5, 1, 1], group_by="cell_type")
    assert (r["count"], r["total_features"], r["mode"]) == (3, 5, "intersects")
    assert r["groups"] == {"KCg-m": 2, "KCab-s": 1} and len(r["extent_um"]) == 6
    assert r["level"]["zoom"] == 0 and r["count_distinct_links"] == 3 and r["region"]["mode"] == "intersects"


def test_count_on_an_incomplete_level_says_so(site, tmp_path):
    r = spatial.count_features(CatalogClient(site, tmp_path / "cache"), "sparse3d")
    assert r["total_features"] == 2 and r["level"]["complete"] is False
    assert "Zoom 0 holds 2 of 3 features" in r["note"]


@pytest.mark.parametrize("ds,box,msg", [
    ("demo3d", [0, 0, 1, 1], r"\[xmin, ymin, zmin, xmax, ymax, zmax\]"),
    ("demo2d", [0, 0, 0, 1, 1, 1], r"\[xmin, ymin, xmax, ymax\]"),
    ("demo2d", [5, 5, 1, 1], "xmin <= xmax"),
])
def test_bad_boxes(site, tmp_path, ds, box, msg):
    with pytest.raises(ValueError, match=msg):
        spatial.count_features(CatalogClient(site, tmp_path / "cache"), ds, bbox_um=box)


def test_box_outside_the_data_says_where_the_data_is(site, tmp_path):
    r = spatial.count_features(CatalogClient(site, tmp_path / "cache"), "demo3d", bbox_um=[900, 900, 900, 950, 950, 950])
    assert r["count"] == 0 and "outside the data" in r["note"] and "micrometres" in r["note"]


def test_count_without_link_has_no_distinct_links(site, tmp_path):
    r = spatial.count_features(CatalogClient(site, tmp_path / "cache"), "anatomy3d")
    assert r["count_distinct_links"] is None and r["mode"] is None and r["region"] is None


def test_count_2d_reports_mode_and_level(site, tmp_path):
    r = count_features(_c(site, tmp_path), "demo2d", bbox_um=[0, 0, 50, 50])
    assert r["mode"] == "centroid" and r["level"]["zoom"] == 0 and r["region"]["mode"] == "centroid"
    assert r["count_distinct_links"] == 2 and "centroid" in r["method"]


def test_a_plain_count_does_not_build_the_index(site, tmp_path, monkeypatch):
    from mudm_mcp import index, levels
    c = _c(site, tmp_path)
    monkeypatch.setattr(spatial, "UNASKED_INDEX_MAX_BYTES", 1)
    r = spatial.count_features(c, "demo3d")
    assert (r["count"], r["total_features"], r["count_distinct_links"], r["extent_um"]) == (5, 5, 5, None)
    assert "A call with bbox_um builds it." in r["note"]
    assert index.get_index(c, levels.open_level(c, "demo3d"), build=False) is None
    plain = spatial.count_features(c, "demo3d", group_by="cell_type")["groups"]
    monkeypatch.undo()
    other = CatalogClient(site, tmp_path / "cache2")
    assert spatial.count_features(other, "demo3d", group_by="cell_type")["groups"] == plain


@pytest.mark.parametrize("ds", ["demo2d", "demo3d"])
def test_both_paths_agree(site, tmp_path, monkeypatch, ds):
    with monkeypatch.context() as m:
        m.setattr(spatial, "UNASKED_INDEX_MAX_BYTES", 1)
        without = spatial.count_features(CatalogClient(site, tmp_path / "a"), ds)
    with_ix = spatial.count_features(CatalogClient(site, tmp_path / "b"), ds)
    assert without["extent_um"] is None and with_ix["extent_um"] is not None
    for k in ("count", "total_features", "count_distinct_links", "level"):
        assert without[k] == with_ix[k]


def test_footers_are_read_once(site, tmp_path, monkeypatch):
    from mudm_mcp import levels
    asked, real = [], levels.read_footers
    monkeypatch.setattr(levels, "read_footers", lambda con, level, parts: (asked.extend(parts), real(con, level, parts))[1])
    spatial.count_features(_c(site, tmp_path), "demo3d", bbox_um=[0, -1, -1, 3.5, 1, 1])
    assert asked and len(asked) == len(set(asked))

"""Every answer says whether the level it read holds all of the layer's features."""
from mudm_mcp import levels, skeleton, tools
from mudm_mcp.catalog_client import CatalogClient

SENTENCE = "Zoom 0 holds 2 of 3 features; zoom 1 (full resolution) holds all of them."
REPORT0 = {"zoom": 0, "layer": None, "complete": False, "n_features": 2, "n_features_total": 3}
SQL = "SELECT count(DISTINCT feature_id) FROM features"


def _describe(c, dataset, zoom, layer=None):
    lv = levels.open_level(c, dataset, zoom, layer)
    return lv, skeleton.load_skeleton(c, lv)


def test_an_incomplete_level_is_reported(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv, table = _describe(c, "sparse3d", 0)
    assert lv.declared_total == 3
    assert skeleton.describe_level(lv, table) == (REPORT0, SENTENCE)


def test_the_finest_level_is_complete(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv, table = _describe(c, "sparse3d", 1)
    assert skeleton.describe_level(lv, table) == (
        {"zoom": 1, "layer": None, "complete": True, "n_features": 3, "n_features_total": 3}, None)
    lv, table = _describe(c, "demo2d", 1, "nuclei")
    assert lv.declared_total is None
    report, sentence = skeleton.describe_level(lv, table)
    assert report["complete"] is True and report["n_features_total"] == report["n_features"] and sentence is None


def test_without_a_declared_total_completeness_is_unknown(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv, table = _describe(c, "sparse3d", 0)
    r = skeleton.level_report(lv, table, None)
    assert r["complete"] is None and r["n_features"] == 2 and r["n_features_total"] is None


def test_a_declared_total_below_the_count_is_not_trusted(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv, table = _describe(c, "sparse3d", 0)
    r = skeleton.level_report(lv, table, 1)
    assert r["complete"] is None and r["n_features_total"] is None


def test_query_reports_its_level(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.query(c, "sparse3d", SQL)
    assert r["rows"] == [[2]] and r["level"] == REPORT0 and "Zoom 0 holds 2 of 3 features" in r["note"]
    r = tools.query(c, "sparse3d", SQL, zoom=1)
    assert r["rows"] == [[3]] and r["level"]["complete"] is True and "holds" not in (r.get("note") or "")


def test_query_reaches_a_layer_that_starts_above_zoom_0(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.query(c, "demo2d", "SELECT count(*) FROM features", layer="nuclei")
    assert r["zoom"] == 1 and r["level"]["complete"] is True


def test_query_reports_its_level_on_a_downloaded_copy(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    tools.download(c, "sparse3d", zoom=0)
    r = tools.query(c, "sparse3d", SQL)
    assert r["rows"] == [[2]] and r["level"] == REPORT0 and SENTENCE in r["note"]

"""Attribute-table reads are estimated from the table's footer, gated and charged to the call's budget."""
import json

import pytest

from mudm_mcp import facets, index, levels, select, spatial, tools
from mudm_mcp.catalog_client import CatalogClient


def _c(site, tmp_path, name="cache"):
    return CatalogClient(site, tmp_path / name)


def _properties(site) -> str:
    return str(site / "tiles/demo3d/facets/properties.parquet")


def _warm(c):
    """One unpatched read: the typing of demo3d's attribute table is now cached."""
    assert facets.query_facets(c, "demo3d", "SELECT count(*) FROM facets")["rows"] == [[5]]


def test_column_bytes_come_from_the_footer(site, tmp_path):
    import pyarrow.parquet as pq
    c = _c(site, tmp_path)
    sizes = index.store_column_bytes(c, "demo3d", _properties(site))
    assert list(sizes) == ["id", "body_id", "cell_type", "pre", "post"]
    assert all(isinstance(v, int) and v > 0 for v in sizes.values())
    assert sum(sizes.values()) < (site / "tiles/demo3d/facets/properties.parquet").stat().st_size
    assert pq.read_schema(_properties(site)).names == list(sizes)


@pytest.mark.parametrize("sql,expected", [
    ("SELECT count(*) FROM facets", set()),
    ("SELECT cell_type, count(*) FROM facets GROUP BY 1", {"cell_type"}),
    ("SELECT fa.pre FROM features f JOIN facets fa ON f.link = fa.body_id WHERE fa.cell_type LIKE 'KC%'",
     {"fa", "pre", "f", "link", "body_id", "cell_type"}),
    ("WITH x AS (SELECT pre FROM facets) SELECT max(pre) FROM x", {"pre"}),
    ("SELECT * FROM facets", None),
    ("SELECT fa.* FROM facets fa", None),
    ("SELECT COLUMNS('m_.*') FROM facets", None),
    ("SELECT * EXCLUDE (pre) FROM facets", None),
    ("not sql", None),
    ("SELECT #1 FROM facets", None),
    ("SELECT a FROM facets AS f(a, b)", None),
    ("SELECT pre FROM facets AS f(a)", None),
    ("SELECT 1 FROM facets a NATURAL JOIN facets b", None),
    ("SELECT pre FROM facets NATURAL JOIN features", None),
    ("SELECT pre FROM facets PIVOT (sum(post) FOR cell IN ('a'))", None),
    ("SELECT * FROM (UNPIVOT facets ON pre INTO NAME n VALUE v)", None),
    ("SELECT pre.x FROM facets", {"pre", "x"}),
    ('SELECT "pre"."x" FROM facets', {"pre", "x"}),
    ("SELECT f.pre FROM facets f", {"f", "pre"}),
    ("DESCRIBE facets", set()),
    ("DESCRIBE SELECT * FROM facets", set()),
    ("SHOW facets", set()),
    ("SELECT column_name FROM (DESCRIBE facets)", {"column_name"}),
    ("SUMMARIZE facets", None),
    ("SELECT main.facets FROM facets", None),
    ("SELECT memory.main.facets FROM facets", None),
    ("SELECT main.facets.pre FROM facets", {"main", "facets", "pre"}),
    ("SELECT f.f FROM facets f", None),
])
def test_sql_columns(sql, expected):
    assert tools.sql_columns(sql) == expected


def test_query_facets_asks_before_a_large_read(site, tmp_path, monkeypatch):
    c = _c(site, tmp_path)
    _warm(c)
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    r = facets.query_facets(c, "demo3d", "SELECT cell_type FROM facets")
    assert r["status"] == "needs_confirmation"
    assert r["est_bytes"] == index.store_column_bytes(c, "demo3d", _properties(site))["cell_type"]
    assert "properties" in r["hint"] and "demo3d" in r["hint"]
    assert facets.query_facets(c, "demo3d", "SELECT count(*) FROM facets")["rows"] == [[5]]
    ok = facets.query_facets(c, "demo3d", "SELECT cell_type FROM facets", confirm_large=True)
    assert len(ok["rows"]) == 5


def test_the_first_typing_read_is_gated(site, tmp_path, monkeypatch):
    c = _c(site, tmp_path)
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    r = facets.query_facets(c, "demo3d", "SELECT count(*) FROM facets")   # pre and post: text declared numeric
    assert r["status"] == "needs_confirmation"
    assert not facets._typing_path(c, "demo3d").exists()                   # only the footer was read
    sizes = index.store_column_bytes(c, "demo3d", _properties(site))
    assert r["est_bytes"] == sizes["pre"] + sizes["post"]
    monkeypatch.undo()
    assert facets.query_facets(c, "demo3d", "SELECT count(*) FROM facets")["rows"] == [[5]]
    assert facets._typing_path(c, "demo3d").exists()


def test_query_join_asks_before_a_large_attribute_read(site, tmp_path, monkeypatch):
    c = _c(site, tmp_path)
    _warm(c)
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    r = tools.query(c, "demo3d", "SELECT fa.cell_type FROM features f JOIN facets fa ON f.link = fa.body_id")
    assert r["status"] == "needs_confirmation" and "properties" in r["hint"]
    assert tools.query(c, "demo3d", "SELECT count(*) FROM features")["rows"] == [[5]]


def test_where_asks_before_a_large_attribute_read(site, tmp_path, monkeypatch):
    c = _c(site, tmp_path)
    _warm(c)
    expected = select.get_geometry(c, "demo3d", where="fa.cell_type LIKE 'KC%'")
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    r = select.get_geometry(c, "demo3d", where="fa.cell_type LIKE 'KC%'")
    assert r["status"] == "needs_confirmation"
    ok = select.get_geometry(c, "demo3d", where="fa.cell_type LIKE 'KC%'", confirm_large=True)
    assert ok["n_selected"] == expected["n_selected"] == 3 and ok["features"] == expected["features"]
    lod = tools.get_lod(c, "demo3d", where="fa.cell_type LIKE 'KC%'")
    assert lod["status"] == "needs_confirmation"


def test_group_by_a_table_column_is_gated(site, tmp_path, monkeypatch):
    c = _c(site, tmp_path)
    _warm(c)
    plain = spatial.count_features(c, "demo3d", group_by="cell_type")
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    r = spatial.count_features(c, "demo3d", group_by="cell_type")
    assert r["status"] == "needs_confirmation"
    ok = spatial.count_features(c, "demo3d", group_by="cell_type", confirm_large=True)
    assert ok["groups"] == plain["groups"]


def test_save_reads_every_column_and_is_gated(site, tmp_path, monkeypatch):
    c = _c(site, tmp_path)
    _warm(c)
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    r = select.get_geometry(c, "demo3d", feature_ids=[1001], save=True)
    assert r["status"] == "needs_confirmation" and "5 of 5 columns" in r["hint"]


def test_content_search_stays_within_the_budget(site, tmp_path, monkeypatch):
    from mudm_mcp import server, vocab
    monkeypatch.setenv("MUDM_BASE_URL", str(site))
    monkeypatch.setenv("MUDM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(server, "_client", None)
    n = len(server._get_client().entries())
    full = vocab.search_features(_c(site, tmp_path, "other"), "kc")
    assert full["not_searched"] == []
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 450)   # demo3d reads 416 bytes: it fits alone, not with another
    first = server.search_features("kc")
    assert len(first["not_searched"]) >= 1
    for _ in range(n):
        r = server.search_features("kc")
        if not r["not_searched"]:
            break
    assert r["not_searched"] == [] and r["matches"] == full["matches"]


def test_a_measured_read_over_http_gives_the_same_answer(site, http_site, tmp_path):
    from mudm_mcp import cost
    sql = "SELECT cell_type FROM facets"
    with cost.track() as k:
        over_http = facets.query_facets(CatalogClient(http_site.url, tmp_path / "h"), "demo3d", sql)
    assert k.as_dict(0.0)["bytes_estimated"] is False
    assert over_http["rows"] == facets.query_facets(_c(site, tmp_path), "demo3d", sql)["rows"]


def test_a_positional_reference_is_gated(site, tmp_path, monkeypatch):
    c = _c(site, tmp_path)
    _warm(c)
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    assert facets.query_facets(c, "demo3d", "SELECT #1 FROM facets")["status"] == "needs_confirmation"


def test_a_column_name_with_a_comma_is_counted(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"CD3, CD4": [float(i) for i in range(50)], "pre": [{"x": i} for i in range(50)],
                             "id": list(range(50))}), path)
    total = sum(pq.ParquetFile(path).metadata.row_group(0).column(i).total_compressed_size
                for i in range(pq.ParquetFile(path).metadata.row_group(0).num_columns))
    sizes = index.store_column_bytes(CatalogClient(tmp_path, tmp_path / "cache"), "demo3d", str(path))
    assert list(sizes) == ["CD3, CD4", "pre", "id"] and all(v > 0 for v in sizes.values())
    assert sum(sizes.values()) == total


def test_describe_reads_no_column_and_star_offers_describe(site, tmp_path, monkeypatch):
    c = _c(site, tmp_path)
    _warm(c)
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    assert len(facets.query_facets(c, "demo3d", "DESCRIBE facets")["rows"]) == 5
    r = facets.query_facets(c, "demo3d", "SELECT * FROM facets LIMIT 5")
    assert r["status"] == "needs_confirmation"
    assert r["hint"].index("DESCRIBE facets lists the columns") < r["hint"].index("name only the columns")


def test_a_whole_row_named_through_a_qualified_name_is_gated(site, tmp_path, monkeypatch):
    c = _c(site, tmp_path)
    _warm(c)
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    assert facets.query_facets(c, "demo3d", "SELECT main.facets FROM facets")["status"] == "needs_confirmation"


def test_a_chunk_with_two_possible_owners_counts_for_both(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = tmp_path / "t.parquet"
    pq.write_table(pa.table({"a": [{"b": i} for i in range(200)], "a, b": [float(i) * 1.7 for i in range(200)]}),
                   path)
    group = pq.ParquetFile(path).metadata.row_group(0)
    chunks = [group.column(i).total_compressed_size for i in range(group.num_columns)]
    sizes = index.store_column_bytes(CatalogClient(tmp_path, tmp_path / "cache"), "demo3d", str(path))
    assert list(sizes) == ["a", "a, b"] and min(sizes.values()) > 0 and min(sizes.values()) >= max(chunks)

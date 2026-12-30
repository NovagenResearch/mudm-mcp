"""query_facets over the local `site` fixture; one live check of the demo query."""
import json

import pytest

from mudm_mcp.catalog_client import CatalogClient, DatasetNotFound
from mudm_mcp.facets import query_facets


def test_query_facets_wide_via_agent_descriptor(site):
    r = query_facets(CatalogClient(site), "demo3d", "SELECT count(*) FROM facets WHERE cell_type LIKE 'KC%'")
    assert r["rows"] == [[3]] and r["facet"] == "properties" and r["layout"] == "wide"
    assert [c["name"] for c in r["schema"]] == ["id", "body_id", "cell_type", "pre", "post"]
    assert {c["name"]: c["type"] for c in r["schema"]}["pre"] == "BIGINT"   # exposed (cast) type
    assert r["missing_columns"] == ["brain_regions"]          # advertised by the descriptor, not in the file
    assert r["source"].endswith("tiles/demo3d/facets/properties.parquet")


def test_query_facets_via_viewer_descriptor_relative_href(site):
    agent = site / "datasets" / "demo3d" / "tilejson.json"
    doc = json.loads(agent.read_text())
    doc["assets"] = [a for a in doc["assets"] if a["role"] != "facets"]
    agent.write_text(json.dumps(doc))
    r = query_facets(CatalogClient(site), "demo3d",
                     "SELECT cell_type, count(*) AS n FROM facets GROUP BY 1 ORDER BY n DESC, 1 LIMIT 1")
    assert r["rows"] == [["KCg-m", 2]]


def test_query_facets_long(site):
    r = query_facets(CatalogClient(site), "demo2d",
                     "SELECT gene, sum(count) AS total FROM facets GROUP BY 1 ORDER BY 1;")
    assert r["rows"] == [["Gad1", 10], ["Slc17a7", 17]] and r["facet"] == "expression"
    assert "missing_columns" not in r and r["truncated"] is False


def test_query_facets_is_capped(site):
    r = query_facets(CatalogClient(site), "demo2d", "SELECT * FROM facets", max_rows=4)
    assert r["n_rows"] == 4 and r["truncated"] is True


def test_query_facets_bad_column_lists_available(site):
    with pytest.raises(ValueError, match=r"brain_regions.*Available columns: id, body_id, cell_type, pre, post"):
        query_facets(CatalogClient(site), "demo3d", "SELECT brain_regions FROM facets")
    with pytest.raises(ValueError, match="named `facets`"):
        query_facets(CatalogClient(site), "demo3d", "SELECT * FROM neurons")


def test_query_facets_store_name_is_an_alias_of_the_view(site):
    c = CatalogClient(site)          # what a model writes after reading describe_dataset's facet name
    assert query_facets(c, "demo3d", "SELECT count(*) FROM properties")["rows"] == [[5]]
    r = query_facets(c, "demo2d", "SELECT gene, sum(count) FROM expression GROUP BY 1 ORDER BY 1")
    assert r["rows"] == [["Gad1", 10], ["Slc17a7", 17]]
    with pytest.raises(Exception, match="(?i)single SELECT"):
        query_facets(c, "demo3d", "DROP VIEW properties")


def test_query_facets_store_selection(site):
    c = CatalogClient(site)
    assert query_facets(c, "demo3d", "SELECT 1 FROM facets LIMIT 1", facet="properties")["n_rows"] == 1
    with pytest.raises(ValueError, match="available: properties"):
        query_facets(c, "demo3d", "SELECT 1", facet="expression")


def test_query_facets_no_store_and_unknown_dataset(site):
    with pytest.raises(ValueError, match="no facet store"):
        query_facets(CatalogClient(site), "big3d", "SELECT 1")
    with pytest.raises(DatasetNotFound):
        query_facets(CatalogClient(site), "nope", "SELECT 1")


def test_query_facets_is_sandboxed(site):
    import duckdb
    c = CatalogClient(site)
    with pytest.raises(duckdb.Error):
        query_facets(c, "demo3d", f"SELECT * FROM '{site}/tiles2d/demo2d/facets/expression.parquet'")
    with pytest.raises(ValueError, match="single SELECT"):
        query_facets(c, "demo3d", "COPY facets TO 'x.csv'")


@pytest.mark.live
def test_live_kenyon_cells(tmp_path):
    c = CatalogClient("https://ngrf.mudm.io", tmp_path)
    r = query_facets(c, "hemibrain", "SELECT cell_type, count(*) AS n FROM facets WHERE cell_type LIKE 'KC%' "
                                     "GROUP BY 1 ORDER BY n DESC LIMIT 3")
    assert r["rows"] == [["KCg-m", 590], ["KCab-m", 342], ["KCab-s", 223]]


@pytest.mark.live
def test_live_gene_expression_without_download(tmp_path):
    c = CatalogClient("https://ngrf.mudm.io", tmp_path)
    r = query_facets(c, "xenium-mouse-brain-coronal", "SELECT count(DISTINCT cell_id) FROM facets WHERE gene = 'Gad1'",
                     facet="expression")   # the dataset has several stores: the choice must be named
    assert r["rows"][0][0] > 1000 and not list(tmp_path.rglob("*.parquet"))


def test_text_numbers_are_exposed_as_numbers(site):
    c = CatalogClient(site)
    r = query_facets(c, "demo3d", "SELECT sum(pre) AS s, max(post) AS m, any_value(typeof(pre)) AS t FROM facets")
    assert r["rows"] == [[150, 4, "BIGINT"]]
    assert r["casts"] == {"pre": "BIGINT", "post": "BIGINT"} and r["unparsed"] == {"post": 1}


def test_typed_view_double_and_no_unparsed(site, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from mudm_mcp.facets import typed_view
    path = tmp_path / "p.parquet"
    pq.write_table(pa.table({"a": ["1.5", "2", None], "b": ["1", "2", "3"], "c": ["x", "y", "z"]}), path)
    desc = {"vector_layers": [{"fields": {"a": "number", "b": "integer", "c": "string"}}]}
    v = typed_view(CatalogClient(site), "demo3d", {"url": str(path)}, desc)
    assert v["casts"] == {"a": "DOUBLE", "b": "BIGINT"} and v["unparsed"] == {}


def test_big_and_decimal_text_integers_are_not_rounded(site, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from mudm_mcp.facets import typed_view
    path = tmp_path / "p.parquet"
    pq.write_table(pa.table({"big": ["9007199254740993", "1"], "dec": ["12.0", "3"],
                             "huge": ["99999999999999999999", "1"], "neg": ["-5", "7"]}), path)
    desc = {"vector_layers": [{"fields": {c: "integer" for c in ("big", "dec", "huge", "neg")}}]}
    v = typed_view(CatalogClient(site), "demo3d", {"url": str(path)}, desc)
    assert v["casts"] == {"big": "BIGINT", "dec": "DOUBLE", "huge": "DOUBLE", "neg": "BIGINT"}
    from mudm_mcp.sandbox import open_views, run_select
    con = open_views({"t": {"source": v["source"], "select": v["select"]}})
    assert run_select(con, "SELECT max(big), sum(neg) FROM t")["rows"] == [[9007199254740993, 2]]


def test_typed_view_decision_is_cached_like_catalog_json(site, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from mudm_mcp import cost
    from mudm_mcp.facets import typed_view
    path = tmp_path / "p.parquet"
    pq.write_table(pa.table({"a": ["1", "x"]}), path)
    desc, store = {"vector_layers": [{"fields": {"a": "integer"}}]}, {"url": str(path)}
    c = CatalogClient(site, tmp_path / "cache")
    rev = c.revision("demo3d")                                   # callers pass it: typed_view reads no descriptor
    assert typed_view(c, "demo3d", store, desc, read=False, revision=rev) is None   # not cached: nothing is read
    first = typed_view(c, "demo3d", store, desc, revision=rev)
    path.unlink()                                                             # a cached decision reads nothing
    with cost.track() as spent:
        again = typed_view(c, "demo3d", store, desc, read=False, revision=rev)
    assert first["read"] and not again["read"] and spent.as_dict(0.0)["sources"] == ["cache"]
    keys = ("select", "casts", "unparsed", "types")
    assert [again[k] for k in keys] == [first[k] for k in keys] and again["unparsed"] == {"a": 1}
    assert typed_view(CatalogClient(site, tmp_path / "cache", json_ttl_s=0), "demo3d", store, desc,
                      read=False, revision=rev) is None                                     # expires with catalog JSON
    assert typed_view(c, "demo3d", store, {"vector_layers": []}, read=False, revision=rev) is None   # declared types changed


def test_query_facets_reports_its_own_read_when_the_typing_is_cached(site, tmp_path):
    from mudm_mcp import cost
    cache = tmp_path / "cache"
    query_facets(CatalogClient(site, cache), "demo3d", "SELECT 1")          # types the table and caches that
    for j in site.rglob("*.json"):                                             # an http client with fresh JSON
        (cache / j.relative_to(site)).parent.mkdir(parents=True, exist_ok=True)
        (cache / j.relative_to(site)).write_bytes(j.read_bytes())
    with cost.track() as spent:
        r = query_facets(CatalogClient("http://catalog.invalid", cache), "demo3d", "SELECT count(*) FROM facets")
    assert r["rows"] == [[5]]
    assert (spent.as_dict(0.0)["sources"], spent.as_dict(0.0)["bytes_fetched"]) == (["cache", "remote"], None)

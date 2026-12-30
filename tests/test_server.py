"""Server wiring: tools register on the MCPServer app with metadata, annotations and clean errors."""
import asyncio

import pytest

TOOLS = {"search_datasets", "search_features", "describe_dataset", "get_access", "query_facets",
         "query_ontology", "count_features", "download", "query", "get_geometry", "sample_patches", "get_lod"}
READ_ONLY_TOOLS = {"search_datasets", "describe_dataset", "get_access", "query_facets", "query_ontology"}
COST_KEYS = {"elapsed_s", "bytes_fetched", "bytes_estimated", "sources"}


def _tools():
    from mudm_mcp import server
    return {t.name: t for t in server.mcp._tool_manager.list_tools()}


def test_server_is_mcp2_with_version_and_instructions():
    from mcp.server.mcpserver import MCPServer

    import mudm_mcp
    from mudm_mcp import server
    assert isinstance(server.mcp, MCPServer)
    assert mudm_mcp.__version__ == "0.3.1"
    assert "search_datasets" in server.INSTRUCTIONS and len(server.INSTRUCTIONS.splitlines()) <= 60


def test_server_registers_all_tools():
    from mudm_mcp import server
    assert set(_tools()) == TOOLS
    assert callable(server.main)


def test_tool_input_schemas_generated():
    schema = _tools()["describe_dataset"].parameters
    assert "dataset_id" in schema.get("properties", {})


def test_twelve_tools_are_registered():
    from mudm_mcp import server
    assert {t.name for t in asyncio.run(server.mcp.list_tools())} == TOOLS


def test_instructions_state_the_level_rules_and_no_false_claim():
    from mudm_mcp import server
    text = server.INSTRUCTIONS
    assert "complete" in text and "cheapest complete copy" not in text
    assert "500 MB" in text and "bbox_um" in text and "cost" in text and "link" in text
    for name in TOOLS - {"get_access"}:
        assert name in text, name


def test_prose_has_no_dashes_or_filler():
    import re
    from mudm_mcp import server
    texts = [server.INSTRUCTIONS] + [t.description for t in _tools().values()]
    for text in texts:
        assert not re.search("[\u2014\u2013]", text) and not re.search(r"\b(simply|just|powerful)\b", text, re.I)
        assert "published" not in text and "Call download first" not in text
    assert len(_tools()) == 12 and all(t.description for t in _tools().values())
    with open(server.__file__, encoding="utf-8") as f:
        assert not re.search("[\u2014\u2013]", f.read())


def test_tools_are_annotated_read_only_except_cache_writers():
    for name, t in _tools().items():
        assert t.annotations is not None, name
        if name not in READ_ONLY_TOOLS:  # derive tables or download into the local cache: never auto-approved
            assert t.annotations.read_only_hint is False
            assert t.annotations.destructive_hint is False and t.annotations.idempotent_hint is True
        else:
            assert t.annotations.read_only_hint is True, name


@pytest.fixture
def local_server(site, tmp_path, monkeypatch):
    from mudm_mcp import server
    monkeypatch.setenv("MUDM_BASE_URL", str(site))
    monkeypatch.setenv("MUDM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(server, "_client", None)
    return server


def test_unknown_dataset_raises_toolerror_with_suggestions(local_server):
    from mcp.server.mcpserver.exceptions import ToolError
    with pytest.raises(ToolError, match=r"Unknown dataset 'demo2'.*Did you mean: demo2d"):
        local_server.describe_dataset("demo2")


def test_tool_value_errors_become_toolerrors(local_server):
    from mcp.server.mcpserver.exceptions import ToolError
    with pytest.raises(ToolError, match="single SELECT"):  # query reads in place now: a rejected statement instead
        local_server.query("demo2d", "SELECT 1; SELECT 2")
    with pytest.raises(ToolError, match="not available"):  # get_lod reads in place now; a bad zoom is the error
        local_server.get_lod("demo2d", zoom=99)


def test_search_and_describe_through_the_server(local_server):
    assert local_server.search_datasets(q="mouse brain")["datasets"][0]["id"] == "demo2d"
    assert local_server.describe_dataset("demo2d")["units"]["vertex_unit"] == "pixel"


def test_query_facets_through_the_server(local_server):
    from mcp.server.mcpserver.exceptions import ToolError
    r = local_server.query_facets("demo3d", "SELECT count(*) FROM facets WHERE cell_type LIKE 'KC%'")
    assert r["rows"] == [[3]]
    with pytest.raises(ToolError, match="Available columns"):
        local_server.query_facets("demo3d", "SELECT brain_regions FROM facets")
    with pytest.raises(ToolError, match="Permission|disabled"):
        local_server.query_facets("demo3d", "SELECT * FROM read_csv('/etc/hosts')")


def test_query_facets_takes_confirm_large(local_server):
    r = local_server.query_facets("demo3d", "SELECT cell_type FROM facets", confirm_large=True)
    assert len(r["rows"]) == 5
    assert "confirm_large" in _tools()["query_facets"].parameters["properties"]


def test_query_ontology_through_the_server(local_server, site):
    from conftest import give_ontology
    from mcp.server.mcpserver.exceptions import ToolError
    r = local_server.query_ontology("SELECT count(*) FROM ties")       # a catalog without the tables
    assert r["status"] == "no_edition" and set(r["cost"]) == COST_KEYS
    give_ontology(site, str(site))
    r = local_server.query_ontology("SELECT subject_label FROM ties ORDER BY 1", max_rows=2)
    assert r["rows"] == [["KCg-m"], ["N"]] and r["truncated"] is True
    assert (r["ontology"]["rows"], r["ontology"]["reviewed_rows"]) == (3, 0) and set(r["cost"]) == COST_KEYS
    with pytest.raises(ToolError, match="query_ontology: .*Views and columns: ties"):
        local_server.query_ontology("SELECT nope FROM ties")


def test_count_features_through_the_server(local_server):
    from mcp.server.mcpserver.exceptions import ToolError
    assert local_server.count_features("demo2d", bbox_um=[0, 0, 50, 50])["count"] == 2
    with pytest.raises(ToolError, match="bbox_um must be"):
        local_server.count_features("demo2d", bbox_um=[50, 0, 0, 50])
    assert local_server.count_features("demo3d")["count"] == 5      # 3D datasets count too (Task 9)


def test_wire_result_is_one_compact_json_text_block(local_server):
    """Hosts read the text block: it must be compact JSON (no pretty-printing, no duplicate structured
    copy), because the response-size budget is measured on that form."""
    import asyncio
    import json
    res = asyncio.run(local_server.mcp.call_tool("describe_dataset", {"dataset_id": "demo2d"}))
    blocks = res[0] if isinstance(res, tuple) else getattr(res, "content", res)
    structured = res[1] if isinstance(res, tuple) else getattr(res, "structured_content", None)
    assert len(blocks) == 1 and not structured
    text = blocks[0].text
    direct = local_server.describe_dataset("demo2d")
    assert "\n" not in text and set(json.loads(text)["cost"]) == COST_KEYS
    assert {k: v for k, v in json.loads(text).items() if k != "cost"} == {k: v for k, v in direct.items() if k != "cost"}
    assert len(text) <= len(json.dumps(direct))


def test_every_response_reports_cost(site, tmp_path, monkeypatch):
    from mudm_mcp import server
    monkeypatch.setenv("MUDM_BASE_URL", str(site))
    monkeypatch.setenv("MUDM_CACHE_DIR", str(tmp_path / "c"))
    monkeypatch.setattr(server, "_client", None)
    for call in (lambda: server.search_datasets(), lambda: server.query("demo3d", "SELECT count(*) FROM features"),
                 lambda: server.get_geometry("demo3d", feature_ids=[1]), lambda: server.get_lod("demo3d")):
        r = call()
        assert set(r["cost"]) == COST_KEYS
    again = server.query("demo3d", "SELECT count(*) FROM features")       # skeleton now cached
    assert "cache" in again["cost"]["sources"] and again["cost"]["elapsed_s"] >= 0


def test_a_gated_result_carries_cost_too(local_server):
    r = local_server.download("big3d", zoom="max")
    assert r["status"] == "needs_confirmation" and set(r["cost"]) == COST_KEYS


def test_query_tool_takes_a_level(local_server):
    assert local_server.query("demo3d", "SELECT count(*) FROM features", zoom=1)["zoom"] == 1
    assert local_server.query("demo2d", "SELECT count(*) FROM features", layer="nuclei")["layer"] == "nuclei"


def test_get_lod_and_sample_patches_default_to_no_download(local_server):
    assert len(local_server.get_lod("demo3d")["levels"]) == 2
    assert local_server.sample_patches("demo2d")["zoom"] == 0


def test_search_features_through_the_server(local_server):
    r = local_server.search_features("kc")
    assert r["matches"] and set(r["cost"]) == COST_KEYS


def test_the_budget_is_one_per_call(local_server, monkeypatch):
    """Either level of demo3d fits alone, not both: the second fetch of one call is refused, but the same
    function called without the server's budget reads both."""
    from mudm_mcp import tools
    where = "fa.cell_type LIKE 'KC%'"
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 2_900)   # the selection's geometry and footers: 2,293 and 2,396 bytes, plus the attribute read the budget now counts
    r = local_server.get_lod("demo3d", where=where)
    status = [lv.get("status") for lv in r["levels"]]
    assert sorted(map(str, status)) == ["None", "needs_confirmation"]
    assert [lv["n_features"] for lv in r["levels"] if "n_features" in lv] == [3]
    plain = tools.get_lod(local_server._get_client(), "demo3d", where=where)
    assert all("n_features" in lv for lv in plain["levels"])


def test_server_cost_is_measured_over_http(http_site, tmp_path, monkeypatch):
    from mudm_mcp import server
    monkeypatch.setenv("MUDM_BASE_URL", http_site.url)
    monkeypatch.setenv("MUDM_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(server, "_client", None)
    http_site.reset()
    r = server.query("demo3d", "SELECT count(DISTINCT f.feature_id) FROM features f JOIN facets fa "
                               "ON f.link = fa.body_id WHERE fa.cell_type LIKE 'KC%'")
    assert r["cost"]["bytes_estimated"] is False and r["cost"]["bytes_fetched"] == http_site.bytes_sent > 0
    http_site.reset()
    r = server.search_features("kc")
    assert r["cost"]["bytes_estimated"] is False and r["cost"]["bytes_fetched"] == http_site.bytes_sent



def test_text_says_where_sql_can_filter_on_position():   # 0.2.2: text only
    """Attribute tables of some datasets carry each feature's box and centre in micrometres, so the text an
    agent is shown no longer says that SQL cannot filter on coordinates, and it names the columns."""
    from mudm_mcp import server, tools
    d = {n: " ".join(t.description.split()) for n, t in _tools().items()}
    instructions = " ".join(server.INSTRUCTIONS.split())
    for text in (instructions, d["query"], d["query_facets"], tools._DECODE_NOTE):
        assert "SQL cannot filter on coordinates" not in text
        assert "Coordinates cannot be filtered in SQL" not in text
    box = ("x_min_um", "y_min_um", "x_max_um", "y_max_um", "x_center_um", "y_center_um",
           "z_min_um", "z_max_um", "z_center_um")
    for text in (instructions, d["query_facets"], tools._DECODE_NOTE):
        for column in box:
            assert column in text, column
        assert "describe_dataset" in text and "micrometres" in text
    assert "cannot read vertices" in instructions and "bbox_um" in instructions   # what still holds
    assert "query_facets" in d["query"] and "bbox_um" in d["query"]
    assert "nucleus_" in d["query_facets"]


def test_the_ontology_text_says_what_misled_agents():
    """Agents given earlier wordings missed healthy samples, animal models, markers under their short name and
    parts of organs, and added up rival label columns. The text names no edition, count or left-out dataset."""
    text = " ".join(_tools()["query_ontology"].description.split())
    for words in ("path = 'is_a'", "either path for organs", "subject_label ILIKE", "skos:narrowMatch",
                  "skos:relatedMatch", "PATO:0000461", "aspect 'model'", "label_origin", "strongest stain",
                  "mostly in pixels", "never add columns up", "CL:0000108", "aspect 'molecule'", "used only to outline cells",
                  "Many datasets have no cell labels", "Long results are cut", "search_features",
                  "facet=<file without .parquet>", "tags['<field>']", 'No row is never a "no"',
                  "reviewed_rows", "Tell the user how many", "no_edition"):
        assert words in text, words
    for words in ("0.1", "48", "banc", "flywire"):
        assert words not in text, words


def test_the_tool_list_stays_small():
    """scripts/host_smoke.py holds the same limit; a host reads this list in every session."""
    import json
    from mudm_mcp import server
    listed = json.dumps([t.model_dump(mode="json") for t in asyncio.run(server.mcp.list_tools())])
    assert "query_ontology" in listed and len(listed) < 30_000


def test_descriptions_name_no_fixture_dataset():   # M4
    from mudm_mcp import server
    texts = [server.INSTRUCTIONS] + [t.description for t in _tools().values()]
    for text in texts:
        for fixture in ("demo2d", "demo3d", "anatomy3d", "big3d"):
            assert fixture not in text, fixture
    assert all(len(line) <= 110 for line in server.INSTRUCTIONS.splitlines())


def test_description_statements_match_the_code():   # M3, M5, M6, M7, M9
    from mudm_mcp import server
    d = {n: " ".join(t.description.split()) for n, t in _tools().items()}
    assert "(all but download)" not in server.INSTRUCTIONS
    assert "download has its own defaults" in server.INSTRUCTIONS
    assert "bytes_fetched is null when the size is not known" in server.INSTRUCTIONS
    assert "one Parquet footer" not in d["describe_dataset"]
    for word in ("``link``", "``revision``", "``bounds_um``", "a sample of Parquet footers for each zoom"):
        assert word in d["describe_dataset"], word
    assert "geometry of the listed features only" not in d["sample_patches"]
    assert "the geometry of the files that hold the listed features" in d["sample_patches"]
    assert "carried to the other levels by feature id" in d["get_lod"] and "only that level is returned" in d["get_lod"]
    assert "under 20,000 characters in all" in d["get_geometry"] and "about 20,000" not in d["get_geometry"]

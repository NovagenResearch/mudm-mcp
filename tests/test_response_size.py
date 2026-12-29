"""Every tool response must fit an MCP host's output budget: at most 20,000 characters of compact JSON,
``cost`` included, even for worst-case arguments and for a dataset with 60,000 parts and thousands of enum
values. Every case runs through the server's tool, which adds the cost block."""
import json

import pytest
from conftest import give_ontology

from mudm_mcp import cost, select, server, tools
from mudm_mcp.catalog_client import CatalogClient

BUDGET = 20_000


def size(result) -> int:
    return len(json.dumps(result, separators=(",", ":"), ensure_ascii=False))


@pytest.fixture
def client(site, tmp_path, monkeypatch):
    give_ontology(site, str(site))
    c = CatalogClient(site, cache_dir=tmp_path / "cache")
    tools.download(c, "demo2d", layers=["cells", "nuclei"])
    tools.download(c, "demo2d", zoom=0)
    tools.download(c, "demo3d", zoom="max")
    monkeypatch.setattr(server, "_client", c)
    return c


CALLS = {
    "search_datasets()": lambda: server.search_datasets(),
    "search_datasets(limit=max)": lambda: server.search_datasets(limit=10**6),
    "search_features(e, limit=max)": lambda: server.search_features("e", limit=10**6),
    "describe_dataset(demo2d)": lambda: server.describe_dataset("demo2d"),
    "describe_dataset(demo3d)": lambda: server.describe_dataset("demo3d"),
    "describe_dataset(big3d)": lambda: server.describe_dataset("big3d"),
    "get_access(demo2d)": lambda: server.get_access("demo2d"),
    "get_access(demo3d)": lambda: server.get_access("demo3d"),
    "get_access(big3d)": lambda: server.get_access("big3d"),
    "download(demo2d)": lambda: server.download("demo2d"),
    "download(big3d) gated": lambda: server.download("big3d", zoom="max"),
    "query SELECT *": lambda: server.query("demo2d", "SELECT * FROM features", max_rows=5000),
    "query 3d SELECT *": lambda: server.query("demo3d", "SELECT * FROM features"),
    "query 3d SELECT * downloaded level": lambda: server.query("demo3d", "SELECT * FROM features", zoom=1,
                                                                 max_rows=5000),
    "query geometry_columns": lambda: server.query("demo3d", "SELECT * FROM features", max_rows=5000,
                                                   geometry_columns=True),
    "get_geometry all": lambda: server.get_geometry("demo3d", max_features=10**6),
    "get_geometry 2d all": lambda: server.get_geometry("demo2d", max_features=10**6),
    "get_geometry save": lambda: server.get_geometry("demo3d", max_features=10**6, save=True),
    "get_lod": lambda: server.get_lod("demo2d"),
    "get_lod where": lambda: server.get_lod("demo3d", where="fa.cell_type LIKE 'KC%'"),
    "get_lod one zoom": lambda: server.get_lod("demo2d", zoom=1),
    "sample_patches default": lambda: server.sample_patches("demo2d"),
    "sample_patches worst": lambda: server.sample_patches("demo2d", n=16, max_features=64, include_coords=True),
    "sample_patches 3d worst": lambda: server.sample_patches("demo3d", n=16, max_features=64, include_coords=True),
    "query_facets SELECT *": lambda: server.query_facets("demo2d", "SELECT * FROM facets", max_rows=5000),
    "query_facets wide": lambda: server.query_facets("demo3d", "SELECT * FROM facets"),
    "query_ontology long": lambda: server.query_ontology("SELECT t.*, repeat('x', 400) AS note FROM ties t, range(5000)",
                                                        max_rows=5000),
    "count_features": lambda: server.count_features("demo2d", bbox_um=[0, 0, 50, 50]),
    "count_features grouped": lambda: server.count_features("demo2d", group_by="cell_type"),
    "count_features 3d grouped": lambda: server.count_features("demo3d", group_by="cell_type"),
}


@pytest.mark.parametrize("name", CALLS)
def test_response_fits_the_budget(name, client):
    out = CALLS[name]()
    assert "cost" in out and size(out) <= BUDGET, name


def test_the_cost_block_fits_its_reserve():
    worst = {"elapsed_s": 99999.99, "bytes_fetched": 10**15, "bytes_estimated": False,
             "sources": ["cache", "remote"]}
    assert size({"cost": worst}) - 2 <= cost.RESERVE_CHARS
    assert select.RESPONSE_BUDGET_CHARS + cost.RESERVE_CHARS == BUDGET


def test_wide_tables_and_many_groups_stay_bounded(tmp_path, site, monkeypatch):
    """Synthetic worst cases the small fixture cannot show: a 400-column facet table and 5,000 tag values."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from conftest import _square, write_2d_leaf

    wide = site / "tiles" / "demo3d" / "facets" / "properties.parquet"
    pq.write_table(pa.table({f"marker_{i:03d}": [float(i)] * 300 for i in range(400)}), wide)
    c = CatalogClient(site, cache_dir=tmp_path / "cache")
    monkeypatch.setattr(server, "_client", c)
    r = server.query_facets("demo3d", "SELECT * FROM facets")
    assert r["n_columns"] == 400 and len(r["schema"]) == 60 and r["truncated"] and size(r) <= BUDGET

    leaf = site / "tiles2d" / "demo2d" / "features.parquet" / "zoom=0" / "cells_part_000.mu.parquet"
    write_2d_leaf(leaf, [(0, 0, i, _square(10 + i, 10), 4, {"cell_type": f"type-{i:05d}-" + "x" * 40})
                         for i in range(5000)])
    r = server.count_features("demo2d", group_by="cell_type")
    assert r["count"] == 5000 and len(r["groups"]) == 50 and "50 largest of 5000" in r["note"]
    assert size(r) <= BUDGET
    assert size(server.query("demo2d", "SELECT * FROM features", max_rows=5000)) <= BUDGET
    assert size(server.sample_patches("demo2d", n=16, max_features=64, include_coords=True)) <= BUDGET


def test_a_wide_table_with_long_column_names_stays_bounded(site, tmp_path, monkeypatch):   # M1
    """480 columns of 100-character names: the column lists are capped by characters, rows keep the shape."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    n = 5
    names = [f"c{k:03d}_" + "x" * 95 for k in range(479)]
    pq.write_table(pa.table({"body_id": pa.array([1000 + i for i in range(1, n + 1)], pa.int64()),
                             **{name: [float(k)] * n for k, name in enumerate(names)}}),
                   site / "tiles" / "demo3d" / "facets" / "properties.parquet")
    monkeypatch.setattr(server, "_client", CatalogClient(site, tmp_path / "cache"))
    results = {
        "query_facets": server.query_facets("demo3d", "SELECT * FROM facets", max_rows=5000),
        "query": server.query("demo3d", "SELECT * FROM features f JOIN facets fa ON f.link = fa.body_id",
                              max_rows=5000),
    }
    for name, r in results.items():
        assert size(r) <= BUDGET, name
        assert r["truncated"] is True and r["columns_omitted"] > 0, name
        assert r["columns_omitted"] + len(r["columns"]) > 400 and "Select fewer columns" in r["note"], name
        assert r["rows"] and all(len(row) == len(r["columns"]) for row in r["rows"]), name
    assert results["query_facets"]["schema_omitted"] > 0


def test_a_result_over_the_limit_is_replaced():
    r = server.bounded(server.with_cost(lambda: {"x": "a" * 30_000}))()
    assert r["status"] == "too_large" and r["chars"] > 30_000 and r["max_chars"] == 20_000
    assert {"elapsed_s", "bytes_fetched", "bytes_estimated", "sources"} <= set(r["cost"])
    assert size(r) < 1_000


def test_a_result_at_the_limit_is_returned():
    overhead = size({"x": ""})
    result = {"x": "a" * (server.MAX_RESPONSE_CHARS - overhead)}
    assert size(result) == server.MAX_RESPONSE_CHARS
    assert server.bounded(lambda: result)() == result


def test_every_registered_tool_is_bounded(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_RESPONSE_CHARS", 300)
    r = server.search_datasets()
    assert r["status"] == "too_large" and r["chars"] > 300 and "cost" in r


def test_a_long_error_is_cut():
    from mcp.server.mcpserver.exceptions import ToolError

    def boom():
        raise ValueError("x" * 50_000)

    with pytest.raises(ToolError) as exc:
        server.tool_errors(boom)()
    assert len(str(exc.value)) <= server.MAX_ERROR_CHARS + 60 and "more characters" in str(exc.value)

    def short():
        raise ValueError("small")

    with pytest.raises(ToolError, match="short: small$"):
        server.tool_errors(short)()

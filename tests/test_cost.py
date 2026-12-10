"""Per-call cost tracker."""
from mudm_mcp import cost


def test_cost_accumulates_and_reports_unknown():
    with cost.track() as c:
        cost.add(100, "remote"); cost.add(0, "cache"); cost.add(50, "remote", estimated=True)
    d = c.as_dict(1.234)
    assert d == {"elapsed_s": 1.23, "bytes_fetched": 150, "bytes_estimated": True, "sources": ["cache", "remote"]}
    with cost.track() as c:
        cost.add(None, "remote")
    assert c.as_dict(0.0)["bytes_fetched"] is None
    cost.add(5, "remote")  # outside track(): no error


def test_fetched_counts_bytes_that_came_over_http():
    assert cost.fetched() == 0
    with cost.track() as k:
        cost.add(100, "remote", http=True); cost.add(70, "remote"); cost.add(50, "remote", estimated=True)
        cost.add(None, "remote")
        k.measured(30)
        assert cost.fetched() == 130
        d = k.as_dict(0.0)
    with cost.track() as k2:
        cost.add(100, "remote"); cost.add(70, "remote"); cost.add(50, "remote", estimated=True)
        cost.add(None, "remote")
        k2.measured(30)
    assert d == k2.as_dict(0.0)


def test_local_catalog_reads_do_not_use_the_budget(site, http_site, tmp_path):
    from mudm_mcp.catalog_client import CatalogClient
    with cost.track():
        CatalogClient(site, tmp_path / "c").fetch("pyramids.json")
        assert cost.fetched() == 0
    with cost.track():
        h = CatalogClient(http_site.url, tmp_path / "h")
        body = h.fetch("pyramids.json")
        assert cost.fetched() == len(body) > 0
        h.fetch("pyramids.json")
        assert cost.fetched() == len(body)

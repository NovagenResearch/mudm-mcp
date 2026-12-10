"""Bytes over HTTP are measured from DuckDB's own request log, not estimated; the log is per call."""
import duckdb
import pytest

from mudm_mcp import cost, facets, select, spatial, tools
from mudm_mcp.catalog_client import CatalogClient

QUERY = ("SELECT count(DISTINCT f.feature_id) FROM features f JOIN facets fa ON f.link = fa.body_id "
         "WHERE fa.cell_type LIKE 'KC%'")

CALLS = {
    "describe": lambda c: tools.describe_dataset(c, "demo3d"),
    "query_facets": lambda c: facets.query_facets(c, "demo3d", "SELECT count(*) FROM facets"),
    "query": lambda c: tools.query(c, "demo3d", QUERY),
    "get_geometry": lambda c: select.get_geometry(c, "demo3d", where="fa.cell_type LIKE 'KC%'"),
    "get_lod": lambda c: tools.get_lod(c, "demo3d"),
    "get_lod_where": lambda c: tools.get_lod(c, "demo3d", where="fa.cell_type LIKE 'KC%'"),
    "sample_patches": lambda c: tools.sample_patches(c, "demo2d", n=1),
    "count_features": lambda c: spatial.count_features(c, "demo2d", bbox_um=[0, 0, 1000, 1000]),
}


def _vocab_search(c):
    from mudm_mcp import vocab
    return vocab.search_features(c, "kc")


try:
    from mudm_mcp import vocab  # noqa: F401
    CALLS["search_features"] = _vocab_search
except ImportError:
    pass


@pytest.mark.parametrize("name", sorted(CALLS))
def test_bytes_are_measured_over_http(http_site, tmp_path, name):
    c = CatalogClient(http_site.url, tmp_path / "cache")
    http_site.reset()
    with cost.track() as k:
        CALLS[name](c)
    d = k.as_dict(0.0)
    assert d["bytes_estimated"] is False
    assert d["bytes_fetched"] == http_site.bytes_sent
    assert d["bytes_fetched"] > 0
    assert "remote" in d["sources"]


def test_a_repeat_call_reports_what_it_fetched(http_site, tmp_path):
    c = CatalogClient(http_site.url, tmp_path / "cache")
    http_site.reset()
    with cost.track() as k1:
        CALLS["query"](c)
    first = k1.as_dict(0.0)
    assert first["bytes_fetched"] == http_site.bytes_sent
    http_site.reset()
    with cost.track() as k2:
        CALLS["query"](c)
    second = k2.as_dict(0.0)
    assert second["bytes_estimated"] is False
    assert second["bytes_fetched"] == http_site.bytes_sent
    assert second["bytes_fetched"] < first["bytes_fetched"]


@pytest.mark.parametrize("name", ["query", "get_geometry"])
def test_the_answers_do_not_change(http_site, site, tmp_path, name):
    over_http = CALLS[name](CatalogClient(http_site.url, tmp_path / "cache_http"))
    on_disk = CALLS[name](CatalogClient(site, tmp_path / "cache_dir"))
    for key in ("rows", "n_selected", "level", "link"):
        assert over_http.get(key) == on_disk.get(key), key
    assert "rows" in over_http or "n_selected" in over_http


def _fallback_cost(http_site, tmp_path, monkeypatch):
    """``(rows, cost dict)`` of the join call with the log refused: what a call reports without measuring."""
    def refuse(con):
        raise duckdb.Error("logging is not available")
    monkeypatch.setattr(cost, "_enable_logging", refuse)
    c = CatalogClient(http_site.url, tmp_path / "cache_fallback")
    with cost.track() as k:
        r = tools.query(c, "demo3d", QUERY)
    monkeypatch.undo()
    return r["rows"], k.as_dict(0.0)


def test_a_refused_log_falls_back_to_estimates(http_site, tmp_path, monkeypatch):
    rows, d = _fallback_cost(http_site, tmp_path, monkeypatch)
    assert rows
    assert d == {"elapsed_s": 0.0, "bytes_fetched": None, "bytes_estimated": True,
                 "sources": ["cache", "remote"]}


def test_a_connection_closed_the_old_way_is_not_counted_as_measured():
    with cost.track() as k:
        con = duckdb.connect()
        assert cost.watch(con) is True
        cost.add(10, "remote", estimated=True)
        d = k.as_dict(0.0)
        con.close()   # not cost.close: its log was never read
    assert d["bytes_fetched"] == 10 and d["bytes_estimated"] is True


def test_a_watched_connection_adds_nothing_without_requests():
    with cost.track() as k:
        con = duckdb.connect()
        cost.watch(con)
        cost.add(7, "remote", estimated=True)
        cost.close(con)
    assert k.as_dict(0.0)["bytes_fetched"] == 0 and k.as_dict(0.0)["bytes_estimated"] is False


def test_watch_outside_a_tracker_does_nothing():
    con = duckdb.connect()
    assert cost.watch(con) is False
    cost.close(con)


def test_local_catalogs_are_unchanged(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    with cost.track() as k:
        tools.query(c, "demo3d", QUERY)
    assert k.as_dict(0.0) == {"elapsed_s": 0.0, "bytes_fetched": None, "bytes_estimated": True,
                              "sources": ["remote"]}


def test_attribute_column_names_are_read_once(http_site, tmp_path):
    c = CatalogClient(http_site.url, tmp_path / "cache")
    spatial.count_features(c, "demo3d")
    http_site.reset()
    spatial.count_features(c, "demo3d")
    assert not [p for p in http_site.paths if "facets/properties.parquet" in p]


def _small_leaf(http_site, size=900_000) -> str:
    """The URL of a one-row-group Parquet file of about ``size`` incompressible bytes under the served root."""
    import os

    import pyarrow as pa
    import pyarrow.parquet as pq
    pq.write_table(pa.table({"blob": pa.array([os.urandom(size)], pa.large_binary())}),
                   http_site.root / "small.parquet", compression="none")
    return f"{http_site.url}/small.parquet"


def _read_footer(url: str) -> None:
    """Open a connection the way the code does, read one footer, close it with ``cost.close``."""
    from mudm_mcp import levels
    con = duckdb.connect()
    try:
        con.execute("INSTALL httpfs; LOAD httpfs")
        levels.prepare_http(con)
        con.execute(f"SELECT footer_size FROM parquet_file_metadata('{url}')").fetchone()
    finally:
        cost.close(con)


def test_a_footer_read_does_not_fetch_a_small_leaf(http_site):
    url = _small_leaf(http_site)
    http_site.reset()
    with cost.track() as k:
        _read_footer(url)
    assert http_site.bytes_sent < 100_000
    assert k.as_dict(0.0)["bytes_fetched"] == http_site.bytes_sent


def test_http_connections_use_the_block_size(http_site, tmp_path):
    from mudm_mcp import levels, sandbox
    c = CatalogClient(http_site.url, tmp_path / "cache")
    level = levels.open_level(c, "demo3d")
    con = levels.connect(level)
    try:
        assert int(con.execute("SELECT current_setting('external_file_cache_remote_max_block_size')")
                   .fetchone()[0]) == levels.REMOTE_BLOCK_BYTES == 65536
    finally:
        con.close()
    con = sandbox.open_views({"t": {"source": level.sources[0]}})
    try:
        assert int(con.execute("SELECT current_setting('external_file_cache_remote_max_block_size')")
                   .fetchone()[0]) == levels.REMOTE_BLOCK_BYTES == 65536
    finally:
        con.close()


def test_header_case_does_not_change_the_measure(http_site, tmp_path):
    http_site.lowercase_headers = True
    c = CatalogClient(http_site.url, tmp_path / "cache")
    http_site.reset()
    with cost.track() as k:
        tools.query(c, "demo3d", QUERY)
    d = k.as_dict(0.0)
    assert d["bytes_estimated"] is False
    assert d["bytes_fetched"] == http_site.bytes_sent > 0


def test_a_response_without_a_length_is_not_called_measured(http_site, tmp_path, monkeypatch):
    rows, expected = _fallback_cost(http_site, tmp_path, monkeypatch)
    http_site.chunked = True
    c = CatalogClient(http_site.url, tmp_path / "cache_chunked")
    with cost.track() as k:
        r = tools.query(c, "demo3d", QUERY)
    assert r["rows"] == rows
    assert k.as_dict(0.0) == expected


def test_measured_bytes_name_the_remote_source(http_site):
    url = _small_leaf(http_site)
    http_site.reset()
    with cost.track() as k:
        _read_footer(url)
    d = k.as_dict(0.0)
    assert d["sources"] == ["remote"]
    assert d["bytes_fetched"] == http_site.bytes_sent > 0


def test_downloads_report_to_the_callers_tracker(http_site, tmp_path):
    c = CatalogClient(http_site.url, tmp_path / "cache")
    with cost.track() as k:
        r = tools.download(c, "demo3d", zoom=0)
    d = k.as_dict(0.0)
    written = sum(p.stat().st_size for p in (tmp_path / "cache").rglob("*.mu.parquet"))
    assert r["bytes"] == written > 0
    assert d["bytes_fetched"] >= written
    assert "remote" in d["sources"]


def _server_over(http_site, tmp_path, monkeypatch, cache):
    from mudm_mcp import server
    monkeypatch.setenv("MUDM_BASE_URL", http_site.url)
    monkeypatch.setenv("MUDM_CACHE_DIR", str(tmp_path / cache))
    monkeypatch.setattr(server, "_client", None)
    return server


def test_a_fetch_refused_after_a_skeleton_read_fits_on_the_next_call(http_site, tmp_path, monkeypatch):
    """The miniature of the live hemibrain case: the geometry fits the limit alone, but not after the
    skeleton read of the same call; what that call fetched is cached, so the next call is not refused."""
    from mudm_mcp import levels
    ids = [1, 3, 5]
    real_gate, seen = levels.gate, []

    def record(est, confirm_large, **kw):
        seen.append((est, cost.fetched()))
        return real_gate(est, confirm_large, **kw)

    monkeypatch.setattr(levels, "gate", record)
    plain = _server_over(http_site, tmp_path, monkeypatch, "cache_plain").get_geometry("demo3d", feature_ids=ids)
    (geometry_estimate, fetched_before_gate), = seen
    assert plain["n_selected"] == 3 and fetched_before_gate > 0
    limit = geometry_estimate + fetched_before_gate // 2
    assert geometry_estimate <= limit and limit - geometry_estimate <= fetched_before_gate / 2   # E fits alone
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", limit)
    server = _server_over(http_site, tmp_path, monkeypatch, "cache_new")
    first = server.get_geometry("demo3d", feature_ids=ids)
    assert first["status"] == "needs_confirmation" and first["est_bytes"] == geometry_estimate
    assert "call again: what was fetched is cached" in first["hint"]
    second = server.get_geometry("demo3d", feature_ids=ids)
    assert second["n_selected"] == plain["n_selected"] and second["cost"]["bytes_estimated"] is False


def test_three_callers_keep_what_they_fetch(http_site, tmp_path, monkeypatch):
    from mudm_mcp import facets, levels, skeleton, vocab
    recorded = []
    real = levels.gate

    def record(est, confirm_large, **kw):
        recorded.append(kw.get("kept", False))
        return real(est, confirm_large, **kw)

    for module in (levels, vocab, facets):
        monkeypatch.setattr(module, "gate", record)
    server = _server_over(http_site, tmp_path, monkeypatch, "cache_kept")

    def only(call):
        recorded.clear()
        call()
        return list(recorded)

    with monkeypatch.context() as m:
        m.setattr(skeleton, "SAMPLE_FOOTERS", 1)   # demo3d zoom 0 has 2 leaves: now sized by sampling (0 divides by 0)
        skeleton_gate = only(lambda: server.get_lod("demo3d", zoom=0))
    index_gate = only(lambda: server.count_features("demo2d", bbox_um=[0, 0, 1000, 1000]))
    vocab_gate = only(lambda: server.search_features("kc"))
    geometry_gate = only(lambda: server.get_geometry("demo3d", feature_ids=[1, 3, 5]))
    table_gate = only(lambda: server.query_facets("demo3d", "SELECT cell_type FROM facets"))
    assert vocab_gate and set(vocab_gate) == {True}   # one gate per dataset with a text table
    assert (skeleton_gate, index_gate, geometry_gate, table_gate) == ([True], [True], [False], [False])

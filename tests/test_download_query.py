"""download (local-first fetch) + query (local DuckDB), against local fixtures (no network)."""
import json
from pathlib import Path

import pyarrow as pa
import pytest
import pyarrow.parquet as pq

from mudm_mcp import tools
from mudm_mcp.catalog_client import CatalogClient


def _client(site, tmp_path):
    return CatalogClient(site, cache_dir=tmp_path / "cache")


def test_download_defaults_2d_cells_full_res(site, tmp_path):
    r = tools.download(_client(site, tmp_path), "demo2d")
    assert r["status"] == "ok" and r["zoom"] == 1 and r["layers"] == ["cells"]
    assert r["n_files"] == 1 and r["n_skipped"] == 0 and "files" not in r
    leaf = Path(r["path"]) / "zoom=1" / "cells_part_000.mu.parquet"
    src = site / "tiles2d/demo2d/features.parquet/zoom=1/cells_part_000.mu.parquet"
    assert leaf.read_bytes() == src.read_bytes() and r["bytes"] == src.stat().st_size
    assert not (Path(r["path"]) / "zoom=1" / "nuclei_part_000.mu.parquet").exists()


def test_download_explicit_layers_and_zoom(site, tmp_path):
    r = tools.download(_client(site, tmp_path), "demo2d", zoom="max", layers=["cells", "nuclei"])
    assert r["n_files"] == 2 and r["zoom"] == 1
    assert tools.download(_client(site, tmp_path), "demo2d", zoom=0)["zoom"] == 0
    assert tools.download(_client(site, tmp_path), "demo2d", zoom="0")["n_skipped"] == 1   # "0" from a JSON client


def test_download_defaults_3d_coarse_via_viewer_descriptor(site, tmp_path):
    r = tools.download(_client(site, tmp_path), "demo3d")      # features only in the viewer descriptor
    assert r["status"] == "ok" and r["zoom"] == 0 and r["layers"] == [] and r["n_files"] == 2
    assert tools.download(_client(site, tmp_path), "demo3d", zoom="max")["zoom"] == 1


def test_download_over_cap_needs_confirmation(site, tmp_path):
    c = _client(site, tmp_path)
    r = tools.download(c, "demo2d", max_bytes=10)
    assert r["status"] == "needs_confirmation" and r["est_bytes"] > 10 and r["n_files"] == 1
    assert "confirm_large=true" in r["hint"] and "available: 0" in r["hint"]
    assert not (tmp_path / "cache" / "demo2d").exists()        # nothing was fetched
    assert tools.download(c, "demo2d", max_bytes=10, confirm_large=True)["status"] == "ok"


def test_download_3d_gate_points_to_query_facets_first(site, tmp_path):
    r = tools.download(_client(site, tmp_path), "demo3d", max_bytes=10)
    assert r["status"] == "needs_confirmation" and r["hint"].index("query_facets") < r["hint"].index("confirm_large")


def test_download_unknown_size_is_gated(site, tmp_path):
    r = tools.download(_client(site, tmp_path), "big3d")       # 12,000 parts whose sizes cannot be read
    assert r["status"] == "needs_confirmation" and r["est_bytes"] is None and r["n_files"] == 12_000
    assert "unknown size" in r["hint"]


def test_download_is_resumable(site, tmp_path):
    c = _client(site, tmp_path)
    first = tools.download(c, "demo2d")
    again = tools.download(c, "demo2d")
    assert again["n_skipped"] == 1 and again["bytes"] == first["bytes"]


def test_download_rejects_unknown_zoom_and_layer(site, tmp_path):
    c = _client(site, tmp_path)
    with pytest.raises(ValueError, match=r"valid zooms: 0, 1"):
        tools.download(c, "demo2d", zoom=7)
    with pytest.raises(ValueError, match=r"valid zooms: 0, 1"):
        tools.download(c, "demo2d", zoom="finest")
    with pytest.raises(ValueError, match=r"available: cells, nuclei"):
        tools.download(c, "demo2d", layers=["transcripts"])


def test_download_without_features_raises(site, tmp_path):
    (site / "datasets" / "big3d" / "tilejson.json").write_text(json.dumps({"tilejson": "3.0.0", "assets": []}))
    with pytest.raises(ValueError, match="no downloadable features.parquet"):
        tools.download(_client(site, tmp_path), "big3d")


def _write_mudm_parquet(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = pa.table({
        "tile_x": pa.array([1, 2], pa.uint16()),
        "feature_id": pa.array([10, 20], pa.uint32()),
        "geom_type": pa.array([3, 1], pa.uint8()),
        "positions": pa.array([b"\x00\x00\x80?", b"\x00\x00"], pa.large_binary()),
        "tags": pa.array([[("layer_type", "cells")], [("layer_type", "transcripts")]],
                         pa.map_(pa.string(), pa.string())),
        "zoom": pa.array([9, 9], pa.int32()),
    })
    pq.write_table(t, path)


def test_query_over_downloaded_parquet(tmp_path):
    c = CatalogClient(tmp_path / "site", cache_dir=tmp_path / "cache")
    _write_mudm_parquet(c.cache_dir / "demo" / "features" / "zoom=9" / "cells_part_000.mu.parquet")
    r = tools.query(c, "demo", "SELECT count(*) AS n, max(zoom) AS z FROM features")
    assert r["rows"][0] == [2, 9] and (r["source"], r["zoom"]) == ("cache", None)
    # tags map stays usable; binary geometry is placeholdered (JSON-safe)
    r2 = tools.query(c, "demo", "SELECT feature_id, positions FROM features ORDER BY feature_id")
    assert r2["rows"][0][0] == 10
    assert str(r2["rows"][0][1]).startswith("<binary")


def test_query_without_download_raises(tmp_path):
    c = CatalogClient(tmp_path / "site", cache_dir=tmp_path / "cache")
    try:
        tools.query(c, "demo", "SELECT 1")
        assert False, "expected FileNotFoundError"
    except FileNotFoundError as e:
        assert "download" in str(e)


def test_query_is_capped_and_sandboxed(site, tmp_path):
    c = _client(site, tmp_path)
    tools.download(c, "demo2d")                                              # zoom 1: pass it explicitly
    r = tools.query(c, "demo2d", "SELECT feature_id FROM features ORDER BY 1", max_rows=2, zoom=1)
    assert r["rows"] == [[1], [2]] and r["truncated"] is True
    assert (r["source"], r["zoom"], r["layer"]) == ("remote", 1, "cells")   # this call typed the attribute table
    assert tools.query(c, "demo2d", "SELECT sum(octet_length(positions)) FROM features", zoom=1)["rows"] == [[160]]
    r = tools.query(c, "demo2d", "SELECT tags['cell_type'] AS t, count(DISTINCT feature_id) FROM features GROUP BY 1 ORDER BY 1;",
                    zoom=1)
    assert r["rows"] == [["A", 2], ["B", 2]] and r["truncated"] is False and r["source"] == "cache"
    with pytest.raises(ValueError, match="single SELECT"):
        tools.query(c, "demo2d", "COPY features TO 'x.csv'", zoom=1)
    with pytest.raises(Exception, match="(?i)permission|disabled"):
        tools.query(c, "demo2d", "SELECT * FROM read_csv('/etc/hosts')", zoom=1)


# ---- query in place (Task 6) ------------------------------------------------------------------------------------

def test_query_in_place_joins_attributes(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")          # nothing downloaded
    r = tools.query(c, "demo3d", "SELECT fa.cell_type, count(DISTINCT f.feature_id) AS n, sum(fa.pre) AS pre "
                                 "FROM features f JOIN facets fa ON f.link = fa.body_id GROUP BY 1 ORDER BY 1")
    assert r["rows"] == [["DN1a", 1, 50], ["KCab-s", 1, 30], ["KCg-m", 2, 30], ["MBON01", 1, 40]]
    assert (r["zoom"], r["source"], r["join_hint"]) == (0, "remote", "features.link = facets.body_id")


def test_query_geometry_columns(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    with pytest.raises(ValueError, match="geometry_columns=True"):
        tools.query(c, "demo3d", "SELECT sum(n_vertices) FROM features", zoom=1)
    r = tools.query(c, "demo3d", "SELECT sum(n_vertices) FROM features", zoom=1, geometry_columns=True)
    assert r["rows"] == [[30]]


def test_query_without_link_or_facets(site, tmp_path):                     # Review Focus 2
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.query(c, "anatomy3d", "SELECT count(*) FROM features")
    assert r["rows"] == [[2]] and r["link"] is None and "no link key" in r["note"]


def test_query_uses_local_copy_when_downloaded(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    tools.download(c, "demo3d", zoom=0)
    sql = "SELECT sum(octet_length(positions)) FROM features"
    r = tools.query(c, "demo3d", sql)                                         # reads the downloaded leaves
    assert r["rows"] == [[180]] and (r["zoom"], r["layer"]) == (0, None)
    assert r["link"]["tag"] == "body_id" and r["join_hint"] == "features.link = facets.body_id"
    assert r["source"] == "remote"                                            # it typed the attribute table
    again = tools.query(c, "demo3d", sql)
    assert again["rows"] == [[180]] and again["source"] == "cache"


# ---- beyond the brief: the rulings of the addendum ---------------------------------------------------------------

def test_in_place_columns_link_type_and_repeat_source(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.query(c, "demo3d", "SELECT * FROM features ORDER BY feature_id LIMIT 1", zoom=1)
    assert r["columns"] == ["feature_id", "tile_x", "tile_y", "tile_d", "geom_type", "tags", "part", "zoom", "link"]
    assert r["rows"][0][-2:] == [1, 1001] and r["link"]["tag"] == "body_id" and r["layer"] is None
    t = tools.query(c, "demo3d", "SELECT typeof(zoom), typeof(link) FROM features LIMIT 1", zoom=1)
    assert t["rows"] == [["INTEGER", "BIGINT"]] and t["source"] == "cache"      # the skeleton is cached now


def test_in_place_2d_join_to_a_long_attribute_table(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.query(c, "demo2d", "SELECT count(*), sum(fa.count) FROM features f JOIN facets fa ON f.link = fa.cell_id")
    assert r["rows"] == [[6, 27]] and (r["zoom"], r["layer"]) == (0, "cells")
    assert r["join_hint"] == "features.link = facets.cell_id"
    assert tools.query(c, "demo2d", "SELECT count(*) FROM expression")["rows"] == [[6]]   # the store's own name


def test_per_row_geometry_columns_do_not_double_count_split_features(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.query(c, "demo3d", "SELECT feature_id, tile_x, n_vertices, n_triangles, n_bytes FROM features "
                                 "WHERE feature_id = 1 ORDER BY tile_x", zoom=1, geometry_columns=True)
    assert r["rows"] == [[1, 0, 3, 1, 48], [1, 1, 3, 1, 48]] and r["source"] == "remote"
    again = tools.query(c, "demo3d", "SELECT sum(n_bytes) FROM features", zoom=1, geometry_columns=True)
    assert again["source"] == "cache" and again["rows"] == [[96 + 4 * (72 + 24)]]
    c2 = tools.query(c, "demo2d", "SELECT feature_id, n_vertices, n_triangles FROM features WHERE feature_id = 3",
                     zoom=1, geometry_columns=True)
    assert c2["rows"] == [[3, 4, 0], [3, 4, 0]]                              # 2D: tile_d is null, the join holds


def test_geometry_columns_on_a_local_copy(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    tools.download(c, "demo3d", zoom=1)
    r = tools.query(c, "demo3d", "SELECT sum(n_vertices), sum(n_triangles), max(link) FROM features",
                    zoom=1, geometry_columns=True)
    assert r["rows"] == [[30, 10, 1005]] and r["source"] == "remote"        # `link` typed the attribute table
    assert not list((tmp_path / "cache" / "demo3d" / "index").glob("*.parquet"))   # from the local buffers
    again = tools.query(c, "demo3d", "SELECT sum(n_vertices), sum(n_triangles), max(link) FROM features",
                        zoom=1, geometry_columns=True)
    assert again["rows"] == [[30, 10, 1005]] and again["source"] == "cache"


def test_query_returns_gates_instead_of_fetching(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.query(c, "big3d", "SELECT count(*) FROM features")              # 12,000 files at zoom 0
    assert r["status"] == "needs_confirmation" and "12,000 files" in r["hint"]
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    real = tools.attribute_views
    monkeypatch.setattr(tools, "attribute_views", lambda *a: pytest.fail("attribute tables read before the gate"))
    r = tools.query(c, "demo3d", "SELECT sum(n_vertices) FROM features", zoom=1, geometry_columns=True)
    assert r["status"] == "needs_confirmation" and "feature index" in r["hint"]
    monkeypatch.setattr(tools, "attribute_views", real)
    ok = tools.query(c, "demo3d", "SELECT sum(n_vertices) FROM features", zoom=1, geometry_columns=True,
                     confirm_large=True)
    assert ok["rows"] == [[30]]


def test_in_place_query_is_sandboxed(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    other = site / "tiles2d" / "demo2d" / "facets" / "expression.parquet"
    for sql in (f"SELECT * FROM read_parquet('{other}')", "SELECT * FROM read_csv('/etc/hosts')"):
        with pytest.raises(Exception, match="(?i)permission|disabled"):
            tools.query(c, "demo3d", sql, zoom=1, geometry_columns=True)
    with pytest.raises(ValueError, match="single SELECT"):
        tools.query(c, "demo3d", "SELECT 1; DROP VIEW features")


def test_unrelated_binder_errors_are_not_rewritten(site, tmp_path):
    import duckdb
    c = CatalogClient(site, tmp_path / "cache")
    with pytest.raises(duckdb.BinderException, match="nope"):          # the error's query excerpt names positions
        tools.query(c, "demo3d", "SELECT nope, 'positions' AS p FROM features")


def test_downloaded_dir_answers_a_zoom_it_holds_in_full_and_names_what_it_lacks(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    mine = tmp_path / "mine"
    tools.download(c, "demo3d", zoom=0, dest=str(mine))
    r = tools.query(c, "demo3d", "SELECT count(*), sum(octet_length(positions)), max(link) FROM features",
                    downloaded_dir=str(mine), zoom=0)
    assert r["rows"] == [[5, 180, 1005]] and r["zoom"] == 0 and r["link"]["tag"] == "body_id"
    whole = tools.query(c, "demo3d", "SELECT count(*), max(zoom) FROM features", downloaded_dir=str(mine))
    assert whole["rows"] == [[5, 0]] and whole["zoom"] is None and whole["source"] == "cache"
    assert "every downloaded leaf" in whole["note"] and "no zoom was given" in whole["note"]
    with pytest.raises(ValueError, match="does not hold every file of zoom 1: 2 of 2 missing"):
        tools.query(c, "demo3d", "SELECT 1", downloaded_dir=str(mine), zoom="max")
    (mine / "zoom=0" / "part_001.mu.parquet").unlink()
    with pytest.raises(ValueError, match=r"zoom 0: 1 of 2 missing \(zoom=0/part_001.mu.parquet\)"):
        tools.query(c, "demo3d", "SELECT count(*) FROM features", downloaded_dir=str(mine), zoom=0)


def test_without_a_zoom_query_reads_the_coarsest_level_whatever_is_downloaded(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    tools.download(c, "demo2d")                                              # fetches zoom 1 only
    sql = "SELECT count(DISTINCT feature_id) FROM features"
    r = tools.query(c, "demo2d", sql)
    assert r["rows"] == [[4]] and (r["zoom"], r["source"]) == (0, "remote") and r["link"] is not None
    for zoom in ("", "coarsest"):                                              # None, "" and "coarsest" agree
        again = tools.query(c, "demo2d", sql, zoom=zoom)
        assert again["rows"] == [[4]] and (again["zoom"], again["source"]) == (0, "cache")   # skeleton cached
    assert tools.query(c, "demo2d", sql, zoom=1)["rows"] == [[4]]             # the download: same features
    with pytest.raises(ValueError, match="zoom 1 is downloaded: pass zoom=1"):
        tools.query(c, "demo2d", "SELECT sum(octet_length(positions)) FROM features")
    tools.download(c, "demo2d", zoom=0)                                     # the coarsest level, now local
    local = tools.query(c, "demo2d", "SELECT count(*), sum(octet_length(positions)) > 0 FROM features")
    assert local["rows"] == [[4, True]] and (local["zoom"], local["source"]) == (0, "cache")
    (tmp_path / "cache" / "demo2d" / "features" / "zoom=0" / "cells_part_000.mu.parquet").unlink()
    with pytest.raises(ValueError, match="zoom 1 is downloaded"):              # a partial level is not a copy
        tools.query(c, "demo2d", "SELECT positions FROM features")


def test_an_explicit_zoom_needs_the_catalog(tmp_path):
    c = CatalogClient(tmp_path / "site", cache_dir=tmp_path / "cache")      # no catalog at all
    _write_mudm_parquet(c.cache_dir / "demo" / "features" / "zoom=9" / "cells_part_000.mu.parquet")
    for zoom in (9, "coarsest"):
        with pytest.raises(ValueError, match="cannot be resolved, because the catalog cannot be read.*without zoom"):
            tools.query(c, "demo", "SELECT count(*) FROM features", zoom=zoom)


def _warm_http_client(site, cache):
    """A client of an unreachable http origin whose catalog JSON is already in its cache, fresh: reading
    catalog JSON costs nothing, and any other remote read would fail."""
    for f in site.rglob("*.json"):
        dest = cache / f.relative_to(site)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(f.read_bytes())
    return CatalogClient("http://catalog.invalid", cache_dir=cache)


def test_source_is_cache_only_when_the_call_read_nothing_remote(site, tmp_path):
    from mudm_mcp import cost
    cache = tmp_path / "cache"
    first = tools.query(CatalogClient(site, cache), "demo3d", "SELECT max(link) FROM features", zoom=1)
    assert first["source"] == "remote"                                     # skeleton built, attribute table typed
    h = _warm_http_client(site, cache)
    for sql in ("SELECT count(*), max(link) FROM features", "SELECT count(*), max(tags['body_id']) FROM features"):
        with cost.track() as spent:
            r = tools.query(h, "demo3d", sql, zoom=1)
        assert r["rows"][0][0] == 6 and r["source"] == "cache" and r["join_hint"] == "features.link = facets.body_id"
        assert (spent.as_dict(0.0)["bytes_fetched"], spent.as_dict(0.0)["sources"]) == (0, ["cache"])
    with cost.track() as spent:
        j = tools.query(h, "demo3d", "SELECT count(*) FROM features f JOIN facets fa ON f.link = fa.body_id", zoom=1)
    assert j["rows"] == [[6]] and j["source"] == "remote"
    assert spent.as_dict(0.0)["bytes_fetched"] is None and "remote" in spent.as_dict(0.0)["sources"]


def test_a_tampered_skeleton_never_yields_another_rows_geometry_numbers(site, tmp_path):
    from mudm_mcp import levels, skeleton
    c = CatalogClient(site, tmp_path / "cache")
    sql = "SELECT feature_id, tile_x, n_vertices, n_bytes FROM features ORDER BY feature_id, tile_x"
    good = tools.query(c, "demo3d", sql, zoom=1, geometry_columns=True)["rows"]
    path = skeleton.skeleton_path(c, levels.open_level(c, "demo3d", zoom=1))
    sk = pq.read_table(path, partitioning=None)
    pq.write_table(sk.take(pa.array(range(sk.num_rows - 1, -1, -1))), path)       # reordered: same numbers
    assert tools.query(c, "demo3d", sql, zoom=1, geometry_columns=True)["rows"] == good
    i = sk.schema.get_field_index("tile_x")
    moved = sk.set_column(i, "tile_x", pa.array([7] + sk["tile_x"].to_pylist()[1:], sk.schema.field(i).type))
    pq.write_table(moved, path)                                                  # one row now names another tile
    rows = tools.query(c, "demo3d", sql, zoom=1, geometry_columns=True)["rows"]
    assert [r for r in rows if r[1] == 7] == [[sk["feature_id"][0].as_py(), 7, None, None]]
    assert all(r in good for r in rows if r[1] != 7)


def test_in_place_link_whose_tag_key_is_camel_case(site, tmp_path):
    for leaf in (site / "tiles" / "demo3d" / "features.parquet" / "zoom=0").glob("*.parquet"):
        t = pq.read_table(leaf, partitioning=None)                           # tag body_id -> bodyId, as hemibrain
        tags = [[("bodyId", v) for _, v in row] for row in t["tags"].to_pylist()]
        i = t.schema.get_field_index("tags")
        pq.write_table(t.set_column(i, "tags", pa.array(tags, t.schema.field(i).type)), leaf)
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.query(c, "demo3d", "SELECT count(*), min(f.link), typeof(min(f.link)) FROM features f "
                                 "JOIN facets fa ON f.link = fa.body_id")
    assert r["rows"] == [[5, 1001, "BIGINT"]] and (r["link"]["tag"], r["link"]["column"]) == ("bodyId", "body_id")
    assert r["join_hint"] == "features.link = facets.body_id"


def test_link_does_not_depend_on_the_sql_text(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.query(c, "demo3d", "SELECT link AS x FROM features ORDER BY x LIMIT 1")        # cold caches
    assert r["rows"] == [[1001]] and r["join_hint"] == "features.link = facets.body_id"
    whole = tools.query(c, "demo3d", "SELECT f FROM features f ORDER BY f.feature_id LIMIT 1")
    assert whole["rows"][0][0]["link"] == 1001 and whole["source"] == "cache"
    assert tools.query(c, "demo3d", "SELECT #9 FROM features ORDER BY 1 LIMIT 1")["rows"] == [[1001]]
    cols = tools.query(c, "demo3d", "SELECT table_name, column_name FROM information_schema.columns "
                                    "WHERE column_name IN ('link', 'body_id') ORDER BY 1")
    assert cols["rows"] == [["facets", "body_id"], ["features", "link"], ["properties", "body_id"]]
    t = tools.query(c, "demo3d", "SELECT count(*) FROM query_table('facets')")
    assert t["rows"] == [[5]] and t["source"] == "remote"


def test_link_is_there_on_the_first_query_after_download(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    tools.download(c, "demo3d", zoom=0)                                      # reads no attribute table
    assert not (tmp_path / "cache" / "demo3d" / "index" / "attributes.json").exists()
    sql = "SELECT * FROM features ORDER BY feature_id LIMIT 1"
    r = tools.query(c, "demo3d", sql)                                         # types it: a network read
    assert r["columns"][-1] == "link" and r["rows"][0][-1] == 1001 and r["source"] == "remote"
    assert r["join_hint"] == "features.link = facets.body_id"
    again = tools.query(c, "demo3d", sql)
    assert again["rows"] == r["rows"] and again["source"] == "cache" and again["join_hint"] == r["join_hint"]


def test_an_unreadable_attribute_table_leaves_features_answering(site, tmp_path):
    import duckdb
    (site / "tiles" / "demo3d" / "facets" / "properties.parquet").unlink()
    c = CatalogClient(site, tmp_path / "cache")
    assert tools.download(c, "demo3d", zoom=0)["status"] == "ok"             # typing it there is best effort
    r = tools.query(c, "demo3d", "SELECT count(*) FROM features")
    assert r["rows"] == [[5]] and r["link"] is None and "could not be read" in r["note"]
    with pytest.raises(duckdb.Error):                                        # SQL that reads it gets the error
        tools.query(c, "demo3d", "SELECT count(*) FROM facets")


def test_rows_equal_in_every_key_column_pair_by_file_order(site, tmp_path):
    from conftest import write_3d_leaf
    from mudm_mcp import index, levels
    leaf = site / "tiles" / "demo3d" / "features.parquet" / "zoom=1" / "part_001.mu.parquet"
    write_3d_leaf(leaf, [(5, [0.0] * 9, {"body_id": "1005", "piece": "a"}, (0, 0, 0), [0, 1, 2]),
                         (5, [0.0] * 18, {"body_id": "1005", "piece": "b"}, (0, 0, 0), [0, 1, 2, 3, 4, 5]),
                         (4, [0.0] * 9, {"body_id": "1004"})])            # two pieces of neuron 5 in one tile
    c = CatalogClient(site, tmp_path / "cache")
    sql = "SELECT tags['piece'], n_vertices, n_triangles FROM features WHERE feature_id = 5 ORDER BY 1"
    in_place = tools.query(c, "demo3d", sql, zoom=1, geometry_columns=True)
    assert in_place["rows"] == [["a", 3, 1], ["b", 6, 2]]
    rows = index.get_row_stats(c, levels.open_level(c, "demo3d", zoom=1)).to_pylist()
    assert [(r["ordinal"], r["n_vertices"]) for r in rows if r["feature_id"] == 5] == [(0, 3), (1, 6)]
    tools.download(c, "demo3d", zoom=1)
    local = tools.query(c, "demo3d", sql, zoom=1, geometry_columns=True)
    assert local["rows"] == in_place["rows"] and local["source"] == "cache"


def test_several_attribute_tables_are_views_under_their_names(site, tmp_path):
    import pyarrow.parquet as pq
    desc = site / "datasets" / "demo2d" / "tilejson.json"
    d = json.loads(desc.read_text())
    markers = site / "tiles2d" / "demo2d" / "facets" / "markers.parquet"
    pq.write_table(pa.table({"cell_id": [1, 2, 3, 4], "cd3": [0.5, 1.5, 2.5, 3.5]}), markers)
    d["assets"].append({"role": "facets", "href": str(markers), "layout": "wide", "key": "cell_id",
                        "columns": ["cell_id", "cd3"]})
    desc.write_text(json.dumps(d))
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.query(c, "demo2d", "SELECT sum(m.cd3) FROM features f JOIN markers m ON f.link = m.cell_id")
    assert r["rows"] == [[8.0]] and r["join_hint"] == "features.link = facets.cell_id"
    assert "`facets` is expression" in r["note"] and "markers" in r["note"]


def test_offline_directory_view_says_what_it_is(tmp_path):
    c = CatalogClient(tmp_path / "site", cache_dir=tmp_path / "cache")      # no catalog at all
    _write_mudm_parquet(c.cache_dir / "demo" / "features" / "zoom=9" / "cells_part_000.mu.parquet")
    r = tools.query(c, "demo", "SELECT count(*) FROM features")
    assert r["rows"] == [[2]] and (r["zoom"], r["source"], r["link"]) == (None, "cache", None)
    assert "catalog cannot be read" in r["note"] and "no link key" in r["note"]
    with pytest.raises(ValueError, match="geometry_columns=True needs"):
        tools.query(c, "demo", "SELECT 1", geometry_columns=True)

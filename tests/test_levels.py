"""Levels of detail: zoom resolution, a level's files (remote or downloaded), footer sizes, the size gate."""
import json

import pyarrow.parquet as pq
import pytest

from mudm_mcp import cost, levels, tools
from mudm_mcp.catalog_client import CatalogClient


def test_resolve_zoom(site):
    feat = CatalogClient(site).features("demo3d")
    assert [levels.resolve_zoom(feat, z) for z in (None, "", "coarsest", 0, "1", "max")] == [0, 0, 0, 0, 1, 1]
    with pytest.raises(ValueError, match="valid zooms: 0, 1"):
        levels.resolve_zoom(feat, 7)


def test_open_level_defaults(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo2d", zoom=1)
    assert (lv.layer, lv.dims, lv.parts, lv.local) == ("cells", 2, ["zoom=1/cells_part_000.mu.parquet"], False)
    assert levels.open_level(c, "demo3d").zoom == 0 and len(levels.open_level(c, "demo3d").parts) == 2


def test_gate():
    assert levels.gate(10, False, what="x", options=[]) is None
    g = levels.gate(600_000_000, False, what="geometry of zoom 0", options=["a coarser level"])
    assert g["status"] == "needs_confirmation" and "600 MB" in g["hint"] and "a coarser level" in g["hint"]
    assert levels.gate(None, False, what="x", options=[])["status"] == "needs_confirmation"
    assert levels.gate(None, True, what="x", options=[]) is None


def test_gate_reads_the_limit_at_call_time(monkeypatch):
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    g = levels.gate(11, False, what="x", options=[])
    assert (g["est_bytes"], g["max_bytes"]) == (11, 10) and "confirm_large=true" in g["hint"]
    assert levels.gate(11, False, what="x", options=[], max_bytes=20) is None


def test_open_level_3d_sources_units_and_layers(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom="max")
    assert (lv.dataset_id, lv.zoom, lv.layer, lv.dims) == ("demo3d", 1, None, 3)
    assert lv.sources == [c.url("tiles/demo3d/features.parquet", p) for p in lv.parts]
    assert lv.units["vertex_unit"] == "nanometre"
    assert levels.open_level(c, "demo2d", zoom=1, layer="nuclei").parts == ["zoom=1/nuclei_part_000.mu.parquet"]
    with pytest.raises(ValueError, match="available: cells, nuclei"):
        levels.open_level(c, "demo2d", zoom=1, layer="spots")


def test_open_level_default_layer_without_cells(site, tmp_path):
    desc = site / "datasets" / "demo2d" / "tilejson.json"
    doc = json.loads(desc.read_text())
    feats = next(a for a in doc["assets"] if a["role"] == "features")
    feats["parts"] = ["zoom=0/nuclei_part_000.mu.parquet", "zoom=1/nuclei_part_000.mu.parquet"]
    desc.write_text(json.dumps(doc))
    c = CatalogClient(site, tmp_path / "cache")
    assert levels.open_level(c, "demo2d", zoom=1).layer == "nuclei"          # the only layer
    feats["parts"].append("zoom=1/spots_part_000.mu.parquet")
    desc.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="pass layer= one of: nuclei, spots"):
        levels.open_level(c, "demo2d", zoom=1)
    lv = levels.open_level(c, "demo2d", zoom=1, layer="spots")   # an explicit layer needs no default
    assert lv.layer == "spots" and lv.declared_total is None


def test_open_level_prefers_the_downloaded_copy(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    tools.download(c, "demo3d", zoom=0)
    lv = levels.open_level(c, "demo3d", zoom=0)
    assert lv.local and lv.sources == [str(tmp_path / "cache" / "demo3d" / "features" / p) for p in lv.parts]
    assert not levels.open_level(c, "demo3d", zoom=1).local


def column_bytes(path, columns, attr="total_compressed_size") -> int:
    """Sum of ``attr`` over the column chunks whose top-level column is in ``columns`` (pyarrow's reading)."""
    md = pq.read_metadata(path)
    return sum(getattr(md.row_group(i).column(j), attr) for i in range(md.num_row_groups)
               for j in range(md.num_columns) if md.row_group(i).column(j).path_in_schema.split(".")[0] in columns)


def _geometry_compressed(path) -> int:
    return column_bytes(path, ("positions", "indices"))


def test_geometry_bytes_from_footers(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    with cost.track() as tracked:
        sizes = levels.geometry_bytes(c, lv)
    assert sizes == {p: _geometry_compressed(s) for p, s in zip(lv.parts, lv.sources)}
    assert all(n > 0 for n in sizes.values())
    d = tracked.as_dict(0.0)
    assert d["sources"] == ["remote"] and d["bytes_fetched"] > 0 and d["bytes_estimated"] is True
    one = "zoom=1/part_001.mu.parquet"
    assert levels.geometry_bytes(c, lv, [one]) == {one: sizes[one]}
    with pytest.raises(ValueError, match="not a file of demo3d zoom 1"):
        levels.geometry_bytes(c, lv, ["zoom=0/part_000.mu.parquet"])
    (site / "tiles" / "demo3d" / "features.parquet" / one).unlink()
    with pytest.raises(ValueError, match="cannot read zoom=1/part_001.mu.parquet"):
        levels.geometry_bytes(c, lv)


@pytest.mark.parametrize("bad", ["../victim", "/abs", "..", "", "a/b", "a\\b", "."])
def test_a_dataset_id_cannot_leave_the_cache(site, tmp_path, bad):
    c = CatalogClient(site, tmp_path / "cache")
    sentinel = tmp_path / "victim" / "index" / "keep.txt"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_text("x")
    with pytest.raises(ValueError):
        levels.index_dir(c, bad, "rev")
    with pytest.raises(ValueError):
        tools._features_root(c, bad, None)
    assert sentinel.is_file()


def test_the_default_zoom_is_the_layers_coarsest(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo2d")
    assert (lv.layer, lv.zoom, lv.finest) == ("cells", 0, 1)
    for z in (None, "", "coarsest", "max"):
        lv = levels.open_level(c, "demo2d", zoom=z, layer="nuclei")
        assert (lv.zoom, lv.finest) == (1, 1)


def test_a_zoom_without_the_layer_says_where_the_layer_is(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    with pytest.raises(ValueError, match=r"nuclei.*zooms: 1"):
        levels.open_level(c, "demo2d", zoom=0, layer="nuclei")


def test_an_unknown_layer_lists_the_layers(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    with pytest.raises(ValueError) as exc:
        levels.open_level(c, "demo2d", layer="nope")
    assert "cells" in str(exc.value) and "nuclei" in str(exc.value)


def test_layer_zooms(site):
    c = CatalogClient(site)
    assert levels.layer_zooms(c.features("demo2d")) == {"cells": [0, 1], "nuclei": [1]}
    assert levels.layer_zooms(c.features("demo3d")) == {None: [0, 1]}


def test_gate_inside_a_budget_counts_what_the_call_was_let_fetch(monkeypatch):
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 100)
    assert levels.gate(60, False, what="x", options=[]) is None
    assert levels.gate(60, False, what="x", options=[]) is None          # outside a budget nothing is counted
    with levels.budget():
        assert levels.gate(60, False, what="a", options=[], kept=True) is None
        g = levels.gate(60, False, what="the next fetch", options=["a coarser level"])
        assert (g["status"], g["max_bytes"], g["remaining_bytes"], g["est_bytes"]) == ("needs_confirmation", 100, 40, 60)
        assert "already fetched about 0 MB of its 0 MB limit" in g["hint"]
        assert "call again: what was fetched is cached" in g["hint"] and "confirm_large=true" in g["hint"]
        assert levels.gate(30, False, what="x", options=[]) is None
        assert levels.gate(30, False, what="x", options=[], max_bytes=200)["remaining_bytes"] == 10
        assert levels.gate(60, True, what="x", options=[]) is None       # confirmed: as before
        assert levels.gate(5, False, what="x", options=[], max_bytes=3)["max_bytes"] == 3
    with levels.budget():
        assert levels.gate(100, False, what="x", options=[]) is None     # a new budget starts empty
    assert "call again" not in levels.gate(200, False, what="x", options=[])["hint"]


def test_gate_offers_to_call_again_only_when_a_fresh_call_would_pass(monkeypatch):   # M8
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 100)
    with levels.budget():
        assert levels.gate(60, False, what="a", options=[], kept=True) is None
        fits = levels.gate(60, False, what="the next fetch", options=[])
        assert "already fetched" in fits["hint"] and "call again" in fits["hint"]
        too_big = levels.gate(150, False, what="the next fetch", options=["a coarser level"])
        assert "already fetched" not in too_big["hint"] and "call again" not in too_big["hint"]
        assert "(limit 0 MB)" in too_big["hint"] and "confirm_large=true" in too_big["hint"]
        assert (too_big["max_bytes"], too_big["remaining_bytes"]) == (100, 40)


M = 1_000_000


def test_the_budget_counts_what_the_call_has_fetched():
    with cost.track() as k, levels.budget():
        assert levels.gate(200 * M, False, what="x", options=[]) is None
        k.measured(450 * M)
        g = levels.gate(100 * M, False, what="x", options=[])
        assert g["remaining_bytes"] == 50 * M
        assert "already fetched about 450 MB of its 500 MB limit" in g["hint"]


def test_an_estimate_still_counts_when_less_was_fetched():
    with cost.track() as k, levels.budget():
        assert levels.gate(400 * M, False, what="x", options=[]) is None
        k.measured(10 * M)
        assert levels.gate(200 * M, False, what="x", options=[])["remaining_bytes"] == 100 * M


def test_a_fetch_let_through_adds_to_what_was_fetched():
    with cost.track() as k, levels.budget():
        k.measured(100 * M)
        assert levels.gate(300 * M, False, what="x", options=[]) is None
        assert levels.gate(150 * M, False, what="x", options=[])["remaining_bytes"] == 100 * M
        assert levels.gate(100 * M, False, what="x", options=[]) is None


def test_unestimated_reads_alone_can_use_the_budget():
    with cost.track() as k, levels.budget():
        k.measured(499 * M)
        g = levels.gate(2 * M, False, what="x", options=[])
        assert g["remaining_bytes"] == 1 * M
        assert "already fetched about 499 MB" in g["hint"] and "call again" in g["hint"]


def _hint(first, then):
    """The hint of the refused 300 MB fetch after the (size, kept) fetches in ``first`` were let through."""
    with cost.track(), levels.budget():
        for size, kept in first:
            assert levels.gate(size * M, False, what="x", options=[], kept=kept) is None
        return levels.gate(then * M, False, what="x", options=[])["hint"]


def test_call_again_is_offered_only_when_a_repeat_would_fit():
    assert "call again: what was fetched is cached" in _hint([(300, True)], 300)
    h = _hint([(300, False)], 300)
    assert "already fetched about 300 MB" in h and "call again" not in h
    assert "call again" not in _hint([(100, True), (250, False)], 300)
    assert "call again" in _hint([(100, True), (150, False)], 300)


def test_outside_a_budget_nothing_changes():
    with cost.track() as k:
        k.measured(499 * M)
        g = levels.gate(600 * M, False, what="x", options=[])
        assert g["remaining_bytes"] == 500 * M and "already fetched" not in g["hint"]
        assert levels.gate(400 * M, False, what="x", options=[]) is None


def test_an_unknown_layer_of_an_unnamed_layer_dataset_says_so(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    with pytest.raises(ValueError) as exc:
        levels.open_level(c, "demo3d", layer="nope")
    assert str(exc.value) == ("layer 'nope' not found in demo3d: the dataset has one unnamed layer; "
                              "omit layer")

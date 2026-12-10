"""The cheap-column skeleton of a level: one scan of ids, tags, tiles and file names, cached locally."""
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mudm_mcp import cost, levels, skeleton, tools
from mudm_mcp.catalog_client import CatalogClient


def _footer_and_cheap(path) -> int:
    """pyarrow's reading of what a skeleton scan fetches from one leaf: its footer plus the cheap columns."""
    md = pq.read_metadata(path)
    chunks = [md.row_group(i).column(j) for i in range(md.num_row_groups) for j in range(md.num_columns)]
    return md.serialized_size + sum(ch.total_compressed_size for ch in chunks
                                    if ch.path_in_schema.split(".")[0] in levels.CHEAP_COLUMNS)


def test_skeleton_rows_and_cache(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    sk = skeleton.load_skeleton(c, lv)
    assert sk.num_rows == 6 and sorted(set(sk["feature_id"].to_pylist())) == [1, 2, 3, 4, 5]
    assert set(sk["part"].to_pylist()) == {"zoom=1/part_000.mu.parquet", "zoom=1/part_001.mu.parquet"}
    assert "positions" not in sk.column_names and skeleton.skeleton_path(c, lv).is_file()
    assert skeleton.load_skeleton(c, lv).equals(sk)


def test_skeleton_refuses_a_level_with_too_many_files(site, tmp_path):     # Review Focus 1
    c = CatalogClient(site, tmp_path / "cache")
    r = skeleton.load_skeleton(c, levels.open_level(c, "big3d", zoom=0))   # 12,000 parts, none exist
    assert r["status"] == "needs_confirmation" and "12,000 files" in r["hint"]


def test_skeleton_schema_2d(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo2d", zoom=1)
    sk = skeleton.load_skeleton(c, lv)
    assert sk.column_names == ["feature_id", "tile_x", "tile_y", "tile_d", "geom_type", "tags", "part"]
    assert [str(t) for t in sk.schema.types[:5]] == ["uint32", "uint16", "uint16", "uint16", "uint8"]
    assert pa.types.is_map(sk.schema.field("tags").type) and sk.schema.field("part").type == pa.string()
    assert sk["tile_d"].null_count == sk.num_rows == 5
    assert set(sk["part"].to_pylist()) == {"zoom=1/cells_part_000.mu.parquet"}
    assert dict(sk["tags"][0].as_py())["layer_type"] == "cells"
    assert skeleton.skeleton_path(c, lv).name == "skeleton_z1_cells.parquet"
    assert skeleton.skeleton_path(c, levels.open_level(c, "demo3d")) == \
        tmp_path / "cache" / "demo3d" / "index" / c.revision("demo3d") / "skeleton_z0.parquet"


def test_skeleton_reports_cost(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    with cost.track() as first:
        skeleton.load_skeleton(c, lv)
    d = first.as_dict(0.0)
    assert d["sources"] == ["remote"] and d["bytes_fetched"] > 0 and d["bytes_estimated"] is True
    with cost.track() as again:
        skeleton.load_skeleton(c, lv)
    assert again.as_dict(0.0)["sources"] == ["cache"] and again.as_dict(0.0)["bytes_fetched"] == 0


def test_an_unreadable_part_fails_naming_it_and_caches_nothing(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    (site / "tiles" / "demo3d" / "features.parquet" / "zoom=1" / "part_001.mu.parquet").unlink()
    lv = levels.open_level(c, "demo3d", zoom=1)
    with pytest.raises(ValueError, match="zoom=1/part_001.mu.parquet"):
        skeleton.load_skeleton(c, lv)
    index_dir = skeleton.skeleton_path(c, lv).parent
    assert not index_dir.exists() or not any(index_dir.iterdir())
    with pytest.raises(ValueError, match="zoom=0/part_00000.mu.parquet"):       # confirmed, but no files
        skeleton.load_skeleton(c, levels.open_level(c, "big3d", zoom=0), confirm_large=True)


def test_too_many_files_names_a_coarser_level(site, tmp_path, monkeypatch):
    viewer = site / "tiles" / "demo3d" / "tilejson.json"
    doc = json.loads(viewer.read_text())
    feats = next(a for a in doc["assets"] if a["role"] == "features")
    feats["parts"] = [p for p in feats["parts"] if p != "zoom=0/part_001.mu.parquet"]
    viewer.write_text(json.dumps(doc))
    monkeypatch.setattr(levels, "MAX_SCAN_FILES", 1)
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    r = skeleton.load_skeleton(c, lv)
    assert r["status"] == "needs_confirmation" and r["est_bytes"] is None
    assert "2 files" in r["hint"] and "zoom 0 (1 file)" in r["hint"] and "confirm_large=true" in r["hint"]
    assert skeleton.load_skeleton(c, lv, confirm_large=True).num_rows == 6


def test_a_remote_build_is_gated_on_sampled_footers(site, tmp_path, monkeypatch):   # fix round 1, finding 1
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    monkeypatch.setattr(skeleton, "SAMPLE_FOOTERS", 1)       # sample 1 of the 2 leaves
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    with cost.track() as tracked:
        r = skeleton.load_skeleton(c, lv)
    first = _footer_and_cheap(lv.sources[0])
    assert r["status"] == "needs_confirmation" and (r["est_bytes"], r["max_bytes"]) == (2 * first, 10)
    assert "zoom 1 of demo3d (2 files" in r["hint"] and "confirm_large=true" in r["hint"]
    d = tracked.as_dict(0.0)      # the sampled footer, plus catalog JSON (a local-directory origin is "remote")
    assert d["sources"] == ["remote"] and d["bytes_estimated"] is True and d["bytes_fetched"] >= first
    index_dir = skeleton.skeleton_path(c, lv).parent
    assert not index_dir.exists() or not any(index_dir.iterdir())        # nothing scanned, nothing cached
    assert skeleton.load_skeleton(c, lv, confirm_large=True).num_rows == 6


def test_the_size_gate_passes_small_estimates_and_names_coarser_levels(site, tmp_path, monkeypatch):
    viewer = site / "tiles" / "demo3d" / "tilejson.json"
    doc = json.loads(viewer.read_text())
    feats = next(a for a in doc["assets"] if a["role"] == "features")
    feats["parts"] = [p for p in feats["parts"] if p != "zoom=0/part_001.mu.parquet"]
    viewer.write_text(json.dumps(doc))
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    monkeypatch.setattr(skeleton, "SAMPLE_FOOTERS", 1)
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    r = skeleton.load_skeleton(c, lv)
    assert "a coarser level with fewer files: zoom 0 (1 file)" in r["hint"]
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10**9)
    assert skeleton.load_skeleton(c, lv).num_rows == 6


def test_a_downloaded_level_is_not_size_gated(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    tools.download(c, "demo3d", zoom=1)
    lv = levels.open_level(c, "demo3d", zoom=1)
    monkeypatch.setattr(skeleton, "SAMPLE_FOOTERS", 1)
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    with cost.track() as tracked:
        assert lv.local and skeleton.load_skeleton(c, lv).num_rows == 6
    assert tracked.as_dict(0.0)["sources"] == ["cache"] and tracked.as_dict(0.0)["bytes_fetched"] == 0


def test_the_build_caches_footer_stats_for_geometry_bytes(site, tmp_path, monkeypatch):   # requirement 3
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    assert levels.footer_table(c, lv) is None
    sizes = levels.geometry_bytes(c, lv)                       # no footer file yet: read from the leaves
    skeleton.load_skeleton(c, lv)
    ft = levels.footer_table(c, lv)
    assert levels.footers_path(c, lv) == tmp_path / "cache" / "demo3d" / "index" / c.revision("demo3d") / "footers_z1.parquet"
    assert ft.column_names == list(levels.FOOTER_COLUMNS) and ft["part"].to_pylist() == lv.parts
    assert ft["n_rows"].to_pylist() == [4, 2]
    for row, src in zip(ft.to_pylist(), lv.sources):
        md = pq.read_metadata(src)
        chunks = [md.row_group(i).column(j) for i in range(md.num_row_groups) for j in range(md.num_columns)]
        by = {k: [ch for ch in chunks if ch.path_in_schema == k] for k in ("positions", "indices")}
        assert row["footer_bytes"] + row["cheap_bytes"] == _footer_and_cheap(src)
        assert row["positions_bytes"] == sum(ch.total_compressed_size for ch in by["positions"])
        assert row["positions_uncompressed_bytes"] == sum(ch.total_uncompressed_size for ch in by["positions"])
        assert row["indices_uncompressed_bytes"] == sum(ch.total_uncompressed_size for ch in by["indices"])

    def no_footer_reads(con, level, parts):
        raise AssertionError(f"footers read again: {parts}")
    monkeypatch.setattr(levels, "read_footers", no_footer_reads)
    with cost.track() as tracked:
        assert levels.geometry_bytes(c, lv) == sizes
    assert tracked.as_dict(0.0)["sources"] == ["cache"] and tracked.as_dict(0.0)["bytes_fetched"] == 0


def test_geometry_bytes_reads_only_the_parts_the_footer_file_lacks(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    lv = levels.open_level(c, "demo3d", zoom=1)
    skeleton.load_skeleton(c, lv)
    full = levels.geometry_bytes(c, lv)
    levels.write_atomic(levels.footer_table(c, lv).slice(0, 1), levels.footers_path(c, lv))   # drop part_001
    real, asked = levels.read_footers, []
    monkeypatch.setattr(levels, "read_footers",
                        lambda con, level, parts: asked.append(parts) or real(con, level, parts))
    assert levels.geometry_bytes(c, lv) == full and asked == [["zoom=1/part_001.mu.parquet"]]

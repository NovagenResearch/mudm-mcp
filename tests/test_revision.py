"""Caches follow the catalog revision: derived tables under index/<revision>/, downloaded zooms stamped."""
import json
import re

import pytest

from mudm_mcp import levels, skeleton, tools
from mudm_mcp.catalog_client import CatalogClient


def _declare(site, dataset_id, revision):
    path = site / "datasets" / dataset_id / "tilejson.json"
    doc = json.loads(path.read_text())
    doc["mudm:revision"] = revision
    path.write_text(json.dumps(doc))


def _root(tmp_path, dataset_id="demo3d"):
    return tmp_path / "cache" / dataset_id / "features"


def test_revision_is_a_stable_digest(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    first = c.revision("demo3d")
    assert re.fullmatch(r"[0-9a-f]{12}", first) and c.revision("demo3d") == first
    assert first != c.revision("demo2d")
    path = site / "datasets" / "demo3d" / "tilejson.json"
    doc = json.loads(path.read_text())
    doc["unrelated"] = 1
    path.write_text(json.dumps(doc))
    assert c.revision("demo3d") != first


def test_a_declared_revision_wins(site, tmp_path):
    _declare(site, "demo3d", "2026-12 r1/a")
    c = CatalogClient(site, tmp_path / "cache")
    assert c.revision("demo3d") == "2026-12_r1_a"
    assert c.revision("demo3d", {"mudm:revision": "x" * 60}) == "x" * 40
    assert re.fullmatch(r"[0-9a-f]{12}", c.revision("demo3d", {"mudm:revision": ".."}))   # never a path part


def test_derived_tables_live_under_the_revision(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    path = skeleton.skeleton_path(c, levels.open_level(c, "demo3d"))
    skeleton.load_skeleton(c, levels.open_level(c, "demo3d"))
    assert path.is_file() and path.parent.name == c.revision("demo3d") and path.parent.parent.name == "index"


def test_a_new_revision_rebuilds_and_removes_the_old_tables(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    old = skeleton.skeleton_path(c, levels.open_level(c, "demo3d"))
    skeleton.load_skeleton(c, levels.open_level(c, "demo3d"))
    flat = tmp_path / "cache" / "demo3d" / "index" / "skeleton_z0.parquet"    # a file of an earlier version
    flat.write_bytes(b"x")
    assert old.is_file()
    _declare(site, "demo3d", "r2")
    lv = levels.open_level(c, "demo3d")
    skeleton.load_skeleton(c, lv)
    new = skeleton.skeleton_path(c, lv)
    assert new.parent.name == "r2" and new.parent.parent.name == "index" and new.is_file()
    assert not old.exists() and not flat.exists()
    assert [p.name for p in (tmp_path / "cache" / "demo3d" / "index").iterdir()] == ["r2"]


def test_download_stamps_the_zoom(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = tools.download(c, "demo3d", zoom=0)
    assert levels.zoom_stamp(_root(tmp_path), 0).read_text().split("\n")[:2] == [c.revision("demo3d"), "demo3d"]
    assert r["n_stale_removed"] == 0 and levels.open_level(c, "demo3d", 0).local is True


def _stale_zoom0(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    tools.download(c, "demo3d", zoom=0)
    before = tools.query(c, "demo3d", "SELECT count(*) FROM features", zoom=0)["rows"]
    _declare(site, "demo3d", "r2")
    return c, before


def test_a_stale_download_is_not_used(site, tmp_path):
    c, before = _stale_zoom0(site, tmp_path)
    lv = levels.open_level(c, "demo3d", 0)
    assert lv.local is False and all((_root(tmp_path) / p).is_file() for p in lv.parts)
    assert tools.query(c, "demo3d", "SELECT count(*) FROM features", zoom=0)["rows"] == before
    assert tools._downloaded_zooms(c, "demo3d", None) == []


def test_download_replaces_a_stale_zoom(site, tmp_path):
    c, _ = _stale_zoom0(site, tmp_path)
    n = len(levels.open_level(c, "demo3d", 0).parts)
    r = tools.download(c, "demo3d", zoom=0)
    assert r["n_skipped"] == 0 and r["n_stale_removed"] == n
    assert levels.zoom_stamp(_root(tmp_path), 0).read_text().split("\n")[0] == "r2"
    assert levels.open_level(c, "demo3d", 0).local is True


def test_a_refused_download_removes_nothing(site, tmp_path):
    c, _ = _stale_zoom0(site, tmp_path)
    r = tools.download(c, "demo3d", zoom=0, max_bytes=1)
    assert r["status"] == "needs_confirmation"
    assert len(list((_root(tmp_path) / "zoom=0").glob("*.mu.parquet"))) == 2
    assert levels.zoom_stamp(_root(tmp_path), 0).read_text().split("\n")[0] != "r2"


def test_an_unstamped_download_is_adopted(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    tools.download(c, "demo3d", zoom=0)
    stamp = levels.zoom_stamp(_root(tmp_path), 0)
    stamp.unlink()
    assert levels.open_level(c, "demo3d", 0).local is True
    assert stamp.read_text().split("\n")[0] == c.revision("demo3d")
    again = tools.download(c, "demo3d", zoom=0)
    assert again["n_skipped"] == again["n_files"] and again["n_stale_removed"] == 0


def test_an_empty_stamp_counts_as_absent(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    tools.download(c, "demo3d", zoom=0)
    levels.zoom_stamp(_root(tmp_path), 0).write_text("")
    assert levels.open_level(c, "demo3d", 0).local is True
    assert levels.zoom_stamp(_root(tmp_path), 0).read_text().split("\n")[0] == c.revision("demo3d")


def test_a_stale_copy_under_downloaded_dir_is_read_in_place(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    dest = tmp_path / "mine"
    tools.download(c, "demo3d", zoom=0, dest=str(dest))
    sql = "SELECT count(*) FROM features"
    before = tools.query(c, "demo3d", sql, zoom=0, downloaded_dir=str(dest))
    assert "note" not in before
    _declare(site, "demo3d", "r2")
    r = tools.query(c, "demo3d", sql, zoom=0, downloaded_dir=str(dest))
    assert r["rows"] == before["rows"] and "another revision" in r["note"]
    assert len(list((dest / "zoom=0").glob("*.mu.parquet"))) == 2


def test_an_interrupted_download_is_not_adopted_by_a_later_revision(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    real = CatalogClient.download_file

    def flaky(self, rel_parts, out_path):
        if "part_001" in str(out_path):
            raise OSError("connection lost")
        return real(self, rel_parts, out_path)

    monkeypatch.setattr(CatalogClient, "download_file", flaky)
    with pytest.raises(OSError):
        tools.download(c, "demo3d", zoom=0)
    monkeypatch.setattr(CatalogClient, "download_file", real)
    _declare(site, "demo3d", "r2")
    r = tools.download(c, "demo3d", zoom=0)
    assert (r["n_stale_removed"], r["n_skipped"]) == (1, 0)


def test_the_catalog_s_own_leaves_are_never_stamped_or_removed(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    leaves = site / "tiles" / "demo3d" / "features.parquet"
    sql = "SELECT count(*) FROM features"
    r = tools.query(c, "demo3d", sql, zoom=0, downloaded_dir=str(leaves))
    assert "note" not in r and not list(leaves.rglob(".revision"))
    _declare(site, "demo3d", "r2")
    assert "note" not in tools.query(c, "demo3d", sql, zoom=0, downloaded_dir=str(leaves))
    d = tools.download(c, "demo3d", zoom=0, dest=str(leaves))
    assert d["n_stale_removed"] == 0 and d["n_skipped"] == d["n_files"]
    assert len(list((leaves / "zoom=0").glob("*.mu.parquet"))) == 2 and not list(leaves.rglob(".revision"))


def test_a_stale_chosen_dest_is_refused_and_left_alone(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    dest = tmp_path / "mine"
    tools.download(c, "demo3d", zoom=0, dest=str(dest))
    files = sorted(p.name for p in (dest / "zoom=0").iterdir())
    _declare(site, "demo3d", "r2")
    with pytest.raises(ValueError, match="another revision") as exc:
        tools.download(c, "demo3d", zoom=0, dest=str(dest))
    assert str(dest) in str(exc.value) and "zoom 0" in str(exc.value) and "nothing was removed" in str(exc.value)
    assert sorted(p.name for p in (dest / "zoom=0").iterdir()) == files


def test_a_dest_holding_another_dataset_is_refused_and_left_alone(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    dest = tmp_path / "mine"
    tools.download(c, "demo3d", zoom=0, dest=str(dest))
    files = sorted(p.name for p in (dest / "zoom=0").iterdir())
    with pytest.raises(ValueError, match="another dataset") as exc:
        tools.download(c, "anatomy3d", zoom=0, dest=str(dest))
    assert str(dest) in str(exc.value)
    assert sorted(p.name for p in (dest / "zoom=0").iterdir()) == files
    assert levels.open_level(c, "demo3d", 0).local is False   # the default cache holds nothing

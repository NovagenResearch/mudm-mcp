"""query_ontology: SQL over the tables of the current ontology edition, on a small edition in the fixture catalog."""
import json
import re

import duckdb
import pytest
from conftest import give_ontology

from mudm_mcp import cost, levels, tools
from mudm_mcp.catalog_client import CatalogClient
from mudm_mcp.ontology import edition, query_ontology

NEURONS = ("SELECT entry, subject_label FROM ties WHERE object_id = 'CL:1' OR object_id IN "
           "(SELECT term FROM ancestors WHERE ancestor = 'CL:1' AND path = 'is_a') ORDER BY ALL")


def change_index(root, change) -> None:
    path = root / "ontologies" / "index.json"
    index = json.loads(path.read_text())
    change(index)
    path.write_text(json.dumps(index))


def table(root, name):
    return root / "ontologies" / "0.1-machine" / f"{name}.parquet"


@pytest.fixture
def client(site):
    give_ontology(site, str(site))
    return CatalogClient(site)


def test_a_question_takes_the_terms_below(client, site):
    r = query_ontology(client, NEURONS)
    assert r["rows"] == [["demo2d", "N"], ["demo3d", "KCg-m"]]
    assert r["ontology"] == {"edition": "0.1-machine", "state": "machine-derived", "rows": 3, "reviewed_rows": 0,
                             "note": "No row is never a no.",
                             "readme": f"{site}/ontologies/0.1-machine/README.md"}


def test_an_index_without_the_counts_says_not_known(client, site):
    """Another catalog may not count its rows: that is "not known" (None), never 0 reviewed."""
    change_index(site, lambda index: (index.pop("rows"), index.pop("reviewed_rows")))
    about = query_ontology(client, NEURONS)["ontology"]
    assert about["rows"] is None and about["reviewed_rows"] is None


def test_a_cut_result_keeps_both_notes(client):
    r = query_ontology(client, "SELECT * FROM ties", max_rows=1)
    assert r["truncated"] is True
    assert "More than 1" in r["note"]
    assert r["ontology"]["note"] == "No row is never a no."


def test_a_catalog_without_an_index(site):
    r = query_ontology(CatalogClient(site), NEURONS)
    assert r["status"] == "no_edition"
    assert r["ontology"] == {"edition": None, "state": None, "rows": None, "reviewed_rows": None,
                             "note": "This catalog has no ontology tables.", "readme": None}


def test_no_current_edition(site):
    """After a withdrawal the index says why; nothing is read, not even a table it still lists."""
    note = "There is no current edition. 0.1-machine was withdrawn: a licence."
    give_ontology(site, "https://elsewhere.example", edition=None, state=None, rows=None, reviewed_rows=None,
                  readme=None, note=note)
    r = query_ontology(CatalogClient(site), NEURONS)
    assert r == {"status": "no_edition",
                 "ontology": {"edition": None, "state": None, "rows": None, "reviewed_rows": None, "note": note,
                              "readme": None}}


@pytest.mark.parametrize("href", ["https://elsewhere.example/ties.parquet", "../ties.parquet", "/etc/ties.parquet", ""])
def test_a_table_outside_the_catalog_is_refused(client, site, href):
    change_index(site, lambda index: index["tables"]["ties"].update(href=href))
    with pytest.raises(ValueError, match="outside this catalog: 'ties'"):
        query_ontology(client, NEURONS)


@pytest.mark.parametrize("text", [
    "[]", "<html>", '{"edition": "x"}', '{"edition": "x", "tables": []}', '{"edition": "x", "tables": {}}',
    '{"edition": "x", "tables": {"ties": {}, "TIES": {}}}'])
def test_a_broken_index_is_named(client, site, text):
    (site / "ontologies" / "index.json").write_text(text)
    with pytest.raises(ValueError, match="index of this catalog cannot be read"):
        query_ontology(client, NEURONS)


def test_an_index_out_of_reach_is_named(tmp_path):
    with pytest.raises(ValueError, match="could not be fetched"):
        query_ontology(CatalogClient("http://127.0.0.1:9", tmp_path / "empty"), NEURONS)


def test_the_size_comes_from_the_index(client, site):
    change_index(site, lambda index: index["tables"]["ties"].update(bytes=12345))
    assert edition(client)["tables"]["ties"]["bytes"] == 12345


@pytest.mark.parametrize("size", [None, "12", -1, True])
def test_a_size_that_is_no_number_is_asked_of_the_file(client, site, size):
    change_index(site, lambda index: index["tables"]["ties"].update(bytes=size))
    assert edition(client)["tables"]["ties"]["bytes"] == table(site, "ties").stat().st_size


def test_a_third_table_is_a_view(client, site):
    """A later edition may bring another table; its name may even be an SQL keyword."""
    change_index(site, lambda index: index["tables"].update(order=index["tables"]["ancestors"]))
    assert query_ontology(client, 'SELECT count(*) FROM "order"')["rows"] == [[1]]
    with pytest.raises(ValueError, match=r"ties\(entry.*ancestors\(term.*order\(term"):
        query_ontology(client, "SELECT nope FROM ties")


def test_the_sandbox_holds(client, site):
    other = site / "tiles" / "demo3d" / "facets" / "properties.parquet"
    assert other.is_file()
    with pytest.raises(duckdb.Error, match="Permission|disabled"):
        query_ontology(client, f"SELECT * FROM read_parquet('{other}')")
    with pytest.raises(ValueError, match="single SELECT"):
        query_ontology(client, "SELECT 1; SELECT 2")


def test_an_unknown_column_names_the_views(client):
    with pytest.raises(ValueError, match=re.escape("Views and columns: ties(entry, file, field")):
        query_ontology(client, "SELECT nope FROM ties")


def test_the_size_limit_counts_the_tables_read(client, site, monkeypatch):
    small = table(site, "ancestors").stat().st_size
    assert table(site, "ties").stat().st_size > small
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", small)
    assert query_ontology(client, "SELECT count(*) FROM ancestors")["rows"] == [[1]]
    for sql in ("SELECT count(*) FROM TIES", "WITH t AS (SELECT * FROM ties) SELECT count(*) FROM t",
                f"SELECT count(*) FROM '{table(site, 'ties')}'"):
        assert query_ontology(client, sql)["status"] == "needs_confirmation", sql
        assert query_ontology(client, sql, confirm_large=True)["rows"] == [[3]], sql


def test_bytes_are_measured_over_http(http_site, tmp_path):
    give_ontology(http_site.root, http_site.url)
    http_site.reset()
    with cost.track() as tracker, levels.budget():
        r = query_ontology(CatalogClient(http_site.url, tmp_path / "cache"), NEURONS)
    assert len(r["rows"]) == 2
    spent = tracker.as_dict(0.0)
    assert spent["bytes_estimated"] is False
    assert spent["bytes_fetched"] == http_site.bytes_sent > 0


def test_a_deleted_edition_is_explained(http_site, tmp_path):
    """The index is kept for a day, so it can name an edition whose files are gone."""
    give_ontology(http_site.root, http_site.url)
    client = CatalogClient(http_site.url, tmp_path / "cache")
    query_ontology(client, NEURONS)
    for name in ("ties", "ancestors"):
        table(http_site.root, name).unlink()
    with pytest.raises(ValueError, match="edition 0.1-machine cannot be read now.*may have been withdrawn"):
        query_ontology(client, NEURONS)


def test_a_file_that_is_no_table_is_explained(client, site):
    table(site, "ties").write_text("<html>" * 50)
    with pytest.raises(ValueError, match="edition 0.1-machine cannot be read now"):
        query_ontology(client, "SELECT * FROM ties")


def test_a_with_name_is_no_table(client, site, monkeypatch):
    """A WITH over the small table alone stays under a limit that both tables together pass."""
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", table(site, "ancestors").stat().st_size)
    assert query_ontology(client, "WITH t AS (SELECT * FROM ancestors) SELECT count(*) FROM t")["rows"] == [[1]]


def test_a_table_named_with_capitals_counts(client, site, monkeypatch):
    change_index(site, lambda index: index["tables"].update(Links=index["tables"]["ties"]))
    monkeypatch.setattr(tools, "DEFAULT_MAX_BYTES", 10)
    assert query_ontology(client, "SELECT count(*) FROM Links")["status"] == "needs_confirmation"


@pytest.mark.parametrize("name", ["cell-types", 'a"b', "2x"])
def test_a_name_that_is_no_view_is_named(client, site, name):
    change_index(site, lambda index: index["tables"].update({name: index["tables"]["ancestors"]}))
    with pytest.raises(ValueError, match="names a table that cannot be a view: " + re.escape(repr(name))):
        query_ontology(client, "SELECT count(*) FROM ancestors")


def test_a_missing_file_of_a_local_catalog_is_explained(client, site):
    table(site, "ties").unlink()
    with pytest.raises(ValueError, match="edition 0.1-machine cannot be read now.*use search_features"):
        query_ontology(client, "SELECT * FROM ties")

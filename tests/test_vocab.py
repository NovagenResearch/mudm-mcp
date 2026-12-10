"""search_features / dataset_vocab over the local `site` fixture."""
import json

from mudm_mcp import cost, levels, vocab
from mudm_mcp.catalog_client import CatalogClient


def test_search_finds_cell_types_and_genes(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    r = vocab.search_features(c, "kc")
    assert [(m["dataset"], m["attribute"], m["value"], m["count"]) for m in r["matches"]] == [
        ("demo3d", "cell_type", "KCg-m", 2), ("demo3d", "cell_type", "KCab-s", 1)]
    g = vocab.search_features(c, "gad1")
    assert [(m["dataset"], m["kind"], m["count"]) for m in g["matches"]] == [("demo2d", "gene", None)]


def test_search_respects_filters_and_time_limit(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    assert vocab.search_features(c, "kc", modality="2d")["matches"] == []
    r = vocab.search_features(c, "kc", time_limit_s=0.0)
    assert r["matches"] == [] and "demo3d" in r["not_searched"] and "call again" in r["note"]


def test_search_survives_a_dataset_without_files(site, tmp_path):
    r = vocab.search_features(CatalogClient(site, tmp_path / "cache"), "type1")   # big3d: parts do not exist
    assert isinstance(r["matches"], list) and len(json.dumps(r)) <= 20_000


def _give_gene_list(site, names):
    path = site / "datasets" / "demo2d" / "tilejson.json"
    doc = json.loads(path.read_text())
    doc["assets"].append({"role": "gene_list", "href": f"{site}/tiles2d/demo2d/gene_list.json"})
    path.write_text(json.dumps(doc))
    (site / "tiles2d" / "demo2d" / "gene_list.json").write_text(json.dumps(names))


def test_gene_names_come_from_the_catalog_list(site, tmp_path, monkeypatch):
    _give_gene_list(site, ["Gad1", "Zzz1"])
    opened = []
    real = vocab.open_views
    monkeypatch.setattr(vocab, "open_views", lambda views, **kw: (opened.append(str(views)), real(views, **kw))[1])
    c = CatalogClient(site, tmp_path / "cache")
    r = vocab.search_features(c, "zzz1")
    assert [(m["dataset"], m["kind"], m["count"]) for m in r["matches"]] == [("demo2d", "listed", None)]
    assert r["matches"][0]["attribute"] == "gene_list" and r["matches"][0]["value"] == "Zzz1"
    assert ('Matches of kind "listed" come from the dataset\'s name list in the catalog: gene names for '
            'transcript panels, cell-type or cluster labels for other techniques.') in r["note"]
    assert not any("expression.parquet" in o for o in opened)   # the expression table was not read
    assert [n["name"] for n in vocab.dataset_vocab(c, "demo2d")["names"] if n["kind"] == "listed"] == ["Gad1", "Zzz1"]


def test_a_name_is_listed_once(site, tmp_path):
    _give_gene_list(site, ["Gad1", "cell_type"])   # cell_type is also a tag key of demo2d
    names = [n for n in vocab.dataset_vocab(CatalogClient(site, tmp_path / "cache"), "demo2d")["names"]]
    assert [n["kind"] for n in names if n["name"] == "cell_type"] == ["tag"]


def test_the_vocabulary_follows_the_revision(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    vocab.search_features(c, "kc")
    assert (levels.index_dir(c, "demo3d", c.revision("demo3d")) / "vocab.json").is_file()
    path = site / "datasets" / "demo3d" / "tilejson.json"
    doc = json.loads(path.read_text())
    doc["mudm:revision"] = "r2"
    path.write_text(json.dumps(doc))
    vocab.search_features(c, "kc")
    assert (levels.index_dir(c, "demo3d", "r2") / "vocab.json").is_file()


def test_large_value_columns_are_skipped(site, tmp_path, monkeypatch):
    monkeypatch.setattr(vocab, "MAX_VALUE_BYTES", 1)
    c = CatalogClient(site, tmp_path / "cache")
    v = vocab.dataset_vocab(c, "demo3d")
    assert not v["values"] and v["values_skipped"] == ["properties"]
    assert {"id", "cell_type", "pre"} <= {n["name"] for n in v["names"] if n["kind"] == "column"}
    r = vocab.search_features(c, "kc")
    assert r["matches"] == [] and "demo3d" in r["note"] and "Values were not read" in r["note"]


def test_cost_is_recorded_and_a_cached_vocabulary_is_free(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    with cost.track() as t1:
        vocab.dataset_vocab(c, "demo3d")
    assert t1.as_dict(0)["bytes_estimated"] is True
    with cost.track() as t2:
        vocab.dataset_vocab(c, "demo3d")
    assert "cache" in t2.as_dict(0)["sources"]


def test_worker_threads_report_to_the_callers_tracker(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    with cost.track() as t:
        vocab.search_features(c, "kc")
    assert t.as_dict(0)["bytes_fetched"] is None or t.as_dict(0)["bytes_fetched"] > 0
    assert "remote" in t.as_dict(0)["sources"]


def test_all_words_must_match_the_same_value(site, tmp_path):
    c = CatalogClient(site, tmp_path / "cache")
    assert vocab.search_features(c, "kcg mbon")["matches"] == []
    assert [m["value"] for m in vocab.search_features(c, "KCG M")["matches"]] == ["KCg-m"]


def _set_href(site, href):
    path = site / "datasets" / "demo2d" / "tilejson.json"
    doc = json.loads(path.read_text())
    doc["assets"].append({"role": "gene_list", "href": href})
    path.write_text(json.dumps(doc))


def test_the_name_list_stays_inside_the_catalog(site, tmp_path, monkeypatch):
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps(["Outsidegene"]))
    _set_href(site, str(outside))
    c = CatalogClient(site, tmp_path / "cache")
    assert vocab.search_features(c, "outsidegene")["matches"] == []
    import httpx

    def boom(*a, **k):
        raise AssertionError("httpx.get must not be called")
    monkeypatch.setattr(httpx, "get", boom)
    _set_href(site, "http://other.example/gene_list.json")
    c2 = CatalogClient(site, tmp_path / "cache2")
    assert vocab.search_features(c2, "outsidegene")["matches"] == []
    assert not [n for n in vocab.dataset_vocab(c2, "demo2d")["names"] if n["kind"] == "listed"]


def test_an_oversized_or_non_list_name_file_is_ignored(site, tmp_path, monkeypatch):
    _give_gene_list(site, ["Gad1", "Zzz1"])
    monkeypatch.setattr(vocab, "MAX_LIST_BYTES", 5)
    assert not [n for n in vocab.dataset_vocab(CatalogClient(site, tmp_path / "c1"), "demo2d")["names"]
                if n["kind"] == "listed"]
    monkeypatch.setattr(vocab, "MAX_LIST_BYTES", 5_000_000)
    (site / "tiles2d" / "demo2d" / "gene_list.json").write_text(json.dumps([1, {"a": 2}]))
    assert not [n for n in vocab.dataset_vocab(CatalogClient(site, tmp_path / "c2"), "demo2d")["names"]
                if n["kind"] == "listed"]


def _write_facet(site, table):
    import pyarrow.parquet as pq
    pq.write_table(table, site / "tiles" / "demo3d" / "facets" / "properties.parquet")


def test_a_unique_label_column_with_a_null_is_not_categorical(site, tmp_path):
    import pyarrow as pa
    _write_facet(site, pa.table({"id": ["a", "b", "c", "d", "e", None], "body_id": [1, 2, 3, 4, 5, 6],
                                 "cell_type": ["x", "x", "y", "y", "z", "z"],
                                 "pre": ["1"] * 6, "post": ["1"] * 6}))
    v = vocab.dataset_vocab(CatalogClient(site, tmp_path / "cache"), "demo3d")
    assert "id" not in v["values"] and v["values"]["cell_type"] == {"x": 2, "y": 2, "z": 2}


def test_a_transient_failure_is_not_cached(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    real, state = vocab.open_views, {"raised": False}

    def flaky(views, **kw):
        if not state["raised"] and "demo3d" in str(views):
            state["raised"] = True
            raise ConnectionError("timed out")
        return real(views, **kw)
    monkeypatch.setattr(vocab, "open_views", flaky)
    r = vocab.search_features(c, "kc")
    assert "demo3d" in r["not_searched"] and "call again" in r["note"] and r["matches"] == []
    assert not (levels.index_dir(c, "demo3d", c.revision("demo3d")) / "vocab.json").exists()
    r2 = vocab.search_features(c, "kc")
    assert [m["value"] for m in r2["matches"]] == ["KCg-m", "KCab-s"] and "demo3d" not in r2["not_searched"]


def test_a_permanent_failure_is_cached_and_not_retried(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    real, reads = vocab._tag_keys, []

    def counting(client, dataset_id):
        if dataset_id == "big3d":
            reads.append(1)
        return real(client, dataset_id)
    monkeypatch.setattr(vocab, "_tag_keys", counting)
    r = vocab.search_features(c, "type1")
    assert "big3d" not in r["not_searched"] and reads
    assert (levels.index_dir(c, "big3d", c.revision("big3d")) / "vocab.json").is_file()
    n = len(reads)
    vocab.search_features(c, "type1")
    assert len(reads) == n


def test_the_result_stays_within_the_response_budget(site, tmp_path, monkeypatch):
    import pyarrow as pa
    monkeypatch.setattr(vocab, "MAX_TEXT", 500)
    vals = [f"zz{i:03d}" + "x" * 400 for i in range(60)]
    _write_facet(site, pa.table({"id": [f"n{i}" for i in range(120)], "body_id": list(range(120)),
                                 "cell_type": [vals[i % 60] for i in range(120)],
                                 "pre": ["1"] * 120, "post": ["1"] * 120}))
    r = vocab.search_features(CatalogClient(site, tmp_path / "cache"), "zz", limit=50)
    assert len(json.dumps(r, separators=(",", ":"))) <= 19_000
    assert r["truncated"] is True and r["n_matches"] == 60 and len(r["matches"]) < 50
    assert "left out" in r["note"]


def test_an_empty_name_list_is_an_answer(site, tmp_path):
    _give_gene_list(site, [])
    names = vocab.dataset_vocab(CatalogClient(site, tmp_path / "cache"), "demo2d")["names"]
    assert not [n for n in names if n["kind"] in ("listed", "gene")]


def test_a_name_list_longer_than_20000_is_searched_to_its_end(site, tmp_path):
    names = [f"Gene{i:05d}" for i in range(24_673)]   # a whole-transcriptome panel with its control names
    _give_gene_list(site, names)
    c = CatalogClient(site, tmp_path / "cache")
    r = vocab.search_features(c, "gene24672")
    assert [(m["dataset"], m["value"]) for m in r["matches"]] == [("demo2d", "Gene24672")]
    assert len([n for n in vocab.dataset_vocab(c, "demo2d")["names"] if n["kind"] == "listed"]) == 24_673


def test_names_beyond_the_cap_are_counted_and_reported(site, tmp_path, monkeypatch):
    _give_gene_list(site, [f"Gene{i}" for i in range(50)])
    total = len(vocab.dataset_vocab(CatalogClient(site, tmp_path / "c1"), "demo2d")["names"])
    monkeypatch.setattr(vocab, "MAX_NAMES", 5)
    c = CatalogClient(site, tmp_path / "c2")
    v = vocab.dataset_vocab(c, "demo2d")
    assert len(v["names"]) == 5 and v["names_dropped"] == total - 5
    r = vocab.search_features(c, "gene49", modality="2d")
    assert r["matches"] == [] and "demo2d" in r["note"] and "names were not kept" in r["note"]
    assert "names_dropped" not in vocab.dataset_vocab(CatalogClient(site, tmp_path / "c3"), "demo3d")


def test_a_long_table_without_a_name_list_keeps_all_its_gene_names(site, tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    genes = [f"G{i}" for i in range(8)]
    pq.write_table(pa.table({"cell_id": list(range(8)), "gene": genes, "count": [1] * 8}),
                   site / "tiles2d" / "demo2d" / "facets" / "expression.parquet")
    monkeypatch.setattr(vocab, "MAX_DISTINCT", 2)   # the limit for categorical values does not apply to gene names
    v = vocab.dataset_vocab(CatalogClient(site, tmp_path / "cache"), "demo2d")
    assert sorted(n["name"] for n in v["names"] if n["kind"] == "gene") == genes


def test_a_vocabulary_cached_under_earlier_rules_is_built_again(site, tmp_path, monkeypatch):
    c = CatalogClient(site, tmp_path / "cache")
    path = levels.index_dir(c, "demo3d", c.revision("demo3d")) / "vocab.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"names": [], "values": {}}))   # as written before the name cap was reported
    assert [m["value"] for m in vocab.search_features(c, "kc")["matches"]] == ["KCg-m", "KCab-s"]
    assert json.loads(path.read_text())["format"] == vocab.FORMAT

    def no_build(*a):
        raise AssertionError("the rebuilt file must be read, not built a second time")
    monkeypatch.setattr(vocab, "_build", no_build)
    assert vocab.dataset_vocab(c, "demo3d")["format"] == vocab.FORMAT

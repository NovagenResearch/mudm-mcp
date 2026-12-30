"""Contract checks against the LIVE catalog (https://ngrf.mudm.io). Deselected by default:

    uv run pytest -m live
"""
import json

import pytest

from mudm_mcp import cost, server, tools
from mudm_mcp.catalog_client import CatalogClient
from mudm_mcp.units import resolve_units

pytestmark = pytest.mark.live
BUDGET = 20_000
BASE_URL = "https://ngrf.mudm.io"
BIG = ["hemibrain", "banc", "manc-full", "malecns-courtship", "xenium-mouse-brain-coronal", "codex-bone-marrow"]


def size(result) -> int:
    """Characters of the compact JSON an MCP host receives for one tool result (``cost`` included)."""
    return len(json.dumps(result, separators=(",", ":"), ensure_ascii=False))


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    return CatalogClient(BASE_URL, tmp_path_factory.mktemp("live-cache"))


@pytest.fixture(scope="module")
def srv(client):
    """The server's tool functions, bound to the module's temporary cache (never the user's cache)."""
    saved = server._client
    server._client = client
    yield server
    server._client = saved


@pytest.fixture
def fresh_srv(tmp_path):
    """The server's tool functions on an empty cache directory, for byte measurements."""
    saved = server._client
    server._client = CatalogClient(BASE_URL, tmp_path / "cache")
    yield server
    server._client = saved


def test_catalog_is_listed_and_search_is_bounded(client, srv):
    r = srv.search_datasets()
    assert r["count"] >= 100 and r["returned"] == 25 and size(r) <= BUDGET
    biggest = srv.search_datasets(limit=10**6)                            # the most an agent can ask for
    assert biggest["returned"] == 50 and size(biggest) <= BUDGET and "offset=50" in biggest["note"]
    assert size(srv.search_datasets(limit=50)) <= BUDGET
    assert sum(r["overview"]["modality"].values()) == r["count"]
    assert tools.search_datasets(client, q="breast", organism="human", sort="size")["count"] >= 5
    assert tools.search_datasets(client, q="mouse brain")["count"] >= 5
    assert tools.search_datasets(client, q="human breast")["count"] >= 5


@pytest.mark.parametrize("dataset", BIG)
def test_describe_and_access_fit_the_budget(srv, dataset):
    d = srv.describe_dataset(dataset)
    a = srv.get_access(dataset)
    assert size(d) <= BUDGET and size(a) <= BUDGET
    assert d["parquet_columns"] and d["lod"] and all(z["est_bytes"] for z in d["lod"])
    assert a["features"]["zooms"] and "parts" not in a["features"]


def test_every_dataset_has_features_and_a_known_unit(client):
    unknown, no_features = [], []
    for e in client.entries():
        if resolve_units(e, client.descriptor(e["id"]))["basis"].startswith("unknown"):
            unknown.append(e["id"])
        if client.features(e["id"]) is None:
            no_features.append(e["id"])
    assert not unknown, f"no unit rule for: {unknown}"
    assert not no_features, f"no features.parquet index for: {no_features}"


def test_viewer_descriptor_fallback(client):
    for dataset in ("manc-full", "malecns-courtship"):
        assert client.features(dataset)["source"] in ("viewer", "agent")     # "agent" once mudm-data fixes it
        assert tools.get_access(client, dataset)["features"]["full_res_zoom"] == 4


def test_large_downloads_are_gated(client):
    for kwargs in ({}, {"zoom": "max"}):
        r = tools.download(client, "hemibrain", **kwargs)
        assert r["status"] == "needs_confirmation" and r["est_bytes"] > 500_000_000
    assert not (client.cache_dir / "hemibrain" / "features").exists()


@pytest.mark.parametrize("ds,tag,col", [
    ("manc-full", "body_id", "body_id"), ("hemibrain", "bodyId", "body_id"),
    ("xenium-mouse-brain-coronal", "cell_id", "cell_id"), ("codex-bone-marrow", "cell_id", "cell_id"),
    ("cosmx-melanoma", "cell", "cell_id"), ("merscope-mouse-brain-25d", "cell_id", "cell_id"),
    ("mibi-uterus", "cell_id", "cell_id")])
def test_link_keys_on_the_live_catalog(srv, ds, tag, col):
    r = srv.describe_dataset(ds)
    assert size(r) <= BUDGET
    assert (r["link"]["tag"], r["link"]["column"]) == (tag, col)


def test_manc_motor_neurons_in_place(srv, client):
    r = srv.get_geometry("manc-full", where="fa.neuron_class = 'motor neuron'")
    assert size(r) <= BUDGET
    assert r["n_selected"] == 737 and r["zoom"] == 0 and r["level"]["complete"] is True


def test_hemibrain_kenyon_cells_need_the_join(srv):
    r = srv.query("hemibrain", "SELECT count(DISTINCT f.feature_id) FROM features f JOIN facets fa "
                               "ON f.link = fa.body_id WHERE fa.cell_type LIKE 'KC%'")
    assert size(r) <= BUDGET
    assert r["rows"] == [[1846]]


def test_manc_synapse_counts_are_numbers(srv):
    r = srv.query_facets("manc-full", "SELECT typeof(pre), sum(pre) FROM facets WHERE neuron_class = 'motor neuron' GROUP BY 1")
    assert size(r) <= BUDGET
    # a number either way: INTEGER as stored since revision 2026-12-10.10, BIGINT when cast from text before it
    assert r["rows"] in ([["INTEGER", 21502]], [["BIGINT", 21502]])


def test_content_search_finds_kenyon_types(srv):
    r = srv.search_features("KCg", modality="3d")
    assert size(r) <= BUDGET
    assert any(m["dataset"] == "hemibrain" and m["value"] == "KCg-m" and m["count"] == 590 for m in r["matches"])


def test_demo_numbers_are_unchanged(srv):
    r = srv.count_features("xenium-mouse-brain-coronal", bbox_um=[2000, 2000, 2500, 2500])
    assert size(r) <= BUDGET
    assert r["count"] == 762      # 769 before the 2026-12-05 rebuild of the dataset


def test_an_incomplete_coarsest_level_says_so(srv):
    r = srv.query("banc", "SELECT count(DISTINCT feature_id) FROM features")
    assert size(r) <= BUDGET
    assert r["rows"] == [[134934]]
    assert r["level"] == {"zoom": 0, "layer": None, "complete": False, "n_features": 134934,
                          "n_features_total": 134942}
    assert "Zoom 0 holds 134,934 of 134,942 features" in r["note"]


def test_a_layer_that_starts_above_zoom_0_is_reachable(srv):
    """The default level of a layer is the coarsest zoom its own files have. That zoom is read from the catalog's
    file list here and not fixed: the catalog may drop a coarse level of the layer."""
    ds = "xenium-mouse-brain-coronal"
    listed = next(a for a in srv._client.descriptor(ds)["assets"] if a.get("role") == "features")["parts"]
    coarsest = min(int(p.split("/")[0].removeprefix("zoom=")) for p in listed if "/transcripts_part_" in p)
    assert coarsest > 0
    r = srv.query(ds, "SELECT count(*) FROM features", layer="transcripts")
    assert size(r) <= BUDGET
    assert r["zoom"] == coarsest and r["layer"] == "transcripts" and r["level"]["complete"] is None


def test_live_bytes_are_measured(client):
    with cost.track() as tracker:
        tools.query(client, "manc-full", "SELECT count(*) FROM features f JOIN facets fa ON f.link = fa.body_id")
    c = tracker.as_dict(0.0)
    assert c["bytes_estimated"] is False and c["bytes_fetched"] > 0


def test_content_search_covers_the_catalog(srv, client):
    for _ in range(5):
        r = srv.search_features("motor neuron")
        if not r["not_searched"]:
            break
    assert not r["not_searched"] and r["n_datasets_searched"] == len(client.entries())
    assert size(r) <= BUDGET
    assert any((m["dataset"], m["attribute"], m["value"], m["count"]) == ("manc-full", "neuron_class", "motor neuron", 737)
               for m in r["matches"])


def test_live_footer_reads_stay_small_get_lod(fresh_srv):
    lod = fresh_srv.get_lod("xenium-mouse-brain-coronal")
    assert size(lod) <= BUDGET
    # 7.8 MB on 2026-12-10: the 2026-12-05 build has 851 leaves and get_lod samples about 400 footers of ~19 KB
    assert lod["cost"]["bytes_estimated"] is False and lod["cost"]["bytes_fetched"] < 10_000_000


def test_live_footer_reads_stay_small_describe(fresh_srv):
    d = fresh_srv.describe_dataset("xenium-mouse-brain-coronal")
    assert size(d) <= BUDGET and d["cost"]["bytes_estimated"] is False and d["cost"]["bytes_fetched"] < 6_000_000


def test_live_large_attribute_tables_ask_first(srv):
    ds = "xenium-lymph-node-reactive-prime5k"
    # the dataset has several stores (expression, cells, expression_terms): the large one must be named
    r = srv.query_facets(ds, "SELECT cell_id, gene, count FROM facets WHERE gene = 'CD3E'", facet="expression")
    assert size(r) <= BUDGET
    assert r["status"] == "needs_confirmation" and r["est_bytes"] > 500_000_000
    assert r["cost"]["bytes_fetched"] < 5_000_000
    n = srv.query_facets(ds, "SELECT count(*) FROM facets", facet="expression")
    assert size(n) <= BUDGET and len(n["rows"]) == 1 and n.get("status") != "needs_confirmation"


def test_live_biggest_response_fits(srv):
    r = srv.query_facets("codex-bone-marrow", "SELECT * FROM facets", max_rows=5000)
    assert size(r) <= BUDGET


NEURONS = """SELECT t.entry, count(DISTINCT t.subject_label) AS n FROM ties t
WHERE t.aspect = 'cell type' AND t.level = 'value' AND t.predicate_id IN ('skos:exactMatch', 'skos:broadMatch')
  AND (t.object_id = 'CL:0000617'
       OR t.object_id IN (SELECT term FROM ancestors WHERE ancestor = 'CL:0000617' AND path = 'is_a'))
GROUP BY 1 ORDER BY n DESC"""


def test_ontology_tables_answer_by_meaning(fresh_srv):
    """GABAergic neurons, whatever each dataset calls them. No number of an edition is fixed here."""
    r = fresh_srv.query_ontology(NEURONS)
    if r.get("status") == "no_edition":
        pytest.skip(r["ontology"]["note"])
    entries = {row[0] for row in r["rows"]}
    assert "hemibrain" in entries
    assert entries <= {e["id"] for e in fresh_srv._client.entries()}
    assert r["ontology"]["edition"] and r["ontology"]["state"] and r["ontology"]["note"]
    assert {"rows", "reviewed_rows"} <= set(r["ontology"])
    assert r["cost"]["bytes_estimated"] is False and 0 < r["cost"]["bytes_fetched"] < 5_000_000
    assert size(r) <= BUDGET


def test_an_ontology_row_leads_to_its_cells(srv):
    r = srv.query_ontology("SELECT file, field, subject_label FROM ties WHERE entry = 'hemibrain' "
                           "AND aspect = 'cell type' AND level = 'value' ORDER BY ALL LIMIT 1")
    if r.get("status") == "no_edition":
        pytest.skip(r["ontology"]["note"])
    file, field, word = r["rows"][0]
    word = word.replace("'", "''")
    cells = srv.query_facets("hemibrain", f"SELECT count(*) FROM facets WHERE \"{field}\" = '{word}'",
                             facet=file.removesuffix(".parquet"))
    assert cells["rows"][0][0] > 0

"""Link-key resolution between a dataset's feature tags and its facet columns."""
import pytest

from mudm_mcp import links


@pytest.mark.parametrize("technique,tags,cols,want", [
    ("EM connectomics", ["color", "body_id"], ["id", "body_id", "cell_type"], ("body_id", "body_id")),
    ("Xenium", ["layer_type", "cell_id"], ["cell_id", "gene", "count"], ("cell_id", "cell_id")),
    ("Xenium Prime", ["cell_id"], ["cell_id", "gene", "count"], ("cell_id", "cell_id")),
    ("CODEX/PhenoCycler", ["cell_id", "m_CD3"], ["cell_id", "m_CD3"], ("cell_id", "cell_id")),
    ("CosMx", ["cell", "g_B2M"], ["cell_id", "g_B2M"], ("cell", "cell_id")),
    ("Some new assay", ["spot_id"], ["spot_id", "x"], ("spot_id", "spot_id")),   # fallback rule
])
def test_resolve_link(technique, tags, cols, want):
    link = links.resolve_link({"technique": technique}, tags, {"name": "f"}, cols)
    assert (link["tag"], link["column"]) == want and link["facet"] == "f"


def test_no_link():
    assert links.resolve_link({"technique": "3D reference anatomy"}, ["organ"], {"name": "properties"}, ["id", "organ"]) is None
    assert links.resolve_link({"technique": "Visium"}, ["barcode"], None, []) is None


def test_table_rule_needs_both_sides_and_ignores_descriptor_key():
    entry = {"technique": "EM connectomics"}
    assert links.resolve_link(entry, ["body_id"], {"name": "f", "key": "id"}, ["id", "cell_type"]) is None
    assert links.resolve_link(entry, ["cellType"], {"name": "f"}, ["body_id"]) is None


def test_hemibrain_camelcase_tags():
    link = links.resolve_link({"technique": "EM connectomics"}, ["bodyId", "cellType", "instance"],
                              {"name": "properties"}, ["id", "body_id", "cell_type"])
    assert (link["tag"], link["column"]) == ("bodyId", "body_id")


def test_fallback_normalizes_camelcase():
    link = links.resolve_link({"technique": "Some new assay"}, ["spotId"], {"name": "f"}, ["spot_id", "x"])
    assert (link["tag"], link["column"]) == ("spotId", "spot_id")

"""Which feature tag joins a dataset's features to which facet column.

The descriptor's facet ``key`` is not reliable (the live connectome facets say ``id`` while the join column
is ``body_id``), so the link is resolved per technique, then by a naming fallback; ``None`` when neither fires.
Tag keys are not always snake_case like the facet columns: hemibrain tags its rows ``bodyId``.
"""
from __future__ import annotations

import re

# (technique prefix, tag spellings tried in order, facet column), checked in order.
_TECHNIQUE_LINKS = (
    ("EM connectomics", ("body_id", "bodyId"), "body_id"),
    ("Xenium", ("cell_id",), "cell_id"),
    ("CODEX", ("cell_id",), "cell_id"),
    ("MERSCOPE", ("cell_id",), "cell_id"),
    ("MIBI", ("cell_id",), "cell_id"),
    ("CosMx", ("cell",), "cell_id"),
)


def _snake_case(key: str) -> str:
    """``spotId`` -> ``spot_id``; a snake_case key comes back lowercased and otherwise unchanged."""
    return re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", key).lower()


def resolve_link(entry: dict, tag_keys: list[str], facet: dict | None, facet_columns: list[str]) -> dict | None:
    """``{"tag", "column", "facet", "basis"}`` joining a feature tag to a facet column, or ``None``.
    A technique rule applies only when one of its tag spellings and the column both exist; the fallback is
    a tag key that, converted to snake_case, ends ``_id`` and equals a facet column name. ``tag`` is spelled
    as in the data. The descriptor's ``key`` is never consulted."""
    if not facet:
        return None
    name = facet.get("name")
    technique = str(entry.get("technique") or "")
    for prefix, spellings, column in _TECHNIQUE_LINKS:
        if technique.startswith(prefix) and column in facet_columns:
            tag = next((t for t in spellings if t in tag_keys), None)
            if tag is not None:
                return {"tag": tag, "column": column, "facet": name,
                        "basis": f"{prefix}: tag {tag} = column {column}"}
    for tag in tag_keys:
        column = _snake_case(tag)
        if column.endswith("_id") and column in facet_columns:
            return {"tag": tag, "column": column, "facet": name, "basis": f"tag {tag} names facet column {column}"}
    return None

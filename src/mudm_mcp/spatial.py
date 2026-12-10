"""count_features: how many features of a layer lie in a region given in MICROMETRES, optionally grouped.

muDM geometry is packed binary, so SQL cannot filter on coordinates. The selection is ``select.select_features``
over one level (``levels.open_level``: the layer's coarsest zoom by default) and the level's feature index
(``index.get_index``, vertex centroids and bounding boxes in micrometres, built once and cached). 2D regions
count a feature by its vertex centroid; 3D regions by default by bounding-box overlap (``mode``).

A tag key is grouped from the skeleton. An attribute-table column is grouped through the link, from a wide table
only; that is the one case in which this module reads an attribute table.

A region of a 2D point layer whose feature index is not cached is counted by ``regions.count_points`` instead:
it reads the files whose tiles overlap the box, not the level. Where that read declines, the index answers.
"""
from __future__ import annotations

import numpy as np

from . import cost, index, levels, regions, select, tools
from .catalog_client import CatalogClient

MAX_GROUPS = 50
UNASKED_INDEX_MAX_BYTES = 50_000_000   # an index a count did not ask for is built only up to this fetch
_METHODS = {"centroid": "feature counted when its vertex centroid lies inside bbox_um",
            "intersects": "feature counted when its bounding box overlaps bbox_um",
            None: "every feature of the level counted"}


def count_features(client: CatalogClient, dataset_id: str, bbox_um: list[float] | None = None,
                   layer: str | None = None, zoom: int | str | None = None, group_by: str | None = None,
                   mode: str | None = None, max_bytes: int = tools.DEFAULT_MAX_BYTES,
                   confirm_large: bool = False) -> dict:
    """Count the features of one level that lie in ``bbox_um`` (``select.check_bbox``: ``[xmin, ymin, xmax,
    ymax]`` for 2D, ``[xmin, ymin, zmin, xmax, ymax, zmax]`` for 3D, micrometres; ``None`` counts all).

    ``layer`` and ``zoom`` pick the level as ``levels.open_level`` does. ``mode`` is ``"centroid"`` (2D default)
    or ``"intersects"`` (3D default). ``group_by`` is a key of the per-feature ``tags`` or a column of a wide
    attribute table (the only case that reads one). A count with ``bbox_um`` needs the level's feature index,
    built through the size gate when it is not cached; a count without it is answered from the skeleton, and the
    index only supplies ``extent_um`` (used when cached, else built when ``confirm_large`` or when its fetch is
    at most ``UNASKED_INDEX_MAX_BYTES`` and ``max_bytes``). ``max_bytes`` is the limit for building the feature
    index in this call; a ``needs_confirmation`` result is returned unchanged.

    A count with ``bbox_um`` on a 2D point layer whose feature index is not cached is answered by
    ``regions.count_points`` where that read answers: ``region`` then carries ``files_read`` and ``files``, and
    ``count_distinct_links``, ``total_features`` and ``extent_um`` are ``None`` because they were not computed
    (``note`` says so). Once the index is cached, the same call is answered from it, with those three filled.
    Where the region read steps aside, a ``group_by`` that is neither a tag key it knows nor a column of a wide
    attribute table is the same ``ValueError`` the index path raises, raised before its reads.

    Returns ``{"status", "dataset", "layer", "zoom", "level", "count", "count_distinct_links", "total_features",
    "bbox_um", "mode", "region", "extent_um", "bounds_um", "units", "method", "groups", "note"}``. ``count`` is
    the number of features; ``count_distinct_links`` the distinct link values among them (``None`` without a
    link, and on a region read); ``total_features`` the distinct features of the level; ``extent_um`` the span of their centroids
    (``None`` when the index was not built); ``bounds_um`` the catalog's, else the cached index's."""
    level = levels.open_level(client, dataset_id, zoom, layer)
    box = select.check_bbox(bbox_um, level.dims)
    asked = select.check_mode(mode, level.dims)
    ix = None
    if box is not None:   # the region is tested against the index: cached, or built through its one gate
        if levels.index_dir_exists(client, dataset_id):
            ix = index.get_index(client, level, build=False)
        if ix is None:    # no index yet: a point layer is read by region instead, when it can be
            points = regions.count_points(client, level, box, group_by, confirm_large, max_bytes)
            if points is not None:
                return points if "status" in points else _points_result(client, level, box, asked, points)
            keys = regions.known_tag_keys(client, level) if group_by else []
            if keys and group_by not in keys and not _wide_column(client, dataset_id, group_by):
                raise _no_group(dataset_id, group_by, keys)   # what the index path would say after its reads
            ix = index.get_index(client, level, confirm_large, max_bytes=max_bytes)
        if isinstance(ix, dict):
            return ix
    sel = select.select_features(client, level, bbox_um=box, mode=mode, confirm_large=confirm_large)
    if sel.get("status") == "needs_confirmation":
        return sel
    ids, notes, chosen = sel["ids"], list(sel["notes"]), sel["mode"]
    if ix is None:
        ix = _optional_index(client, level, max_bytes, confirm_large, notes)
    bounds = client.descriptor(dataset_id).get("mudm:bounds_um") or (index.bounds_um(ix) if ix is not None else None)
    extent = None
    if ix is not None:
        extent = _extent(ix, level.dims, ix["n_vertices"].to_numpy() > 0)
        n_rows, n_features = int(ix["n_rows"].to_numpy().sum()), ix.num_rows
    else:   # no region and no index: the skeleton says it (a no-region selection holds all its rows)
        n_rows, n_features = sel["skeleton"].num_rows, int(sel["level"]["n_features"])
    if n_rows != n_features:
        notes.append(f"Zoom {level.zoom} stores features split across tiles ({n_rows:,} rows for "
                     f"{n_features:,} features); centroids were merged per feature_id.")
    if box is not None and not len(ids):
        notes += _empty_region(box, chosen, level.dims, extent, index.bounds_um(ix))
    groups = None
    if group_by:
        found = _groups(client, level, sel, group_by, confirm_large)
        if isinstance(found, dict):   # the attribute table's read needs confirmation
            return found
        groups, more = found
        notes += more
    return {"status": "ok", "dataset": dataset_id, "layer": level.layer, "zoom": level.zoom, "level": sel["level"],
            "count": int(len(ids)), "count_distinct_links": _distinct_links(client, dataset_id, sel),
            "total_features": int(sel["level"]["n_features"]), "bbox_um": box, "mode": chosen,
            "region": sel["region"], "extent_um": extent, "bounds_um": bounds, "units": level.units,
            "method": _METHODS[chosen], "groups": groups, "note": " ".join(notes) or None}


def _points_result(client: CatalogClient, level, box: list[float], mode: str, found: dict) -> dict:
    """The ``count_features`` result of a region read of a point layer (``regions.count_points``). It has the
    keys of every other result; what only a level-wide read gives is ``None`` (``total_features``,
    ``count_distinct_links``, ``extent_um`` and the feature counts of ``level``). ``region`` also says how many
    of the level's files were read."""
    finest = level.zoom == level.finest
    notes = [f"Read {found['files_read']:,} of the {levels.files_phrase(found['files'])} of zoom {level.zoom}: "
             "those whose tiles overlap the box. total_features, count_distinct_links and extent_um need the "
             "whole level and were not computed."]
    if not finest:
        notes.append(f"It is not known whether zoom {level.zoom} holds every feature of layer {level.layer}; "
                     f"zoom {level.finest} (full resolution) does.")
    if found["repeats"]:
        notes.append(f"{found['repeats']:,} stored rows repeat a counted point (a point near a tile edge is "
                     "stored in both tiles) and were not counted again.")
    bounds = client.descriptor(level.dataset_id).get("mudm:bounds_um")
    if not found["count"]:
        outside = bounds and any(box[d + 2] < bounds[d] or box[d] > bounds[d + 2] for d in range(2))
        notes.append(f"The box lies outside the dataset's bounds ({bounds} µm). bbox_um must be micrometres, "
                     "not pixels." if outside else "No point lies in the box.")
    groups = found["groups"]
    if groups is not None and len(groups) > MAX_GROUPS:
        notes.append(f"groups shows the {MAX_GROUPS} largest of {len(groups)} values.")
        groups = dict(list(groups.items())[:MAX_GROUPS])
    return {"status": "ok", "dataset": level.dataset_id, "layer": level.layer, "zoom": level.zoom,
            "level": {"zoom": level.zoom, "layer": level.layer, "complete": True if finest else None,
                      "n_features": None, "n_features_total": None},
            "count": found["count"], "count_distinct_links": None, "total_features": None, "bbox_um": box,
            "mode": mode, "region": {"bbox_um": box, "mode": mode, "zoom": level.zoom,
                                     "files_read": found["files_read"], "files": found["files"]},
            "extent_um": None, "bounds_um": bounds, "units": level.units,
            "method": "point counted when it lies inside bbox_um; read from the files whose tiles overlap the box",
            "groups": groups, "note": " ".join(notes)}


def _optional_index(client: CatalogClient, level, max_bytes: int, confirm_large: bool, notes: list[str]):
    """The level's index for a count that has no region: the cached one, else one built when it is asked for
    (``confirm_large``) or small enough (``UNASKED_INDEX_MAX_BYTES`` and ``max_bytes``). Otherwise ``None``, and
    ``notes`` says what ``extent_um`` lacks. The skeleton is cached by now, so its estimate costs nothing."""
    ix = index.get_index(client, level, build=False) if levels.index_dir_exists(client, level.dataset_id) else None
    if ix is not None:
        return ix
    est = index.build_estimate(client, level)
    if confirm_large or est <= min(UNASKED_INDEX_MAX_BYTES, max_bytes):
        ix = index.get_index(client, level, confirm_large, max_bytes=max_bytes)
        if not isinstance(ix, dict):
            return ix
    notes.append(f"extent_um was not computed: it needs the feature index of zoom {level.zoom} "
                 f"(about {est / 1e6:,.0f} MB of geometry, read once). A call with bbox_um builds it.")
    return None


def _distinct_links(client: CatalogClient, dataset_id: str, sel: dict) -> int | None:
    """The distinct non-null values of the link tag among the selected features (from the skeleton);
    ``None`` when the dataset has no link."""
    import pyarrow.compute as pc

    link = index.link_for(client, dataset_id, sel["tag_keys"])
    if not link:
        return None
    rows = sel["skeleton"]
    first = np.unique(rows["feature_id"].to_numpy(), return_index=True)[1]
    values = pc.map_lookup(rows["tags"], link["tag"], "first").take(first).to_pylist()
    return len({v for v in values if v is not None})


def _extent(ix, dims: int, has_geom: np.ndarray) -> list[float] | None:
    """The span of the vertex centroids of the features that have vertices, micrometres (2 decimals)."""
    if not has_geom.any():
        return None
    cols = [ix[f"c{a}_um"].to_numpy(zero_copy_only=False)[has_geom] for a in "xyz"[:dims]]
    return [round(float(v), 2) for v in (*(c.min() for c in cols), *(c.max() for c in cols))]


def _empty_region(box, mode: str, dims: int, extent, bounds) -> list[str]:
    """Why a region that holds no feature holds none, from where the data is."""
    if extent is None:
        return []
    span_of = extent if mode == "centroid" else bounds or extent
    axes = "xyz"[:dims]
    outside = any(box[d + dims] < span_of[d] or box[d] > span_of[d + dims] for d in range(dims))
    span = ", ".join(f"{a} {extent[d]}..{extent[d + dims]}" for d, a in enumerate(axes))
    if outside:
        return [f"The box lies outside the data. Feature centroids span {span} µm. "
                "bbox_um must be micrometres, not pixels."]
    what = "centroid falls in" if mode == "centroid" else "bounding box overlaps"
    return [f"No {what} the box: that region holds no features (e.g. a gap in the tissue). "
            f"Feature centroids span {span} µm."]


def _groups(client: CatalogClient, level, sel: dict, group_by: str,
            confirm_large: bool = False) -> tuple[dict, list[str]] | dict:
    """``({value: n_features}, notes)`` of the selected features by a tag key, else by a column of the first
    attribute table (wide layout, through the link). At most ``MAX_GROUPS`` values, the largest first. The
    attribute table's read is gated (``needs_confirmation`` result returned as is)."""
    import pyarrow.compute as pc

    tag_keys = sel["tag_keys"]
    if group_by in tag_keys:
        rows = sel["skeleton"]
        first = np.unique(rows["feature_id"].to_numpy(), return_index=True)[1]
        counts = {}
        for v in pc.map_lookup(rows["tags"], group_by, "first").take(first).to_pylist():
            counts["(none)" if v is None else str(v)] = counts.get("(none)" if v is None else str(v), 0) + 1
    else:
        counts = _attribute_groups(client, level, sel, group_by, confirm_large)
        if isinstance(counts.get("status"), str):   # a count is an int: this is the refusal
            return counts
    order = sorted(counts.items(), key=lambda kv: -kv[1])
    notes = [f"groups shows the {MAX_GROUPS} largest of {len(order)} values."] if len(order) > MAX_GROUPS else []
    return dict(order[:MAX_GROUPS]), notes


def _wide_column(client: CatalogClient, dataset_id: str, column: str) -> bool:
    """Whether the dataset's first attribute table is wide and lists ``column``."""
    stores = tools.facet_assets(client, dataset_id)
    return bool(stores) and stores[0]["layout"] == "wide" and column in stores[0]["columns"]


def _no_group(dataset_id: str, column: str, tag_keys: list[str]) -> ValueError:
    """The error for a ``group_by`` that is neither a tag key nor a column of a wide attribute table."""
    return ValueError(
        f"tags has no key {column!r} in {dataset_id}; available keys: {', '.join(tag_keys) or '(none)'}. "
        "group_by also takes a column of a wide attribute table; for other per-cell attributes use query_facets.")


def _attribute_groups(client: CatalogClient, level, sel: dict, column: str,
                      confirm_large: bool = False) -> dict[str, int] | dict:
    """Features per value of ``column`` of the wide attribute table, joined on the link. A link value shared by
    several table rows takes the first row by that column. The link column and ``column`` are gated; a refusal
    is returned as the ``needs_confirmation`` dict."""
    import pyarrow as pa

    from . import sandbox

    if not _wide_column(client, level.dataset_id, column):
        raise _no_group(level.dataset_id, column, sel["tag_keys"])
    attrs = tools.attribute_views(client, level.dataset_id, {"tables": {"features"}, "ctes": set()},
                                  sel["tag_keys"], join=True, columns={column.lower()}, confirm_large=confirm_large)
    if attrs.get("status") == "needs_confirmation":
        return attrs
    link = attrs["link"]
    if attrs["types"] is None or column not in attrs["types"] or not link:
        raise ValueError(f"{level.dataset_id}: {column!r} cannot be grouped by: "
                         + ("the attribute table could not be read" if attrs["types"] is None else
                            "that column is not in the table" if column not in attrs["types"] else
                            "no tag of the features names a column of the attribute table") + ".")
    q = lambda name: '"' + str(name).replace('"', '""') + '"'   # noqa: E731
    views, views_sql, allow = tools.in_place_views(client, level, attrs)
    con = sandbox.open_views(views, allow=allow, views_sql=views_sql)
    try:
        con.register("selected", pa.table({"feature_id": pa.array(sel["ids"], pa.int64())}))
        rows = con.execute(
            "SELECT a.g, count(*) FROM (SELECT feature_id, min(link) AS link FROM features "
            "WHERE feature_id IN (SELECT feature_id FROM selected) GROUP BY feature_id) f "
            f"LEFT JOIN (SELECT DISTINCT ON ({q(link['column'])}) {q(link['column'])} AS k, {q(column)} AS g "
            f"FROM facets ORDER BY {q(link['column'])}, {q(column)}) a ON f.link = a.k GROUP BY a.g").fetchall()
    finally:
        cost.close(con)
    return {"(none)" if g is None else str(g): int(n) for g, n in rows}

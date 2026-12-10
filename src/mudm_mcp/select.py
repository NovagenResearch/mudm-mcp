"""Selecting the features of one level, by id, by an attribute expression and by a region (combined with AND),
and ``get_geometry``: the geometry of a selection only, read from the leaves that hold selected features.

A selection starts from the level's skeleton (``skeleton.load_skeleton``). ``where`` is agent SQL: it runs only in
the sandbox, over the views ``query`` builds in place (``tools.in_place_views``: ``features f``, left-joined to
``facets fa`` on the link only when the expression uses ``fa``). A region is tested against the level's feature
index (``index.get_index``). Every ``needs_confirmation`` result (skeleton, index, geometry) is returned, never
raised.

``tools`` is imported inside the functions that need it, as in ``levels``, so that ``tools`` can import this module.
"""
from __future__ import annotations

import hashlib
import json
import math
import operator
from typing import TYPE_CHECKING

import numpy as np

from . import cost, index, levels, sandbox, skeleton
from .catalog_client import CatalogClient
from .levels import Level

if TYPE_CHECKING:
    import pyarrow as pa

MODES = ("centroid", "intersects")
MAX_FEATURES = 200               # features listed in one get_geometry response
RESPONSE_BUDGET_CHARS = 20_000 - cost.RESERVE_CHARS   # characters of JSON one get_geometry response may take, leaving room for the server's cost block
FEATURES_BUDGET_CHARS = 14_000   # at most this much of it for the feature list, which gets what the rest leaves
MAX_SAVED_COLUMNS = 60           # column names listed for a saved file
MAX_COLUMN_NAME_CHARS = 60       # characters of each listed name (cut as sandbox.jsonable cuts strings)
WHERE_HELP = "where must be one boolean SQL expression over features (alias f) and facets (alias fa)"
REGION_NOTE = ("The region was tested against geometry at zoom {zoom}; boxes and centroids can differ at finer "
               "levels (zoom {finest} is full resolution), so the selection is approximate.")
FRAGMENT_COLUMNS = ("feature_id", "link", "tile_x", "tile_y", "tile_d", "geom_type", "tags", "positions", "indices",
                    "ring_lengths")


def check_bbox(bbox_um, dims: int) -> list[float] | None:
    """``bbox_um`` as floats in micrometres: ``[xmin, ymin, xmax, ymax]`` for 2D, ``[xmin, ymin, zmin, xmax, ymax,
    zmax]`` for 3D, finite, each min at most its max. ``None`` stays ``None``; anything else is a ``ValueError``
    that states the expected form."""
    if bbox_um is None:
        return None
    axes = "xyz"[:dims]
    order = [f"{a}min <= {a}max" for a in axes]
    usage = (f"bbox_um must be [{', '.join([f'{a}min' for a in axes] + [f'{a}max' for a in axes])}] in micrometres "
             f"with {', '.join(order[:-1])} and {order[-1]}")
    try:
        box = [float(v) for v in bbox_um]
    except (TypeError, ValueError):
        raise ValueError(f"{usage}; got {bbox_um!r}") from None
    if len(box) != 2 * dims or not all(map(math.isfinite, box)) or any(box[i] > box[i + dims] for i in range(dims)):
        raise ValueError(f"{usage}; got {bbox_um!r}")
    return box


def select_features(client: CatalogClient, level: Level, feature_ids=None, where: str | None = None,
                    bbox_um=None, mode: str | None = None, confirm_large: bool = False) -> dict:
    """The features of ``level`` that match every selection argument given; with none given, every feature.

    ``feature_ids``: the ids to keep (ids the level does not hold are ignored; an empty list selects none).
    ``where``: one SQL boolean expression over ``features`` (alias ``f``) left-joined to the first attribute table
    ``facets`` (alias ``fa``) on the link, run in the sandbox as ``SELECT DISTINCT f.feature_id FROM ... WHERE
    (<where>)``. The join is made only when the expression uses ``fa`` (``_where_ids``); without a link there is
    no join and an expression that uses ``fa`` is a ``ValueError``.
    ``bbox_um`` (``check_bbox``): the features whose vertex centroid lies in the box (``mode="centroid"``, the 2D
    default) or whose bounding box overlaps it (``"intersects"``, the 3D default), from the level's feature index.

    Returns ``{"ids", "skeleton", "index", "mode", "level", "notes", "region", "tag_keys"}``: the selected ids
    (sorted int64) and their skeleton rows; the level's whole feature index when ``bbox_um`` needed it, else
    ``None``; the region mode (``None`` without a box); the level report and the sentences for a ``note``
    (``skeleton.describe_level``'s, then the caveat of a 3D region below full resolution); ``{"bbox_um", "mode",
    "zoom"}`` or ``None``; and the tag keys the link is resolved from. Arguments are checked before anything is
    read; a ``needs_confirmation`` result of the skeleton, the index or the attribute table is returned as is."""
    import pyarrow as pa
    import pyarrow.compute as pc

    box = check_bbox(bbox_um, level.dims)
    chosen = check_mode(mode, level.dims)
    wanted = _check_ids(feature_ids)
    expr = _check_where(where)
    sk = skeleton.load_skeleton(client, level, confirm_large)
    if isinstance(sk, dict):
        return sk
    ix = region = None
    if box is not None:
        ix = index.get_index(client, level, confirm_large)
        if isinstance(ix, dict):
            return ix
        region = {"bbox_um": box, "mode": chosen, "zoom": level.zoom}
    report, sentence = skeleton.describe_level(level, sk)
    notes = [sentence] if sentence else []
    tag_keys = skeleton.tag_keys(sk)
    ids = np.unique(sk["feature_id"].to_numpy()).astype(np.int64)
    if wanted is not None:
        ids = np.intersect1d(ids, wanted)
    if expr is not None:
        found = _where_ids(client, level, tag_keys, expr, confirm_large)
        if isinstance(found, dict):   # an attribute read that needs confirmation
            return found
        ids = np.intersect1d(ids, found)
    if box is not None:
        ids = np.intersect1d(ids, _in_region(ix, box, chosen, level.dims))
        if level.dims == 3 and level.zoom < level.finest:
            notes.append(REGION_NOTE.format(zoom=level.zoom, finest=level.finest))
    rows = sk.filter(pc.is_in(sk["feature_id"], value_set=pa.array(ids, sk.schema.field("feature_id").type)))
    return {"ids": ids, "skeleton": rows, "index": ix, "mode": chosen if box is not None else None,
            "level": report, "notes": notes, "region": region, "tag_keys": tag_keys}


def get_geometry(client: CatalogClient, dataset_id: str, feature_ids=None, where: str | None = None, bbox_um=None,
                 mode: str | None = None, zoom: int | str | None = None, layer: str | None = None,
                 max_features: int = 20, save: bool = False, confirm_large: bool = False) -> dict:
    """The geometry of the features ``select_features`` selects at one level (``levels.open_level``: ``zoom``
    defaults to the layer's coarsest), read only from the leaves that hold them (the downloaded copy when the
    level is downloaded).

    A level read in place is gated (``levels.gate``) on the geometry bytes of those leaves
    (``levels.geometry_bytes``) plus their footer bytes, which are read again (from ``levels.footer_table``;
    geometry alone when it is absent); a downloaded level is read from disk without the gate. Returns ``{"status":
    "ok", "dataset", "zoom", "layer", "level", "n_selected", "n_distinct_links", "n_returned", "features", "totals",
    "units", "truncated"[, "region"][, "saved"], "note"}``, at most 20,000 characters of JSON. ``features`` (by
    feature id, at most ``max_features``, clamped to 1..200, and at most the characters the rest of the response
    leaves, up to 14,000) has one entry per feature, a split feature included:
    ``feature_id``, ``link`` (typed as ``query`` shows it), ``geom_type``, ``n_rows`` (stored fragments),
    ``n_vertices``, ``n_triangles``, ``n_bytes``, ``bbox_um`` and ``centroid_um`` (micrometres; ``None`` without
    vertices) and ``tags``. ``totals`` cover the whole selection; ``n_distinct_links`` counts the distinct link
    values among the selected features (``None`` without a link).

    ``save=True`` also writes ``<cache>/<id>/exports/<zoom>_<hash>.parquet``: one row per stored fragment
    (``FRAGMENT_COLUMNS``: ``tags`` is the stored map, where many datasets keep their labels; ``ring_lengths``
    when the leaves have it; vertices in stored units) and, for a wide attribute table, every column of the linked
    row (a long one is not joined; a name the file already has gets the prefix ``fa_``). When several attribute
    rows share a link value, the first by the link column and then every other column in table order is used,
    and the note says how many selected features that concerns. Its metadata names the dataset, revision, zoom,
    layer, dims, vertex unit and ``um_per_unit``; the hash covers the revision, zoom, layer and selected ids.
    ``saved`` gives its ``path``, ``n_rows``, ``bytes``, ``columns`` (the first 60 names, each cut at 60
    characters; the note says what was cut), ``n_columns`` and ``read_with``, a two-line snippet."""
    max_features = max(1, min(int(max_features), MAX_FEATURES))
    level = levels.open_level(client, dataset_id, zoom, layer)
    sel = select_features(client, level, feature_ids, where, bbox_um, mode, confirm_large)
    if sel.get("status") == "needs_confirmation":
        return sel
    ids, notes = sel["ids"], list(sel["notes"])
    head = {"dataset": dataset_id, "zoom": level.zoom, "layer": level.layer, "level": sel["level"],
            "n_selected": int(len(ids))}
    held = set(sel["skeleton"]["part"].to_pylist())
    parts = [p for p in level.parts if p in held]
    linked = _linked(client, level, sel["tag_keys"], ids, save, confirm_large)   # before the geometry is fetched
    if isinstance(linked, dict):
        return {**linked, **head, "note": " ".join(notes) or None}
    attrs, links, attributes = linked
    frags, refused = fetch_fragments(client, level, parts, ids, save, confirm_large)
    if refused is not None:
        return {**refused, **head, "note": " ".join(notes) or None}

    dims = level.dims
    frag_ids = frags["feature_id"].to_numpy().astype(np.int64) if frags is not None else np.zeros(0, np.int64)
    # batch by batch, as the index build does: a column is never combined, so it may hold more than 2 GiB
    stats = index._concat([index.row_stats(b.column("positions"), b.column("indices"), dims)
                           for b in (frags.to_batches() if frags is not None else [])], dims)
    agg = index.per_feature(frag_ids, stats, dims, float(level.units["um_per_unit"]))
    first_frag = np.unique(frag_ids, return_index=True)[1]
    geom = frags["geom_type"].to_numpy()[first_frag] if frags is not None else []
    link_of = dict(zip(links["feature_id"].to_pylist(), links["link"].to_pylist())) if links is not None else {}
    tags_of = _first_tags(sel["skeleton"])
    if not len(ids):
        notes.append(f"No feature of zoom {level.zoom} matches the selection.")
    if attrs["store"] and attrs["types"] is None:
        notes.append(f"The attribute table could not be read ({attrs['error']}), so this call has no link key.")
    repeated = int((attributes["n_rows"].to_numpy() > 1).sum()) if attributes is not None else 0
    if repeated:
        notes.append(f"{repeated:,} selected feature{'' if repeated == 1 else 's'} had more than one attribute row "
                     f"for {'its' if repeated == 1 else 'their'} link value; the saved file takes the first, by the "
                     "link column and then the other columns in table order.")
    saved = None
    if save and frags is None:
        notes.append("Nothing was saved: the selection is empty.")
    elif save:
        saved, cut = _save(client, level, frags, links, attributes, ids)
        notes += [cut] if cut else []

    def truncation(n_listed: int, budget: int) -> str:
        return (f"features lists the first {n_listed:,} of {len(ids):,} selected features by feature_id "
                f"(max_features {max_features}, about {budget:,} characters); totals cover all of them."
                + ("" if save else " save=true writes every one to a file."))

    # Everything but the feature list first, with the longest values its counts and note can take; the list gets
    # what that leaves. Measured as json.dumps renders it, never shorter than the compact JSON a host receives.
    out = {"status": "ok", **head,
           "n_distinct_links": len({v for v in link_of.values() if v is not None}) if links is not None else None,
           "n_returned": len(ids), "features": [],
           "totals": {k: int(agg[k].sum()) for k in ("n_vertices", "n_triangles", "n_bytes")},
           "units": level.units, "truncated": False}
    if sel["region"] is not None:
        out["region"] = sel["region"]
    if save:
        out["saved"] = saved
    out["note"] = " ".join([*notes, truncation(len(ids), FEATURES_BUDGET_CHARS)])
    budget = max(0, min(FEATURES_BUDGET_CHARS, RESPONSE_BUDGET_CHARS - len(json.dumps(out))))
    feats, used = [], 0
    for i, fid in enumerate(agg["feature_id"][:max_features].tolist()):
        has = agg["n_vertices"][i] > 0
        feat = {"feature_id": fid, "link": sandbox.jsonable(link_of.get(fid)), "geom_type": int(geom[i]),
                **{k: int(agg[k][i]) for k in ("n_rows", "n_vertices", "n_triangles", "n_bytes")},
                "bbox_um": _um(*agg["mins"][i], *agg["maxs"][i]) if has else None,
                "centroid_um": _um(*agg["centroid"][i]) if has else None,
                "tags": sandbox.jsonable(tags_of(fid))}
        used += len(json.dumps(feat)) + 2   # and the ", " before the next entry
        if used > budget:
            break
        feats.append(feat)
    truncated = len(feats) < len(ids)
    if truncated:
        notes.append(truncation(len(feats), budget))
    out.update(n_returned=len(feats), features=feats, truncated=truncated, note=" ".join(notes) or None)
    return out


def fetch_fragments(client: CatalogClient, level: Level, parts: list[str], ids: np.ndarray, tags: bool = False,
                    confirm_large: bool = False) -> tuple[pa.Table | None, dict | None]:
    """``(fragments, refused)``: every stored row of ``ids`` in ``parts`` (``_read_fragments``), behind the size
    gate every geometry fetch of selected features passes through. ``fragments`` is ``None`` without ``parts``.
    A level read in place is gated (``levels.gate``) on the geometry bytes of ``parts`` plus their footer bytes,
    which are read again (from ``levels.footer_table``; geometry alone when it is absent); then ``refused`` is the
    ``needs_confirmation`` result with ``n_files``. A downloaded level is read from disk without the gate."""
    if not parts:
        return None, None
    if level.local:
        frags = _read_fragments(level, parts, ids, tags)
        cost.add(0, "cache")
        return frags, None
    est = (sum(levels.geometry_bytes(client, level, parts).values())
           + _part_bytes(client, level, parts, "footer_bytes"))
    refused = levels.gate(est, confirm_large, what=_what(level, len(ids), len(parts)), options=_cheaper(client, level))
    if refused is not None:
        return None, {**refused, "n_files": len(parts)}
    frags = _read_fragments(level, parts, ids, tags)
    cost.add(est + _part_bytes(client, level, parts, "cheap_bytes"), "remote", estimated=True)
    return frags, None


def check_mode(mode, dims: int) -> str:
    if mode is None or (isinstance(mode, str) and not mode.strip()):
        return "intersects" if dims == 3 else "centroid"
    chosen = str(mode).strip().lower()
    if chosen not in MODES:
        raise ValueError(f"mode must be 'centroid' or 'intersects'; got {mode!r}")
    return chosen


def _check_ids(feature_ids) -> np.ndarray | None:
    """Sorted unique int64 ids, or ``None`` when none were given (an empty list is an empty selection)."""
    if feature_ids is None:
        return None
    values = [feature_ids] if isinstance(feature_ids, (int, str, np.integer)) else feature_ids
    try:
        return np.unique(np.array([int(v) if isinstance(v, str) else operator.index(v) for v in values], np.int64))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"feature_ids must be a list of integer feature ids; got {repr(feature_ids)[:100]}") from None


def _check_where(where) -> str | None:
    """``where`` stripped, when the parser reads it as exactly one expression (nothing runs); else ``ValueError``.
    Its type is checked in the sandbox (``_where_ids``)."""
    import duckdb  # lazy

    if where is None:
        return None
    text = str(where).strip()
    if not text:
        raise ValueError(f"{WHERE_HELP}; got an empty string")
    try:
        duckdb.SQLExpression(text)
    except duckdb.Error as exc:
        raise ValueError(f"{WHERE_HELP}: {str(exc).splitlines()[0]}") from None
    return text


def _ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def _where_ids(client: CatalogClient, level: Level, tag_keys: list[str], expr: str,
               confirm_large: bool = False) -> np.ndarray | dict:
    """The ids of the features for which ``expr`` holds. It runs only in the sandbox, over the views ``query``
    builds in place, after the single-SELECT check of ``run_select`` and a check that it is BOOLEAN. It is bound
    over ``features f`` alone first; only when that fails on the table ``fa`` (and the dataset has a link) is it
    bound again with the attribute table joined, so an expression that does not use ``fa`` never reads it. The
    attribute table is gated on the link column and the columns ``expr`` names; a refusal is returned as is."""
    from . import tools  # lazy, see the module docstring

    refs = tools.sql_references(f"SELECT DISTINCT f.feature_id FROM features f WHERE ({expr}\n)")
    found = _run_where(client, level, tag_keys, expr, refs, False, confirm_large)
    if found is None:   # expr uses fa
        found = _run_where(client, level, tag_keys, expr, refs, True, confirm_large)
    return found


def _run_where(client: CatalogClient, level: Level, tag_keys: list[str], expr: str, refs: dict | None,
               join: bool, confirm_large: bool = False) -> np.ndarray | dict | None:
    """``_where_ids`` with or without the attribute table joined on the link; ``None`` when, without the join,
    the expression fails to bind only because it uses ``fa`` and the dataset has a link; the ``needs_confirmation``
    result of the attribute gate when that refuses."""
    import duckdb  # lazy

    from . import tools  # lazy, see the module docstring

    columns = tools.sql_columns(f"SELECT DISTINCT f.feature_id FROM features f WHERE ({expr}\n)")
    attrs = tools.attribute_views(client, level.dataset_id, refs, tag_keys, join=join, columns=columns,
                                  confirm_large=confirm_large)
    if attrs.get("status") == "needs_confirmation":
        return attrs
    link = attrs["link"] if join else None
    source = "features f" + (f" LEFT JOIN facets fa ON f.link = fa.{_ident(link['column'])}" if link else "")
    views, views_sql, allow = tools.in_place_views(client, level, attrs)
    if attrs["queried"]:
        cost.add(None, "remote")   # the fallback figure, used when the call is not measured over HTTP
    found, kind = None, None
    con = sandbox.open_views(views, allow=allow, views_sql=views_sql)
    try:
        try:   # the newline ends a trailing -- comment before the closing parenthesis
            sql = sandbox.single_select(con, f"SELECT DISTINCT f.feature_id FROM {source} WHERE ({expr}\n)")
            probe = sandbox.single_select(con, f"SELECT ({expr}\n) AS w FROM {source} LIMIT 0")
        except ValueError as exc:
            raise ValueError(f"{WHERE_HELP}: {exc}") from None
        try:
            kind = str(con.sql(probe).types[0])
            if kind == "BOOLEAN":
                found = con.execute(sql).fetchnumpy()["feature_id"]
        except (duckdb.BinderException, duckdb.CatalogException) as exc:
            first = str(exc).split("\n", 1)[0]
            if not join and 'table "fa"' in first.lower():
                if attrs["link"]:
                    return None
                raise _no_link(level.dataset_id, attrs) from None
            raise ValueError(f"{WHERE_HELP}: {first}") from None
    finally:
        cost.close(con)
    if found is None:
        raise ValueError(f"{WHERE_HELP}; this one is {kind}, not BOOLEAN")
    return np.asarray(found, np.int64)


def _no_link(dataset_id: str, attrs: dict) -> ValueError:
    why = ("it has no attribute table" if not attrs["store"] else
           f"its attribute table could not be read: {attrs['error']}" if attrs["types"] is None else
           "no key of its tags names a column of its attribute table")
    return ValueError(f"{dataset_id} has no attribute table linked to its features ({why}), so where cannot use fa; "
                      "filter on f instead, for example f.tags['<key>'] = '<value>'.")


def _in_region(ix: pa.Table, box: list[float], mode: str, dims: int) -> np.ndarray:
    """The ids of the index rows in ``box``: by vertex centroid, or by bounding-box overlap. A feature without
    vertices (null coordinates) is never in a region."""
    inside = np.ones(ix.num_rows, bool)
    for d, a in enumerate("xyz"[:dims]):
        lo, hi = box[d], box[d + dims]
        if mode == "centroid":
            c = ix[f"c{a}_um"].to_numpy()
            inside &= (c >= lo) & (c <= hi)
        else:
            inside &= (ix[f"{a}min_um"].to_numpy() <= hi) & (ix[f"{a}max_um"].to_numpy() >= lo)
    return ix["feature_id"].to_numpy()[inside].astype(np.int64)


def _what(level: Level, n: int, n_parts: int) -> str:
    return (f"the geometry of the {n:,} selected feature{'' if n == 1 else 's'} at zoom {level.zoom} of "
            f"{level.dataset_id} (the {levels.files_phrase(n_parts)} that hold them)")


def _cheaper(client: CatalogClient, level: Level) -> list[str]:
    coarser = [str(z) for z, _ in levels.coarser_levels(client, level)]
    return ([f"a coarser level (zoom {', '.join(coarser)})"] if coarser else []) + \
        ["a smaller selection (fewer feature_ids, a narrower where or bbox_um)"]


def _read_fragments(level: Level, parts: list[str], ids: np.ndarray, tags: bool = False) -> pa.Table:
    """Every stored row of the selected ``ids`` in ``parts``: ``feature_id``, ``tile_x``, ``tile_y``, ``tile_d``
    (null in 2D), ``geom_type``, ``tags`` (only when asked; null when the leaves have none), ``positions``,
    ``indices`` (null when the leaves have none) and ``ring_lengths`` when the leaves have it, ordered by feature
    id, then leaf and row. One DuckDB scan of those leaves only (over HTTP, range requests for these columns); an
    unreadable leaf is a ``ValueError`` naming it. Binary and text come back with 64-bit offsets
    (``large_binary``, ``large_string``), so one record batch may hold more than 2 GiB of geometry."""
    import duckdb  # lazy
    import pyarrow as pa

    src = dict(zip(level.parts, level.sources))
    files = [src[p] for p in parts]
    con = levels.connect(level)
    try:
        con.execute("SET arrow_large_buffer_size=true")
        have = {r[0] for r in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet({levels.sql_literal(files[0])}, hive_partitioning=false)").fetchall()}
        cols = ["feature_id", "tile_x", "tile_y", "tile_d" if "tile_d" in have else "NULL::USMALLINT AS tile_d",
                "geom_type", *([("tags" if "tags" in have else "NULL::MAP(VARCHAR, VARCHAR) AS tags")] if tags else []),
                "positions", "indices" if "indices" in have else "NULL::BLOB AS indices",
                *(["ring_lengths"] if "ring_lengths" in have else [])]
        con.register("selected", pa.table({"feature_id": pa.array(ids, pa.int64())}))
        listed = "[" + ", ".join(map(levels.sql_literal, files)) + "]"
        return con.sql(f"SELECT {', '.join(cols)} FROM read_parquet({listed}, filename=true, file_row_number=true, "
                       "hive_partitioning=false) WHERE feature_id IN (SELECT feature_id FROM selected) "
                       "ORDER BY feature_id, filename, file_row_number").to_arrow_table()
    except duckdb.Error as exc:
        raise levels.unreadable(level, exc) from exc
    finally:
        cost.close(con)


def _part_bytes(client: CatalogClient, level: Level, parts: list[str], column: str) -> int:
    """The sum of one ``levels.FOOTER_COLUMNS`` byte count over ``parts``, from the cached ``levels.footer_table``
    (written with the skeleton); 0 when the level has none."""
    footers = levels.footer_table(client, level)
    if footers is None:
        return 0
    wanted = set(parts)
    return sum(n for p, n in zip(footers["part"].to_pylist(), footers[column].to_pylist()) if p in wanted)


def _linked(client: CatalogClient, level: Level, tag_keys: list[str], ids: np.ndarray,
            attributes: bool, confirm_large: bool = False) -> tuple[dict, pa.Table | None, pa.Table | None] | dict:
    """``(attrs, links, rows)`` for the selected ``ids``, read through the views ``query`` builds: ``attrs`` from
    ``tools.attribute_views``; ``links`` (``feature_id``, ``link``) each selected feature's link value as ``query``
    shows it, ``None`` without a link; ``rows`` (``feature_id``, ``attributes``: a struct of every column of the
    linked row, ``n_rows``: how many rows of the table have that link value), only with ``attributes`` and a wide
    first attribute table, else ``None``. Of the rows sharing a link value, the first by the link column and then
    every other column in table order is linked, so the same table always gives the same row. A wide table read
    for ``attributes`` is gated on every column; a refusal is returned alone, as the ``needs_confirmation`` dict."""
    import pyarrow as pa  # lazy

    from . import tools  # lazy, see the module docstring

    stores = tools.facet_assets(client, level.dataset_id)
    wide = attributes and bool(stores) and stores[0].get("layout") == "wide"   # only a wide table is joined
    attrs = tools.attribute_views(client, level.dataset_id, {"tables": {"features"}, "ctes": set()}, tag_keys,
                                  join=wide, columns=None if wide else set(), confirm_large=confirm_large)
    if attrs.get("status") == "needs_confirmation":
        return attrs
    link = attrs["link"]
    if not link:
        return attrs, None, None
    views, views_sql, allow = tools.in_place_views(client, level, attrs)
    rows = None
    con = sandbox.open_views(views, allow=allow, views_sql=views_sql)
    try:
        con.register("selected", pa.table({"feature_id": pa.array(ids, pa.int64())}))
        per_feature = ("SELECT feature_id, min(link) AS link FROM features "
                       "WHERE feature_id IN (SELECT feature_id FROM selected) GROUP BY feature_id")
        links = con.sql(per_feature + " ORDER BY feature_id").to_arrow_table()
        if attributes and attrs["store"].get("layout") == "wide":
            key = f"fa.{_ident(link['column'])}"
            order = ", ".join([key, *(f"fa.{_ident(c)}" for c in attrs["types"] if c != link["column"])])
            cost.add(None, "remote")   # the fallback figure, used when the call is not measured over HTTP
            rows = con.sql(f"SELECT l.feature_id, a.attributes, a.n_rows FROM ({per_feature}) l JOIN "
                           f"(SELECT DISTINCT ON ({key}) {key} AS key, fa AS attributes, "
                           f"count(*) OVER (PARTITION BY {key}) AS n_rows FROM facets fa ORDER BY {order}) a "
                           "ON l.link = a.key ORDER BY l.feature_id").to_arrow_table()
    finally:
        cost.close(con)
    return attrs, links, rows


def _first_tags(rows: pa.Table):
    """``fid -> tags`` (a dict) of the first skeleton row of each feature in ``rows``."""
    ids, first = np.unique(rows["feature_id"].to_numpy(), return_index=True)

    def tags_of(fid: int) -> dict:
        at = int(np.searchsorted(ids, fid))
        if at == len(ids) or ids[at] != fid:
            return {}
        return dict(rows["tags"][int(first[at])].as_py() or [])
    return tags_of


def _um(*values: float) -> list[float]:
    return [round(float(v), 3) for v in values]


def _align(keys: np.ndarray, values, wanted: np.ndarray):
    """``values[k]`` for each key in ``wanted`` (``keys`` sorted, ``values`` aligned with them); null where a key
    is absent."""
    import pyarrow as pa  # lazy

    if not len(keys):
        return pa.nulls(len(wanted), values.type)
    at = np.minimum(np.searchsorted(keys, wanted), len(keys) - 1)
    return values.take(pa.array(at, pa.int64(), mask=keys[at] != wanted))


def _save(client: CatalogClient, level: Level, frags: pa.Table, links: pa.Table | None,
          attributes: pa.Table | None, ids: np.ndarray) -> tuple[dict, str | None]:
    """Write the fragments of the selection to the exports directory (see ``get_geometry``). Returns the
    ``saved`` report and the sentence for the note that says what its ``columns`` list cut (``None`` if nothing).
    The fragment columns are written as read, chunk by chunk, never combined into one array."""
    import pyarrow as pa  # lazy

    fids = frags["feature_id"].to_numpy().astype(np.int64)
    columns = {c: frags[c] for c in FRAGMENT_COLUMNS if c in frags.column_names}
    columns["link"] = (_align(links["feature_id"].to_numpy().astype(np.int64), links["link"], fids)
                       if links is not None else pa.nulls(len(fids), pa.string()))
    table = pa.table({c: columns[c] for c in FRAGMENT_COLUMNS if c in columns})
    if attributes is not None:
        linked = _align(attributes["feature_id"].to_numpy().astype(np.int64), attributes["attributes"], fids)
        for field, values in zip(linked.type, linked.flatten()):
            name = field.name if field.name not in table.column_names else f"fa_{field.name}"
            if name not in table.column_names:
                table = table.append_column(name, values)
    meta = {"mudm:dataset": level.dataset_id, "mudm:revision": level.revision, "mudm:zoom": str(level.zoom),
            "mudm:dims": str(level.dims), "mudm:vertex_unit": str(level.units["vertex_unit"]),
            "mudm:um_per_unit": str(float(level.units["um_per_unit"]))}
    if level.layer:
        meta["mudm:layer"] = level.layer
    key = json.dumps([level.revision, level.zoom, level.layer, ids.tolist()], separators=(",", ":"))
    path = (levels.dataset_cache_dir(client, level.dataset_id) / "exports"
            / f"{level.zoom}_{hashlib.sha256(key.encode()).hexdigest()[:12]}.parquet")
    levels.write_atomic(table.replace_schema_metadata(meta), path)
    names = table.column_names
    listed = names[:MAX_SAVED_COLUMNS]
    cut = ([f"lists the first {len(listed)} of {len(names)} columns"] if len(names) > len(listed) else []) + \
        ([f"cuts names longer than {MAX_COLUMN_NAME_CHARS} characters"]
         if any(len(n) > MAX_COLUMN_NAME_CHARS for n in listed) else [])
    report = {"path": str(path), "n_rows": table.num_rows, "bytes": path.stat().st_size,
              "columns": [sandbox.jsonable(n, MAX_COLUMN_NAME_CHARS) for n in listed], "n_columns": len(names),
              "read_with": (f"import numpy as np, pyarrow.parquet as pq; t = pq.read_table({str(path)!r})\n"
                            f"xyz_um = np.frombuffer(t['positions'][0].as_py(), '<f4').reshape(-1, {level.dims}) * "
                            f"{float(level.units['um_per_unit']):g}  # row 0's vertices, micrometres")}
    return report, (f"saved.columns {' and '.join(cut)}; the file has every column under its full name."
                    if cut else None)

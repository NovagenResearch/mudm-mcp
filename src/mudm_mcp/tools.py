"""The mudm-mcp tool implementations — thin, JSON-returning functions over CatalogClient + geometry.

Discovery/understanding tools (`search_datasets`, `describe_dataset`, `get_access`) are pure reads of the
static muDM catalog. Every response is kept small (bounded lists, counts instead of enumerations) so it
fits an MCP host's output budget.
"""
from __future__ import annotations

import contextvars
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .catalog_client import CatalogClient
from .geometry import decode_geometry
from .sandbox import jsonable, open_sandbox, open_views, run_select
from .units import resolve_units

# Facet keys carried (as open metadata) on each catalog entry; "modality" maps to the entry's `kind`.
_FACET_KEYS = ("organism", "sex", "technique", "prep", "condition", "tissue")
_SUMMARY_KEYS = ("id", "label", "kind", "organism", "technique", "tissue", "feature_count")
_SEARCH_KEYS = ("id", "label", "summary", "organism", "technique", "tissue", "condition", "sex", "prep")
_DECODE_NOTE = ("features.parquet is muDM binary tile geometry (NOT GeoParquet/WKB): SQL cannot read its "
                "vertices. Select a region with bbox_um in count_features or get_geometry, read vertices with "
                "get_geometry, or decode with mudm_mcp.geometry.decode_geometry. Where describe_dataset lists "
                "bounding-box columns in an attribute table (x_min_um, y_min_um, x_max_um, y_max_um, x_center_um, "
                "y_center_um; in 3D also z_min_um, z_max_um, z_center_um; all in micrometres), SQL in "
                "query_facets can filter on them.")
# Common names people type that the catalog's Latin binomials do not contain.
_COMMON_NAMES = {"mus musculus": "mouse", "homo sapiens": "human",
                 "drosophila melanogaster": "fly fruit-fly fruitfly drosophila"}
MAX_LISTED = 30  # cap for attribute / column / tag-key lists in one response


def units_note(units: dict) -> str:
    if units["basis"].startswith("unknown"):
        return ("Vertex unit could not be determined; micrometres are assumed. Check coordinates against "
                "the dataset bounds. Not lon/lat.")
    if units["um_per_unit"] == 1.0:
        return "Vertices are stored in micrometres (image space, not lon/lat)."
    return (f"Vertices are stored in {units['vertex_unit']}s; multiply by {units['um_per_unit']:g} for "
            "micrometres (image space, not lon/lat). Tools taking *_um arguments convert for you.")


def _haystack(e: dict) -> str:
    hay = " ".join(str(e.get(k) or "") for k in _SEARCH_KEYS)
    hay = (hay + " " + " ".join(map(str, e.get("tags") or []))).lower()
    return hay + " " + _COMMON_NAMES.get(str(e.get("organism") or "").lower(), "")


MAX_SEARCH_LIMIT = 50
_OVERVIEW_KEYS = ("kind", "technique", "organism", "tissue")


def _overview(entries: list[dict], top: int = 12) -> dict:
    """Value counts of the main catalog facets over ``entries`` (largest first, ``top`` per facet)."""
    out = {}
    for key in _OVERVIEW_KEYS:
        counts: dict[str, int] = {}
        for e in entries:
            v = str(e.get(key) or "unspecified")
            counts[v] = counts.get(v, 0) + 1
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        out["modality" if key == "kind" else key] = dict(ranked[:top])
        if len(ranked) > top:
            out[("modality" if key == "kind" else key)]["(other values)"] = sum(n for _, n in ranked[top:])
    return out


def filter_entries(entries: list[dict], q: str = "", modality: str | None = None,
                   organism: str | None = None, technique: str | None = None,
                   tissue: str | None = None) -> list[dict]:
    """The catalog entries that match the ``search_datasets`` rules: every word of ``q`` occurs in the
    entry's text, and ``modality`` / ``technique`` / ``tissue`` / ``organism`` (Latin or common name)
    are case-insensitive substring filters. Shared by every tool that narrows the catalog."""
    tokens = str(q or "").lower().split()
    filters = {"kind": modality, "technique": technique, "tissue": tissue}
    filters = {k: str(v).lower() for k, v in filters.items() if v not in (None, "")}
    organism = str(organism or "").lower().strip()
    hits: list[dict] = []
    for e in entries:
        if any(v not in str(e.get(k) or "").lower() for k, v in filters.items()):
            continue
        if organism:
            latin = str(e.get("organism") or "").lower()
            if organism not in latin and organism not in _COMMON_NAMES.get(latin, "").split():
                continue
        if tokens:
            hay = _haystack(e)
            if not all(t in hay for t in tokens):
                continue
        hits.append(e)
    return hits


def search_datasets(client: CatalogClient, q: str = "", modality: str | None = None,
                    organism: str | None = None, technique: str | None = None, tissue: str | None = None,
                    limit: int = 25, offset: int = 0, sort: str = "featured") -> dict:
    """Find datasets. ``q`` is free text: every whitespace-separated word must occur (case-insensitive)
    in the id, label, summary, organism (Latin or common name), technique, tissue, condition or tags.
    ``modality`` ("2d"/"3d"), ``organism`` (Latin or common name), ``technique``, ``tissue`` are
    case-insensitive substring filters. Returns the total match ``count``, an ``overview`` (how the
    matches split by modality / technique / organism / tissue) and up to ``limit`` (max 50) summaries
    from ``offset``; ``sort`` is "featured" (default) or "size" (most features first)."""
    if str(sort).lower() not in ("featured", "size"):
        raise ValueError(f"sort must be 'featured' or 'size', got {sort!r}")
    entries = client.entries()
    hits = filter_entries(entries, q, modality, organism, technique, tissue)
    if str(sort).lower() == "size":
        hits.sort(key=lambda e: (-(e.get("feature_count") or 0), str(e.get("id"))))
    else:
        hits.sort(key=lambda e: (not e.get("featured"), str(e.get("id"))))
    limit = max(1, min(int(limit), MAX_SEARCH_LIMIT))
    offset = max(0, int(offset))
    shown = [{k: e.get(k) for k in _SUMMARY_KEYS} for e in hits[offset:offset + limit]]
    out: dict[str, Any] = {"count": len(hits), "returned": len(shown), "offset": offset, "datasets": shown}
    if hits:
        out["overview"] = _overview(hits)
        rest = len(hits) - offset - len(shown)
        if rest > 0:
            out["note"] = (f"{rest} more match: narrow the search, or page with offset={offset + len(shown)} "
                           f"(limit is at most {MAX_SEARCH_LIMIT}).")
    else:
        out["note"] = ("No dataset matches. Words in q must ALL occur and filters are substrings, so try "
                       "fewer or simpler terms. catalog_overview shows the values that exist. To find datasets by "
                       "what they contain (a gene, a marker, a cell type), use search_features.")
        out["catalog_overview"] = _overview(entries)
    return out


def _part_layer(part: str) -> str | None:
    """Layer from a leaf filename: 'zoom=9/cells_part_000.mu.parquet'→'cells'; bare 'part_061…'→None."""
    name = part.rsplit("/", 1)[-1]
    i = name.find("_part_")
    return name[:i] if i > 0 else None


def _part_zoom(part: str) -> int:
    return int(part.split("/", 1)[0].split("=", 1)[1])


def part_layers(parts: list[str]) -> list[str]:
    """Distinct layer prefixes found in the part names, in first-seen order (empty for unprefixed 3D parts)."""
    return list(dict.fromkeys(l for l in map(_part_layer, parts) if l))


def lod_table(client: CatalogClient, feat: dict, sample: int = 3) -> list[dict]:
    """Per-zoom ``{"zoom", "n_parts", "est_bytes"}`` for a features index (sizes sampled concurrently)."""
    by_zoom: dict[int, list[str]] = {}
    for p in feat["parts"]:
        by_zoom.setdefault(_part_zoom(p), []).append(p)
    zooms = sorted(by_zoom)
    with ThreadPoolExecutor(max_workers=8) as pool:
        sizes = list(pool.map(lambda z: client.estimate_bytes(feat["base"], by_zoom[z], sample), zooms))
    return [{"zoom": z, "n_parts": len(by_zoom[z]), "est_bytes": s} for z, s in zip(zooms, sizes)]


def _peek_part(client: CatalogClient, base: str, part: str) -> tuple[list[dict], list[str]]:
    """``(parquet columns, tag keys of the first row)`` of one leaf, reading only the footer + one small
    column chunk (works over HTTP range requests)."""
    import duckdb  # lazy

    from . import cost, levels  # lazy: as in the other functions here
    src = client.url(base, part).replace("'", "''")
    scan = f"read_parquet('{src}', hive_partitioning=false)"  # the file's own columns, not the zoom= dir
    con = duckdb.connect()
    try:
        if client.is_http:
            con.execute("INSTALL httpfs; LOAD httpfs")
            levels.prepare_http(con)
        cols = [{"name": r[0], "type": r[1]} for r in
                con.execute(f"DESCRIBE SELECT * FROM {scan}").fetchall()]
        keys: list[str] = []
        if any(c["name"] == "tags" for c in cols):
            row = con.execute(f"SELECT map_keys(tags) FROM {scan} LIMIT 1").fetchone()
            keys = [str(k) for k in (row[0] if row and row[0] else [])]
    finally:
        cost.close(con)
    return cols, keys


def facet_assets(client: CatalogClient, dataset_id: str, descriptor: dict | None = None) -> list[dict]:
    """The dataset's facet stores (per-cell / per-neuron attribute tables), each as
    ``{"name", "url", "layout", "key", "columns", "about"}`` with ``url`` absolute (or a local path).
    Read from the agent descriptor, else from the viewer descriptor (whose hrefs are relative)."""
    descriptor = descriptor if descriptor is not None else client.descriptor(dataset_id)
    assets = [a for a in descriptor.get("assets") or [] if a.get("role") == "facets"]
    rel_dir = None
    if not assets:
        found = client.viewer_descriptor(dataset_id)
        if found:
            rel_dir, assets = found[0], [a for a in found[1].get("assets") or [] if a.get("role") == "facets"]
    out = []
    for a in assets:
        href = str(a.get("href") or "")
        url = client.url(rel_dir, href) if rel_dir is not None and "://" not in href else href
        name = href.rstrip("/").rsplit("/", 1)[-1].removesuffix(".parquet")
        out.append({"name": name, "url": url, "layout": a.get("layout"), "key": a.get("key"),
                    "columns": list(a.get("columns") or []), "about": a.get("facet") or name})
    return out


def example_part(feat: dict) -> str:
    return next(p for p in feat["parts"] if _part_zoom(p) == feat["zooms"][0])


def _capped(items: list, cap: int = MAX_LISTED) -> list:
    return items[:cap]


def describe_dataset(client: CatalogClient, dataset_id: str) -> dict:
    """Deduce WHAT a dataset is: catalog semantics, vertex units, layers, the REAL parquet columns (read
    from a leaf's footer), per-feature attributes and where each one lives (`tags` map key vs facet
    column), facet stores, and per-zoom sizes. Bounded: long lists are capped and counted."""
    e = client.entry(dataset_id)
    d = client.descriptor(dataset_id)
    units = resolve_units(e, d)
    feat = client.features(dataset_id)
    caveats = [units_note(units), _DECODE_NOTE]

    vlayers = d.get("vector_layers") or []
    geometry = {str(l.get("id")): l.get("description") for l in vlayers}
    layer_ids = (part_layers(feat["parts"]) if feat else []) or list(geometry)
    default_geom = next(iter(geometry.values()), None)
    from . import levels  # lazy: levels imports tools
    zooms_of = levels.layer_zooms(feat) if feat else {}
    layers = [{"id": i, "geometry": geometry.get(i, default_geom if len(geometry) == 1 else None),
               "zooms": zooms_of.get(i) if i in zooms_of else feat["zooms"] if feat else []}
              for i in layer_ids]

    columns, tag_keys, lod = None, [], []
    link = bounds_um = None
    if feat:
        lod = lod_table(client, feat)
        coarse = [p for p in feat["parts"] if _part_zoom(p) == feat["zooms"][0]]
        try:
            columns, tag_keys = _peek_part(client, feat["base"], coarse[0])
        except Exception as exc:  # the footer read is a convenience; never fail the description on it
            caveats.append(f"Could not read a parquet footer ({type(exc).__name__}); parquet_columns unknown.")
        lod, unread = _with_rows(client, dataset_id, feat, lod)
        if unread:
            caveats.append("The row count of some levels could not be read from their Parquet footers (rows is null).")
        link = _link_of(client, dataset_id, tag_keys)
        bounds_um = d.get("mudm:bounds_um") or _cached_bounds(client, dataset_id)
        if bounds_um is None:
            caveats.append("bounds_um is not in the catalog; count_features builds the feature index that gives it "
                           "(the extent of the data in micrometres).")
    else:
        caveats.append("No features.parquet is published for this dataset.")

    facets = facet_assets(client, dataset_id, d)
    facet_of = {c: f["name"] for f in facets for c in f["columns"]}
    col_names = {c["name"] for c in columns or []}
    attributes, seen = [], set()
    for layer in vlayers:
        enums, ranges = layer.get("fieldenums") or {}, layer.get("fieldranges") or {}
        for name, dtype in (layer.get("fields") or {}).items():
            if name in col_names or name in seen or name == "zoom":  # zoom is the partition key
                continue
            seen.add(name)
            where = ("tags" if name in tag_keys else f"facet:{facet_of[name]}" if name in facet_of
                     else "tags" if not tag_keys and d.get("mudm:kind") == "2d" else "descriptor only")
            a: dict[str, Any] = {"name": name, "type": dtype, "in": where}
            if name in enums:
                a["n_values"], a["examples"] = len(enums[name]), [str(v)[:40] for v in enums[name][:8]]
            if name in ranges:
                a["range"] = ranges[name]
            attributes.append(a)
    if any(a["in"] == "tags" for a in attributes) or tag_keys:
        caveats.append("`tags` is a MAP(VARCHAR, VARCHAR) per feature: read a key as tags['<key>'] and CAST "
                       "numbers. Keys may be spelled differently from the facet columns.")
    typed = _cached_types(client, dataset_id, facets, d)
    for a in attributes:
        if typed and a["in"] == f"facet:{facets[0]['name']}" and a["name"] in typed:
            a["type"] = _TYPE_WORDS.get(typed[a["name"]], typed[a["name"]].lower())
    out_facets = [{**{k: f[k] for k in ("name", "about", "layout", "key")},
                   "n_columns": len(f["columns"]), "columns": _capped(f["columns"])} for f in facets]
    return {
        "id": dataset_id,
        "label": e.get("label"),
        "kind": e.get("kind"),
        "summary": e.get("summary"),
        "license": e.get("license"),
        "citation": e.get("citation"),
        **{k: e.get(k) for k in _FACET_KEYS},
        "feature_count": e.get("feature_count"),
        "revision": client.revision(dataset_id, d),
        "bounds_um": d.get("mudm:bounds_um") or bounds_um,
        "units": units,
        "link": link,
        "layers": layers,
        "parquet_columns": columns,
        "tag_keys": _capped(tag_keys),
        "n_attributes": len(attributes),
        "attributes": _capped(attributes),
        "facets": out_facets,
        "lod": lod,
        "full_res_zoom": feat["full_res_zoom"] if feat else None,
        "caveats": caveats,
    }


_TYPE_WORDS = {"BIGINT": "integer", "DOUBLE": "number", "VARCHAR": "string"}
DESCRIBE_SAMPLE_FILES = 3   # footers read per layer of one zoom to estimate its row count


def _with_rows(client: CatalogClient, dataset_id: str, feat: dict, lod: list[dict]) -> tuple[list[dict], bool]:
    """``lod`` rows with ``rows`` (``None`` when unreadable; ``rows_estimated`` true when scaled from a sample), the
    sum over the layers of the zoom of ``_level_sizes`` (``DESCRIBE_SAMPLE_FILES`` footers each, kept for the next call).
    The second value says whether any row is unknown. Levels are read concurrently."""
    from . import levels  # lazy: levels imports tools

    jobs = [(z, layer) for layer, zs in levels.layer_zooms(feat).items() for z in zs]

    def sizes(job):
        try:
            return _level_sizes(client, levels.open_level(client, dataset_id, job[0], job[1]),
                                DESCRIBE_SAMPLE_FILES)
        except Exception:   # a footer that cannot be read never fails the description
            return None
    contexts = [contextvars.copy_context() for _ in jobs]   # the caller's cost tracker, one copy per task
    with ThreadPoolExecutor(max_workers=8) as pool:
        found = list(pool.map(lambda ctx, job: ctx.run(sizes, job), contexts, jobs))
    rows, unread = [], False
    for row in lod:
        mine = [f for (z, _), f in zip(jobs, found) if z == row["zoom"]]
        if not mine or any(f is None for f in mine):
            rows.append({**row, "rows": None})
            unread = True
            continue
        extra = {"rows_estimated": True} if any(f["estimated"] for f in mine) else {}
        rows.append({**row, "rows": sum(f["rows"] for f in mine), **extra})
    return rows, unread


def _link_of(client: CatalogClient, dataset_id: str, tag_keys: list[str]) -> dict | None:
    """``index.link_for``, or ``None`` when it cannot be resolved (one footer read of the first attribute table)."""
    from . import index  # lazy: index imports tools

    try:
        return index.link_for(client, dataset_id, tag_keys)
    except Exception:
        return None


def _cached_bounds(client: CatalogClient, dataset_id: str) -> list[float] | None:
    """The bounds of the default level's cached feature index, micrometres; ``None`` when none is cached
    (nothing is built)."""
    from . import index, levels  # lazy: they import tools

    try:
        level = levels.open_level(client, dataset_id)
        if not levels.index_dir_exists(client, dataset_id):
            return None
        ix = index.get_index(client, level, build=False)
        return None if ix is None else index.bounds_um(ix)
    except Exception:
        return None


def _cached_types(client: CatalogClient, dataset_id: str, facets: list[dict], descriptor: dict) -> dict | None:
    """Column types of the first attribute table as the typed view exposes them, when that typing is cached
    (``facets.typed_view`` with ``read=False``); ``None`` otherwise. Reads nothing."""
    if not facets:
        return None
    from . import facets as facet_mod, levels  # lazy: they import tools

    try:
        if not levels.index_dir_exists(client, dataset_id):   # no cache directory yet: nothing was ever typed
            return None
        fields, revision = facet_mod.fields_and_revision(client, dataset_id)
        view = facet_mod.typed_view(client, dataset_id, facets[0], fields, read=False, revision=revision)
        return view["types"] if view else None
    except Exception:
        return None


DEFAULT_MAX_BYTES = 500_000_000  # download gate: larger fetches need confirm_large=True


def get_access(client: CatalogClient, dataset_id: str) -> dict:
    """Deduce HOW to access a dataset without this server: where the parquet leaves live (URL template,
    per-zoom part counts + estimated bytes — never the part list itself), the facet files, raster / 3D
    tile endpoints, bulk archives, the vertex units and a minimal Python decode snippet."""
    e = client.entry(dataset_id)
    d = client.descriptor(dataset_id)
    units = resolve_units(e, d)
    by_role: dict[str, list[dict]] = {}
    for a in d.get("assets") or []:
        by_role.setdefault(str(a.get("role")), []).append(a)
    out: dict[str, Any] = {"id": dataset_id, "revision": client.revision(dataset_id, d),
                           "descriptor_url": client.url("datasets", dataset_id, "tilejson.json")}
    feat = client.features(dataset_id)
    out["link"] = None
    if feat:
        try:
            out["link"] = _link_of(client, dataset_id, _peek_part(client, feat["base"], example_part(feat))[1])
        except Exception:
            pass
        base_url = client.url(feat["base"])
        example = [p for p in feat["parts"] if _part_zoom(p) == feat["zooms"][0]][:3]
        out["features"] = {
            "base_url": base_url,
            "url_template": base_url + "/zoom={zoom}/{part_file}",
            "full_res_zoom": feat["full_res_zoom"],
            "zooms": lod_table(client, feat),
            "layers": part_layers(feat["parts"]),
            "example_parts": example,
            "part_list": ("The complete list is the `parts` array of the role=features asset in "
                          + (out["descriptor_url"] if feat["source"] == "agent"
                             else client.url(feat["base"].rsplit("/", 1)[0], "tilejson.json"))),
            "note": ("Hive-partitioned by zoom. Every zoom holds the same features at a different level "
                     "of detail; the coarsest zoom is the cheapest complete copy."),
        }
        dims = 3 if (d.get("mudm:kind") or e.get("kind")) == "3d" else 2
        scale = "" if units["um_per_unit"] == 1.0 else f" * {units['um_per_unit']:g}"
        out["python_snippet"] = (
            "import io, httpx, numpy as np, pyarrow.parquet as pq\n"
            f"t = pq.read_table(io.BytesIO(httpx.get('{base_url}/{example[0]}').content))\n"
            f"xyz_um = np.frombuffer(t['positions'][0].as_py(), '<f4').reshape(-1, {dims}){scale}"
            "  # vertices of feature 0, micrometres")
    facets = facet_assets(client, dataset_id, d)
    if facets:
        out["facets"] = [{"name": f["name"], "url": f["url"], "layout": f["layout"], "key": f["key"],
                          "n_columns": len(f["columns"])} for f in facets]
    if by_role.get("raster"):
        out["raster"] = [{"tile_url_template": r.get("href"), "channel": r.get("channel"),
                          "min_zoom": r.get("min_zoom"), "max_zoom": r.get("max_zoom")}
                         for r in by_role["raster"][:8]]
    if by_role.get("vector"):
        out["vector_tiles"] = {"tile_url_template": by_role["vector"][0].get("href")}
    if by_role.get("tiles3d"):
        out["tiles3d"] = {"tileset_url": by_role["tiles3d"][0].get("href")}
    if by_role.get("download"):
        out["bulk_downloads"] = [{"url": b.get("href"), "bytes": b.get("bytes"), "artifact": b.get("artifact")}
                                 for b in by_role["download"][:8]]
    out.update(units=units, units_note=units_note(units), decode_note=_DECODE_NOTE)
    return out


def plan_download(client: CatalogClient, dataset_id: str, zoom: str | int | None = None,
                  layers: list[str] | None = None) -> dict:
    """Resolve a download request to concrete parts: ``{feat, kind, zoom, layers, parts, descriptor, est_bytes}``.
    Defaults — ``zoom``: full resolution for 2D, the COARSEST zoom for 3D (meshes are large; ``"max"``
    asks for full resolution); ``layers``: ``["cells"]`` when a 2D dataset has that layer, else all."""
    feat = client.features(dataset_id)
    if not feat:
        raise ValueError(f"{dataset_id}: no downloadable features.parquet is published for this dataset")
    descriptor = client.descriptor(dataset_id)
    kind = descriptor.get("mudm:kind") or client.entry(dataset_id).get("kind")
    if zoom is None or zoom == "":
        target = feat["zooms"][0] if kind == "3d" else feat["full_res_zoom"]
    elif str(zoom).lower() == "max":
        target = feat["full_res_zoom"]
    else:
        try:
            target = int(zoom)
        except (TypeError, ValueError):
            target = None
        if target not in feat["zooms"]:
            raise ValueError(f"zoom {zoom!r} is not available for {dataset_id}; "
                             f"valid zooms: {', '.join(map(str, feat['zooms']))} (or \"max\")")
    sel = [p for p in feat["parts"] if _part_zoom(p) == target]
    available = part_layers(sel)
    if layers:
        missing = [l for l in layers if l not in available]
        if missing:
            raise ValueError(f"layer(s) {', '.join(missing)} not found in {dataset_id} at zoom {target}; "
                             f"available: {', '.join(available) or '(single unnamed layer)'}")
        chosen = list(layers)
    else:
        chosen = ["cells"] if kind != "3d" and "cells" in available else available
    if available:
        sel = [p for p in sel if _part_layer(p) in chosen]
    return {"feat": feat, "kind": kind, "zoom": target, "layers": chosen, "parts": sel, "descriptor": descriptor,
            "est_bytes": client.estimate_bytes(feat["base"], sel)}


def download(client: CatalogClient, dataset_id: str, zoom: str | int | None = None,
             layers: list[str] | None = None, max_bytes: int = DEFAULT_MAX_BYTES,
             confirm_large: bool = False, dest: str | None = None, plan: dict | None = None) -> dict:
    """Fetch one zoom of a dataset's `features.parquet` leaves into the local cache (see
    ``plan_download`` for the zoom/layer defaults). Size-gated: when the estimate exceeds ``max_bytes``
    (or cannot be determined) and ``confirm_large`` is false, NOTHING is fetched and a
    ``status: "needs_confirmation"`` result explains the options. Resumable: complete files already in
    the cache are skipped. Returns the local path and totals, not a file list.

    Each downloaded zoom carries a stamp (``levels.zoom_stamp``) naming the dataset revision its leaves came
    from. When the stamp names another revision the zoom's ``*.mu.parquet`` files are stale: they are removed
    just before the fetch (never when the size gate refuses it), counted as ``n_stale_removed``, and the
    planned files are fetched anew. That happens only in the server's own cache: a ``dest`` holding another
    revision or another dataset raises ``ValueError`` and nothing in it is touched, and a local-directory
    catalog's own leaf directory is never stamped or cleaned. Leaves with no stamp (downloaded before
    stamps) are kept and stamped."""
    from . import levels  # lazy: levels imports tools

    plan = plan or plan_download(client, dataset_id, zoom, layers)  # `plan`: a precomputed plan_download()
    feat, est = plan["feat"], plan["est_bytes"]
    summary = {"dataset": dataset_id, "zoom": plan["zoom"], "layers": plan["layers"],
               "n_files": len(plan["parts"])}
    if not confirm_large and (est is None or est > max_bytes):
        coarser = [z for z in feat["zooms"] if z < plan["zoom"]]
        options = ["query_facets answers per-neuron / per-cell attribute questions with no download"
                   if plan["kind"] == "3d" else
                   "count_features and query_facets need little or no download"]
        if coarser:
            options.append(f"a coarser zoom is smaller (available: {', '.join(map(str, coarser))})")
        options.append("pass confirm_large=true to download anyway")
        size = "an unknown size" if est is None else f"about {est / 1e6:,.0f} MB"
        return {"status": "needs_confirmation", **summary, "est_bytes": est, "max_bytes": int(max_bytes),
                "hint": f"This would download {len(plan['parts'])} files, {size} (limit "
                        f"{max_bytes / 1e6:,.0f} MB). Options: " + "; ".join(options) + "."}
    dest_root = _features_root(client, dataset_id, dest)
    revision = client.revision(dataset_id, plan.get("descriptor"))
    zoom_no = plan["zoom"]
    kind = levels.root_kind(client, dataset_id, dest_root, feat["base"])
    n_stale = 0
    if kind != "catalog":
        problem = levels.stamp_problem(dest_root, zoom_no, revision, dataset_id)
        if problem and kind == "custom":
            held_what = "another revision of this dataset" if problem == "revision" else "another dataset"
            raise ValueError(f"{dest_root} holds zoom {zoom_no} files from {held_what}; nothing was removed and "
                             "nothing was fetched. Use an empty directory or a different dest.")
        if problem:   # the server's own cache: its stale leaves are replaced
            for stale in (dest_root / f"zoom={zoom_no}").glob("*.mu.parquet"):
                try:
                    stale.unlink()
                    n_stale += 1
                except FileNotFoundError:
                    pass
        if problem or levels.read_stamp(dest_root, zoom_no) != (revision, dataset_id):
            # before the fetch: leaves of this revision are never left unstamped, and a cut-short fetch resumes
            levels.write_stamp(dest_root, zoom_no, revision, dataset_id)

    def fetch(part: str) -> tuple[int, bool]:
        out = dest_root / part  # preserves the zoom=<z>/ hive structure
        if out.is_file():  # complete by construction: download_file renames only finished files
            return out.stat().st_size, True
        return client.download_file([feat["base"], part], out), False

    contexts = [contextvars.copy_context() for _ in plan["parts"]]   # the caller's cost tracker, per task
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda ctx, part: ctx.run(fetch, part), contexts, plan["parts"]))
    return {"status": "ok", **summary, "path": str(dest_root), "n_stale_removed": n_stale,
            "n_skipped": sum(1 for _, skipped in results if skipped),
            "bytes": sum(size for size, _ in results)}


def _features_root(client: CatalogClient, dataset_id: str, downloaded_dir: str | None) -> Path:
    from . import levels  # lazy: levels imports tools

    return Path(downloaded_dir) if downloaded_dir else levels.dataset_cache_dir(client, dataset_id) / "features"


def _open_features(root: Path):
    """A sandboxed DuckDB connection exposing a ``features`` view over the downloaded leaves (it can
    read nothing else). Picks ``hive_partitioning`` by peeking the footer: the leaves live in zoom=<z>/
    dirs, but the in-file schema VARIES — some carry a `zoom` COLUMN (→ hive OFF, else the path-derived
    BIGINT `zoom` collides with the file's int32 `zoom`), others have zoom ONLY in the path (→ hive ON so
    `zoom` exists). Caller closes."""
    import pyarrow.parquet as _pq  # lazy
    leaves = sorted(Path(root).rglob("*.parquet"))
    if not leaves:
        raise FileNotFoundError(f"no downloaded parquet under {root} — call download() first")
    hive = "zoom" not in _pq.read_schema(leaves[0]).names
    return open_sandbox("features", str(root), is_dir=True, hive=hive)


def _resolve_zoom(con, zoom):
    # CAST(...) sidesteps a DuckDB 1.5.x internal error ("index N within vector of size N") on max() over a
    # single-partition hive `zoom` column — which is the common case, since download() fetches one zoom.
    if zoom in ("max", None, "", "coarsest"):
        agg = "max" if zoom == "max" else "min"   # the default is the coarsest, as for a level read in place
        return con.execute(f"SELECT {agg}(CAST(zoom AS INTEGER)) FROM features").fetchone()[0]
    return int(zoom)


IN_PLACE_COLUMNS = ("feature_id", "tile_x", "tile_y", "tile_d", "geom_type", "tags", "part")
_GEOMETRY_NAMES = ("positions", "indices", "n_vertices", "n_triangles", "n_bytes")


def query(client: CatalogClient, dataset_id: str, sql: str, max_rows: int = 200,
          downloaded_dir: str | None = None, *, zoom: int | str | None = None, layer: str | None = None,
          geometry_columns: bool = False, confirm_large: bool = False) -> dict:
    """Run ONE read-only SELECT with DuckDB over one level of a dataset, with its attribute tables in the same
    connection so a join is one statement.

    Level: ``zoom`` (``None``, ``""`` and ``"coarsest"`` all mean the coarsest level, ``"max"`` full resolution;
    ``layer`` as in ``levels.open_level``) is read from the downloaded copy when every leaf of THAT level is in
    the cache, else in place; no other level is chosen for the caller. Under ``downloaded_dir`` an explicit zoom
    must be held in full (else ``ValueError`` naming what is missing); without a zoom, or when the catalog
    cannot be read, ``features`` is every leaf there, as in 0.1.0 (an explicit zoom is then a ``ValueError``).

    Views: ``features``, one row per stored fragment, and, when the dataset has attribute tables, ``facets``
    (the first, typed as in ``query_facets``; its own name is an alias, further tables are views under their
    names). ``features.link`` is the link tag's value typed like the attribute table's link column, and
    ``join_hint`` names the join. In place ``features`` is the level's cached skeleton (``IN_PLACE_COLUMNS``,
    ``zoom``, ``link``), built on first use behind its gates; a downloaded level has every leaf column.
    ``geometry_columns=True`` adds each row's ``n_vertices``, ``n_triangles`` and ``n_bytes`` (in place from
    ``index.get_row_stats``, joined on its row key). The first attribute table is always typed, for ``link``
    (one read, then the decision is cached for ``client.json_ttl_s``); attribute tables become views
    only when the SQL names them (a table function, or a table it cannot classify, names them all).

    Sandboxed and capped (``max_rows``, ``truncated``); binary columns come back as ``<binary NB>``. Adds
    ``zoom``, ``layer``, ``level`` (``skeleton.describe_level``: how many features the level holds and whether
    that is all of them; ``None`` for the whole-directory view; its sentence ends ``note``), ``source`` (``"remote"`` when this call read leaves or an attribute table, else
    ``"cache"``; catalog JSON is not counted), ``link``, ``join_hint`` and ``note``. A ``needs_confirmation``
    result is returned as is, unless ``confirm_large``."""
    import duckdb  # lazy

    from . import cost, index, skeleton   # lazy: they import tools

    level, directory, notes = _query_level(client, dataset_id, zoom, layer, downloaded_dir)
    built = False
    in_place = directory is None and not level.local
    if in_place:
        sk_path = skeleton.skeleton_path(client, level)
        built = not sk_path.is_file()
        sk = skeleton.load_skeleton(client, level, confirm_large)
        if isinstance(sk, dict):
            return sk
        if geometry_columns and index.get_row_stats(client, level, build=False) is None:
            rows = index.get_row_stats(client, level, confirm_large)
            if isinstance(rows, dict):
                return rows
            built = True
        tag_keys = skeleton.tag_keys(sk)
    else:
        files = level.sources if directory is None else sorted(str(p) for p in Path(directory).rglob("*.parquet"))
        names, tag_keys = _leaf_columns_and_tags(files[0])
        if directory is None:   # a downloaded level: the report needs its skeleton (local files only)
            sk = skeleton.load_skeleton(client, level, confirm_large)
    attrs = None if level is None else attribute_views(client, dataset_id, sql_references(sql), tag_keys,
                                                       columns=sql_columns(sql), confirm_large=confirm_large)
    if attrs is not None and attrs.get("status") == "needs_confirmation":
        return attrs
    link = attrs["link"] if attrs else None

    if in_place:
        views, views_sql, allow = in_place_views(client, level, attrs, geometry_columns)
    else:
        extra = typed_link_column(attrs, "tags")
        if geometry_columns:
            if level is None:
                raise ValueError(f"{dataset_id}: geometry_columns=True needs the dataset's dimensions from the "
                                 "catalog, which cannot be read; octet_length(positions) gives the bytes")
            pos = "coalesce(octet_length(positions), 0)"
            idx = "coalesce(octet_length(indices), 0)" if "indices" in names else "0"
            extra += [f"{pos} // {4 * level.dims} AS n_vertices", f"{idx} // 12 AS n_triangles",
                      f"{pos} + {idx} AS n_bytes"]
        spec = {"source": files, "hive": "zoom" not in names} if directory is None else \
            {"source": str(directory), "is_dir": True, "hive": "zoom" not in names}
        views, views_sql, allow = {"features": {**spec, "select": ", ".join(["*", *extra])}}, [], []
        if attrs is not None:
            views.update(attrs["views"])
            views_sql += attrs["sql"]
    if attrs is not None:
        if not attrs["store"]:
            notes.append("This dataset has no attribute table, so there is no `facets` view and no link key; "
                         "per-feature values are in `tags` (tags['<key>']).")
        elif attrs["types"] is None:
            notes.append(f"The attribute table could not be read ({attrs['error']}), so this call has no link key.")
        elif not link:
            notes.append("This layer has no link key: no key of its `tags` names a column of the attribute "
                         "table, so `features` and `facets` cannot be joined directly here (another layer may "
                         "have one); look in `tags` (tags['<key>']) for a value to match.")
        if len(attrs["names"]) > 1:
            notes.append(f"Attribute tables: `facets` is {attrs['names'][0]}; the others are views under their "
                         f"names: {', '.join(attrs['names'][1:])}.")
        if attrs["queried"]:
            cost.add(None, "remote")   # the fallback figure, used when the call is not measured over HTTP

    con = open_views(views, allow=allow, views_sql=views_sql)
    try:
        result = run_select(con, sql, max_rows=max_rows)
    except duckdb.BinderException as exc:
        first_line = str(exc).split("\n", 1)[0]
        if any(f'"{n}"' in first_line for n in _GEOMETRY_NAMES):
            held = _downloaded_zooms(client, dataset_id, level.layer) if in_place else []
            where = ("download makes them readable in SQL." if not held else
                     f"zoom {held[0]} is downloaded: pass zoom={held[0]} to read them in SQL." if len(held) == 1 else
                     f"zooms {', '.join(map(str, held))} are downloaded: pass zoom= one of them to read them in SQL.")
            raise ValueError(f"{first_line} Per-row n_vertices, n_triangles and n_bytes need geometry_columns=True. "
                             "In place, `features` has no geometry (positions, indices): get_geometry returns the "
                             f"shapes, and {where}") from exc
        raise
    finally:
        cost.close(con)
    remote = built or bool(attrs and (attrs["read"] or attrs["queried"]))
    out = {**result, "zoom": level.zoom if directory is None else None,
           "layer": level.layer if directory is None else None, "source": "remote" if remote else "cache",
           "link": link, "join_hint": f"features.link = facets.{link['column']}" if link else None}
    notes = [n for n in (result.get("note"), *notes) if n]
    out["level"] = None
    if directory is None and not isinstance(sk, dict):
        out["level"], sentence = skeleton.describe_level(level, sk)
        if sentence:
            notes.append(sentence)
    if notes:
        out["note"] = " ".join(notes)
    return out


def typed_link_column(attrs: dict | None, tags: str) -> list[str]:
    """``["<value> AS link"]``: the link tag's value read from the map expression ``tags``, typed like the attribute
    table's link column (text stays text, anything else is ``TRY_CAST``); ``[]`` when ``attrs`` has no link."""
    from . import levels  # lazy: levels imports tools

    link = attrs["link"] if attrs else None
    if not link:
        return []
    value, ltype = f"{tags}[{levels.sql_literal(link['tag'])}]", attrs["types"][link["column"]]
    return [(value if ltype == "VARCHAR" else f"TRY_CAST({value} AS {ltype})") + " AS link"]


def in_place_views(client: CatalogClient, level, attrs: dict | None,
                   geometry_columns: bool = False) -> tuple[dict, list[str], list[str]]:
    """``(views, views_sql, allow)`` for ``open_views``: the views agent SQL reads for one level in place.
    ``features`` is the level's cached skeleton (``IN_PLACE_COLUMNS``, ``zoom`` and the typed ``link``); with
    ``geometry_columns`` each row also gets ``n_vertices``, ``n_triangles`` and ``n_bytes`` from
    ``index.get_row_stats``, joined on its row key. Then the attribute views of ``attrs`` (``attribute_views``).
    The skeleton (and, for ``geometry_columns``, the row statistics) must already be cached."""
    from . import index, levels, skeleton  # lazy: they import tools

    sk_path = skeleton.skeleton_path(client, level)
    views: dict = {}
    views_sql: list[str] = []
    allow: list[str] = []

    def columns(prefix: str) -> str:
        return ", ".join([*(prefix + c for c in IN_PLACE_COLUMNS), f"CAST({level.zoom} AS INTEGER) AS zoom",
                          *typed_link_column(attrs, prefix + "tags")])

    if geometry_columns:   # per-row statistics joined on their row key (index.ROW_KEY, tile_d null in 2D)
        sk_file = str(sk_path.resolve())
        rows_file = str(index.row_stats_path(client, level).resolve())
        allow += [sk_file, rows_file]
        on = " AND ".join(f"r.{c} IS NOT DISTINCT FROM s.{c}" for c in index.ROW_KEY)
        views_sql.append(
            f"CREATE VIEW features AS SELECT {columns('s.')}, r.n_vertices, r.n_triangles, r.n_bytes FROM ("
            f"SELECT *, row_number() OVER (PARTITION BY {', '.join(index.ROW_KEY[:-1])} "
            "ORDER BY file_row_number) - 1 AS ordinal "
            f"FROM read_parquet({levels.sql_literal(sk_file)}, file_row_number=true)) s "
            f"LEFT JOIN read_parquet({levels.sql_literal(rows_file)}) r ON {on}")
    else:
        views["features"] = {"source": str(sk_path), "select": columns("")}
    if attrs is not None:
        views.update(attrs["views"])
        views_sql += attrs["sql"]
    return views, views_sql, allow


def _query_level(client: CatalogClient, dataset_id: str, zoom, layer, downloaded_dir: str | None):
    """``(level, directory, notes)`` for ``query``, by the rules in its docstring. ``level`` reads from the
    downloaded copy when ``local``; ``directory`` is set when ``features`` is every leaf under it (``level`` is
    then ``None`` if the catalog cannot be read, else the coarsest level, which gives the dimensions)."""
    import dataclasses

    from . import levels  # lazy: levels imports tools
    from .catalog_client import DatasetNotFound

    root = _features_root(client, dataset_id, downloaded_dir)
    explicit = not (zoom is None or (isinstance(zoom, str) and not zoom.strip()))

    def has_leaves() -> bool:
        return next(Path(root).rglob("*.parquet"), None) is not None

    def whole(why: str) -> str:
        return f"`features` is every downloaded leaf under {root} (all zooms there; filter on zoom), because {why}."

    try:
        level = levels.open_level(client, dataset_id, zoom, layer)
    except ValueError:
        raise
    except Exception as exc:   # catalog unreachable or id unknown: a downloaded copy still answers, as in 0.1.0
        if has_leaves():
            if explicit:
                raise ValueError(f"{dataset_id}: zoom {zoom!r} cannot be resolved, because the catalog cannot be read "
                                 f"({type(exc).__name__}); without zoom, query reads every downloaded leaf under "
                                 f"{root}") from exc
            return None, root, [whole("the catalog cannot be read, so there is no `facets` view and no link key")]
        if isinstance(exc, DatasetNotFound):
            raise
        raise FileNotFoundError(f"{dataset_id}: the catalog cannot be read ({type(exc).__name__}) and nothing is "
                                f"downloaded under {root}; call download() first") from exc
    if downloaded_dir:
        if not explicit:
            if not has_leaves():
                raise FileNotFoundError(f"no downloaded parquet under {root}; call download() first")
            return level, root, [whole("no zoom was given; pass zoom= to read one level")]
        missing = [p for p in level.parts if not (root / p).is_file()]
        if missing:
            what = f"zoom {level.zoom}" + (f", layer {level.layer}" if level.layer else "")
            named = ", ".join(missing[:3]) + (", …" if len(missing) > 3 else "")
            raise ValueError(f"{dataset_id}: {root} does not hold every file of {what}: {len(missing)} of "
                             f"{len(level.parts)} missing ({named}). download(zoom={level.zoom}, dest=...) fetches "
                             "them; without downloaded_dir the level is read in place.")
        base = client.features(dataset_id)["base"]
        if not levels.held(root, level.zoom, level.parts, level.revision, dataset_id,
                           levels.root_kind(client, dataset_id, root, base) == "catalog"):
            where = f"zoom {level.zoom}" + (f", layer {level.layer}" if level.layer else "")
            return (dataclasses.replace(level, sources=[client.url(base, p) for p in level.parts],
                                        local=False), None,
                    [f"The files of {where} under {root} come from another revision of the dataset or from another dataset, so the level "
                     f"is read in place; download(zoom={level.zoom}, dest=...) replaces them."])
        return dataclasses.replace(level, sources=[str(root / p) for p in level.parts], local=True), None, []
    return level, None, []


def _downloaded_zooms(client: CatalogClient, dataset_id: str, layer: str | None) -> list[int]:
    """The zooms of ``layer`` whose every leaf is in the cache (for error messages: never chosen implicitly)."""
    from . import levels  # lazy: levels imports tools

    if not _features_root(client, dataset_id, None).is_dir():
        return []
    held = []
    for z in sorted(client.features(dataset_id)["zooms"]):
        try:
            if levels.open_level(client, dataset_id, z, layer).local:
                held.append(z)
        except ValueError:   # that layer is not published at this zoom
            continue
    return held


def _leaf_columns_and_tags(path: str) -> tuple[list[str], list[str]]:
    """``(column names, tag keys of the first row)`` of one local leaf."""
    import pyarrow.parquet as pq  # lazy

    with pq.ParquetFile(path) as pf:
        names = pf.schema_arrow.names
        keys: list[str] = []
        if "tags" in names:
            batch = next(pf.iter_batches(batch_size=1, columns=["tags"]), None)
            first = batch.column(0)[0].as_py() if batch is not None and batch.num_rows else None
            keys = [str(k) for k, _ in first or []]
    return names, keys


def sql_references(sql: str) -> dict | None:
    """``{"tables", "ctes"}``: the table names ``sql`` reads and the names its CTEs define (lowercased), from
    DuckDB's parse tree without running it. ``None`` (it may read anything) when it is not one parsable SELECT,
    or reads a table function (``query_table``, ``unnest``, ...), a table outside ``main``, or any table
    reference of another kind."""
    import json

    import duckdb  # lazy

    con = duckdb.connect()
    try:
        tree = json.loads(con.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0])
    except duckdb.Error:
        return None
    finally:
        con.close()
    if tree.get("error") or len(tree.get("statements") or []) != 1:
        return None
    refs: dict[str, set[str]] = {"tables": set(), "ctes": set()}
    stack: list = [tree["statements"]]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
            continue
        if not isinstance(node, dict):
            continue
        for entry in (node.get("cte_map") or {}).get("map") or []:
            refs["ctes"].add(str(entry.get("key", "")).lower())
        if "alias" in node and "class" not in node and "type" in node:   # a table reference
            kind = node["type"]
            if kind in ("BASE_TABLE", "SHOW_REF") and node.get("table_name"):
                if str(node.get("schema_name") or "main").lower() != "main" or \
                        str(node.get("catalog_name") or "memory").lower() != "memory":
                    return None
                refs["tables"].add(str(node["table_name"]).lower())
            elif kind not in ("SHOW_REF", "SUBQUERY", "JOIN", "EMPTY", "EXPRESSION_LIST", "PIVOT"):
                return None
        stack.extend(node.values())
    return refs


def sql_columns(sql: str) -> set[str] | None:
    """The lowercased name of every part of every column reference in ``sql`` (``a``, ``t.a``, ``a.x`` give
    ``{"a"}``, ``{"t", "a"}``, ``{"a", "x"}``: a table alias is not a column, and a name that matches no column
    of the table adds nothing; ``a.x`` reads the struct column ``a``), wherever it occurs: select list, WHERE,
    JOIN conditions and USING, GROUP BY, ORDER BY, subqueries, CTEs. It comes from DuckDB's parse tree without
    running the statement.

    ``None`` (it may read every column) when ``sql`` is not one parsable SELECT that ``sql_references`` can
    classify, or contains a star expression (``*``, ``t.*``, ``COLUMNS(...)``, with or without EXCLUDE or
    REPLACE), a positional reference (``#1``), a table reference with a column-alias list, a join other than a
    regular or cross join (``NATURAL``, ``ASOF``, positional), a PIVOT or UNPIVOT, a SUMMARIZE, or a table or
    alias used as a value, however qualified (a whole row: ``fa``, ``main.facets``). One-sided: when in doubt, ``None``. ``count(*)`` is not a star
    expression: it references no column. DESCRIBE and SHOW read the footer only: they, and what they describe,
    reference no column (``SELECT column_name FROM (DESCRIBE facets)`` still counts ``column_name``)."""
    import json

    import duckdb  # lazy

    if sql_references(sql) is None:
        return None
    con = duckdb.connect()
    try:
        tree = json.loads(con.execute("SELECT json_serialize_sql(?)", [sql]).fetchone()[0])
    except duckdb.Error:
        return None
    finally:
        con.close()
    columns: set[str] = set()
    last: set[str] = set()     # the last part of each reference: a column, or a table used as a whole row
    names: set[str] = set()    # the names and aliases of the table references
    stack: list = [tree["statements"]]
    while stack:
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
            continue
        if not isinstance(node, dict):
            continue
        source = node.get("from_table")
        if node.get("type") == "SELECT_NODE" and isinstance(source, dict) and source.get("type") == "SHOW_REF" \
                and source.get("show_type") in ("DESCRIBE", "SHOW"):
            continue   # the footer answers it: neither the star around it nor the statement it describes reads a column
        kind = node.get("class")
        if kind in ("STAR", "POSITIONAL_REFERENCE"):
            return None
        if kind == "COLUMN_REF" and node.get("column_names"):
            parts = [str(p).lower() for p in node["column_names"]]
            columns.update(parts)
            last.add(parts[-1])
        elif "class" not in node and "type" in node:   # a table reference
            if node["type"] == "PIVOT" or node.get("column_name_alias") or node.get("show_type") == "SUMMARY" \
                    or (node["type"] == "JOIN" and node.get("ref_type") not in ("REGULAR", "CROSS")):
                return None
            names.update(str(node[k]).lower() for k in ("alias", "table_name") if node.get(k))
            columns.update(str(c).lower() for c in node.get("using_columns") or [])
        stack.extend(node.values())
    return None if last & names else columns


def attribute_views(client: CatalogClient, dataset_id: str, refs: dict | None, tag_keys: list[str],
                    join: bool = False, columns: set[str] | None = None, confirm_large: bool = False) -> dict:
    """The dataset's attribute tables for ``query``. The first table is ``facets``, aliased by its own name; the
    others are views under their names. Tables become views only when the SQL reads them (``refs`` from
    ``sql_references``: ``None``, or a name that is not ``features``, a table or a CTE, means all), and, with
    ``join``, the first one also whenever the link resolves (for server-written SQL that joins it on the link).
    The first is always typed (``facets.typed_view``: from its cache, else one read), so ``link`` does not
    depend on the SQL. Returns ``{"views", "sql", "store", "types", "names", "link", "read", "queried",
    "error"}``: ``types`` of the first table (``None`` when it cannot be read and the SQL does not read it;
    ``error`` says why), ``link`` per ``links.resolve_link``, ``read`` whether a table was read to type it,
    ``queried`` whether the SQL reads one.

    Every table is gated (``facets.gate_table``) before it is typed or made a view. ``columns`` are the
    lowercased column names the SQL will read (``sql_columns``; ``None``: every column); with ``join`` the link
    column of the first table is gated too, once the link is known. A table the SQL does not read costs only its typing read,
    when that is not cached. A refused read is returned as the ``needs_confirmation`` result itself, instead of
    the dict above (it has a ``status``; the dict above has none)."""
    import duckdb  # lazy

    from . import facets, links  # lazy: facets imports tools

    stores = facet_assets(client, dataset_id)
    out: dict[str, Any] = {"views": {}, "sql": [], "store": stores[0] if stores else None, "types": {},
                           "names": [], "link": None, "read": False, "queried": False, "error": None}
    if not stores:
        return out
    named, taken = [], {"features", "facets"}
    for i, store in enumerate(stores):
        name = store["name"]
        usable = name.isidentifier() and name.lower() not in taken
        if i and not usable:
            continue
        named.append((store, "facets" if i == 0 else name, name if i == 0 and usable else None))
        taken.add(name.lower())
        out["names"].append(name)
    if refs is not None and not refs["tables"] <= {"features", *refs["ctes"], *(n.lower() for n in taken)}:
        refs = None   # a table it cannot classify (a catalog view such as duckdb_columns, a typo): set up all
    wanted = [n for n in named if refs is None or {n[1].lower(), (n[2] or "").lower()} & refs["tables"]]
    descriptor, revision = facets.fields_and_revision(client, dataset_id)
    try:
        for store, _view_name, _alias in wanted:
            refused = facets.gate_table(client, dataset_id, store, columns, confirm_large, typing=True)
            if refused is not None:
                return refused
        if not any(n[0] is stores[0] for n in wanted):   # the first table is typed for the link anyway
            refused = facets.gate_table(client, dataset_id, stores[0], set(), confirm_large, typing=True)
            if refused is not None:
                return refused
        first = facets.typed_view(client, dataset_id, stores[0], descriptor, revision=revision)
    except duckdb.Error as exc:
        if wanted:
            raise
        out["types"], out["error"] = None, str(exc).split("\n", 1)[0]   # features still answer, without a link
        return out
    out["link"] = links.resolve_link(client.entry(dataset_id), tag_keys, stores[0], list(first["types"]))
    if join and out["link"]:   # the join reads the link column (and, when it is forced in, the columns of the SQL)
        forced = not any(n[0] is stores[0] for n in wanted)
        link_column = out["link"]["column"].lower()
        need = None if columns is None else columns | {link_column}
        if forced or (columns is not None and link_column not in columns):
            refused = facets.gate_table(client, dataset_id, stores[0],
                                        need if forced else {link_column}, confirm_large)
            if refused is not None:
                return refused
        if forced:
            wanted.insert(0, named[0])
    for store, view_name, alias in wanted:
        view = first if store is stores[0] else facets.typed_view(client, dataset_id, store, descriptor, revision=revision)
        out["views"][view_name] = {"source": view["source"], "select": view["select"]}
        out["read"] = out["read"] or view["read"]
        if alias:
            out["sql"].append(f'CREATE VIEW "{alias}" AS SELECT * FROM facets')
    out["queried"] = bool(wanted)
    out["read"] = out["read"] or first["read"]
    out["types"] = first["types"]
    return out


LOD_SAMPLE_FILES = 64   # leaves whose footers estimate a level's size; a level with more is sampled


def _lod_level(client: CatalogClient, dataset_id: str, zoom, layer, downloaded_dir: str | None):
    """The ``levels.Level`` of ``zoom`` and ``layer`` for ``get_lod`` and ``sample_patches``, or ``None`` when the
    catalog cannot be read but a downloaded copy exists (the 0.1.0 reading of the downloaded leaves applies).
    A level is read in place unless every leaf of it is downloaded (the cache, or ``downloaded_dir``); a
    directory whose files are missing, or whose stamp names another revision or dataset, is not used."""
    import dataclasses

    from . import levels  # lazy: levels imports tools
    from .catalog_client import DatasetNotFound

    root = _features_root(client, dataset_id, downloaded_dir)
    try:
        level = levels.open_level(client, dataset_id, zoom, layer)
    except ValueError:
        raise
    except Exception as exc:   # catalog unreachable or id unknown: a downloaded copy still answers, as in 0.1.0
        if next(Path(root).rglob("*.parquet"), None) is not None:
            return None
        if isinstance(exc, DatasetNotFound):
            raise
        raise FileNotFoundError(f"{dataset_id}: the catalog cannot be read ({type(exc).__name__}) and nothing is "
                                f"downloaded under {root}; call download() first") from exc
    if downloaded_dir and not level.local and all((Path(root) / p).is_file() for p in level.parts):
        base = client.features(dataset_id)["base"]
        if levels.held(root, level.zoom, level.parts, level.revision, dataset_id,
                       levels.root_kind(client, dataset_id, root, base) == "catalog"):
            level = dataclasses.replace(level, sources=[str(Path(root) / p) for p in level.parts], local=True)
    return level


def _level_sizes(client: CatalogClient, level, sample_files: int | None = None) -> dict:
    """``{"zoom", "n_files", "rows", "geometry_bytes", "est_vertices", "estimated"}`` of one level from its Parquet
    footers: the cached footer table when there is one, else the footers of every leaf, or of
    ``sample_files`` (default ``LOD_SAMPLE_FILES``) evenly spaced leaves (then scaled to the level's leaves and marked ``estimated``). A kept
    sample of another size is kept under its own name."""
    from . import cost, levels  # lazy: levels imports tools

    table = levels.footer_table(client, level)
    estimated = False
    sample_files = LOD_SAMPLE_FILES if sample_files is None else sample_files
    chosen = levels.evenly_spaced(level.parts, sample_files)
    sample = levels.level_file(client, level, "footers_sample" if sample_files == LOD_SAMPLE_FILES
                               else f"footers_sample{sample_files}")
    if table is None and len(chosen) < len(level.parts) and sample.is_file():   # a kept sample, never the table
        import pyarrow.parquet as pq

        kept = pq.read_table(sample, partitioning=None)
        if kept["part"].to_pylist() == chosen:
            table, estimated = kept, True
    if table is not None:
        cost.add(0, "cache")
    else:
        con = levels.connect(level)
        try:
            table = levels.read_footers(con, level, chosen)
        finally:
            cost.close(con)
        if level.local:
            cost.add(0, "cache")
        else:
            cost.add(sum(table["footer_bytes"].to_pylist()), "remote", estimated=True)
        estimated = len(chosen) < len(level.parts)
        levels.write_atomic(table, sample if estimated else levels.footers_path(client, level))
    scale = len(level.parts) / max(table.num_rows, 1)

    def total(column: str) -> int:
        return round(sum(table[column].to_pylist()) * scale)

    return {"zoom": level.zoom, "n_files": len(level.parts), "rows": total("n_rows"),
            "geometry_bytes": total("positions_bytes") + total("indices_bytes"),
            "est_vertices": round(total("positions_uncompressed_bytes") / (4 * level.dims)),
            "estimated": estimated}


def _selection_stats(client: CatalogClient, level, ids, confirm_large: bool) -> dict:
    """Exact ``n_features``, ``n_rows``, ``n_vertices``, ``n_triangles`` and ``n_bytes`` of the features ``ids``
    (carried by ``feature_id``) at ``level``, from the skeleton and the geometry of the leaves that hold them,
    fetched as ``get_geometry`` does. A gated skeleton or geometry gives ``{"status": "needs_confirmation",
    "est_bytes"}`` instead."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    from . import index, select, skeleton

    sk = skeleton.load_skeleton(client, level, confirm_large)
    if isinstance(sk, dict):
        return {"status": sk["status"], "est_bytes": sk["est_bytes"]}
    rows = sk.filter(pc.is_in(sk["feature_id"], value_set=pa.array(ids, sk.schema.field("feature_id").type)))
    held = set(rows["part"].to_pylist())
    frags, refused = select.fetch_fragments(client, level, [p for p in level.parts if p in held], ids,
                                            confirm_large=confirm_large)
    if refused is not None:
        return {"status": refused["status"], "est_bytes": refused["est_bytes"]}
    stats = index._concat([index.row_stats(b.column("positions"), b.column("indices"), level.dims)
                           for b in (frags.to_batches() if frags is not None else [])], level.dims)
    return {"n_features": int(pc.count_distinct(rows["feature_id"]).as_py()), "n_rows": int(rows.num_rows),
            **{k: int(np.sum(stats[k])) for k in ("n_vertices", "n_triangles", "n_bytes")}}


_LOD_NOTE = ("geometry_bytes are the compressed bytes of positions and indices. est_vertices is the uncompressed "
             "size of positions divided by 4 x dimensions: an upper estimate, because that size includes Parquet "
             "page headers and statistics. Pass feature_ids or where for exact counts.")


def get_lod(client: CatalogClient, dataset_id: str, zoom: str | int | None = None, feature_ids=None,
            where: str | None = None, layer: str | None = None, confirm_large: bool = False,
            downloaded_dir: str | None = None) -> dict:
    """The levels of detail of one layer, read in place (``levels.open_level`` chooses the layer: ``cells`` for
    2D, else the only one). ``zoom`` ``None`` or ``""`` lists every level of the layer; an int, ``"coarsest"`` or
    ``"max"`` names one.

    Without a selection each level is ``{"zoom", "n_files", "rows", "geometry_bytes", "est_vertices",
    "estimated"}`` from the Parquet footers (the cached footer table, else ``LOD_SAMPLE_FILES`` evenly spaced
    leaves scaled to the level and marked ``estimated``; no skeleton is built). With ``feature_ids`` and/or
    ``where`` (``select.select_features``: resolved once, at the layer's coarsest level when every level is listed
    and carried to the other levels by feature id, or at the named level when ``zoom`` names one; ``selection_level``
    says where) each level adds exact ``n_features``, ``n_rows``,
    ``n_vertices``, ``n_triangles`` and ``n_bytes`` of the selection and ``ratio_to_finest`` (of ``n_vertices``,
    against the finest level read). Each level is gated separately: a gated level is ``{"zoom", "status":
    "needs_confirmation", "est_bytes"}`` and the others are still returned. When ``zoom`` names one level the
    result also has the 0.1.0 keys ``features`` (stored rows), ``tiles``, ``unique_features`` and ``geom_types``
    for the whole level, and its ``level`` report; a gated skeleton is returned as the result. A downloaded level
    (the cache, or ``downloaded_dir``) is read from disk."""
    from . import levels, select, skeleton  # lazy: they import tools

    every = zoom is None or (isinstance(zoom, str) and not zoom.strip())
    first = _lod_level(client, dataset_id, "coarsest" if every else zoom, layer, downloaded_dir)
    if first is None:
        if feature_ids is not None or where is not None:
            raise ValueError("a selection needs the catalog, which cannot be read; call without feature_ids and where")
        return _get_lod_downloaded(client, dataset_id, zoom, downloaded_dir)
    zooms = levels.layer_zooms(client.features(dataset_id))[first.layer] if every else [first.zoom]
    opened = [first if z == first.zoom else _lod_level(client, dataset_id, z, first.layer, downloaded_dir)
              for z in zooms]
    out: dict[str, Any] = {"dataset": dataset_id, "layer": first.layer}
    notes: list[str] = []
    sk_one = None
    if not every:
        sk_one = skeleton.load_skeleton(client, first, confirm_large)
        if isinstance(sk_one, dict):
            return sk_one
        report, sentence = skeleton.describe_level(first, sk_one)
        notes += [sentence] if sentence else []
    chosen = None
    if feature_ids is not None or where is not None:
        # ``first`` is the layer's coarsest level when every level is listed, else the level ``zoom`` names
        chosen = select.select_features(client, first, feature_ids, where, confirm_large=confirm_large)
        if chosen.get("status") == "needs_confirmation":
            return chosen
        out["selection_level"] = chosen["level"]
        notes += chosen["notes"]
    entries = []
    for level in opened:
        if chosen is not None:   # reads the skeleton first, so the footers below come from its cache
            exact = _selection_stats(client, level, chosen["ids"], confirm_large)
            if "status" in exact:
                entries.append({"zoom": level.zoom, **exact})
                continue
        entries.append({**_level_sizes(client, level), **(exact if chosen is not None else {})})
    if chosen is not None:
        read = [e for e in entries if "n_vertices" in e]
        finest = read[-1]["n_vertices"] if read else None
        for e in entries:
            if "n_vertices" in e:
                e["ratio_to_finest"] = round(e["n_vertices"] / finest, 4) if finest else None
            else:
                e["ratio_to_finest"] = None
    out["levels"] = entries
    out["full_res_zoom"] = first.finest
    if not every:
        import pyarrow.compute as pc
        by_geom = {int(g["values"]): int(g["counts"]) for g in
                   pc.value_counts(sk_one["geom_type"]).to_pylist()} if sk_one.num_rows else {}
        tiles = {(x, y) for x, y in zip(sk_one["tile_x"].to_pylist(), sk_one["tile_y"].to_pylist())}
        out.update(zoom=first.zoom, features=int(sk_one.num_rows), tiles=len(tiles),
                   unique_features=int(pc.count_distinct(sk_one["feature_id"]).as_py()),
                   geom_types=dict(sorted(by_geom.items())), level=report)
    gated = [str(e["zoom"]) for e in entries if e.get("status") == "needs_confirmation"]
    if gated:
        many = len(gated) > 1
        notes.append(f"Zoom{'s' if many else ''} {', '.join(gated)} {'were' if many else 'was'} not read because of "
                     f"{'their' if many else 'its'} size (see est_bytes); pass zoom=<that zoom> to read one level "
                     "alone, or confirm_large=true.")
    note = _LOD_NOTE.rsplit(". ", 1)[0] + "." if chosen is not None else _LOD_NOTE   # no advice to select
    out["note"] = " ".join([*dict.fromkeys(notes), note])   # each sentence once, in order
    return out


def _get_lod_downloaded(client: CatalogClient, dataset_id: str, zoom, downloaded_dir: str | None) -> dict:
    """The 0.1.0 summary of one downloaded level, for when the catalog cannot be read."""
    con = _open_features(_features_root(client, dataset_id, downloaded_dir))
    try:
        z = _resolve_zoom(con, zoom)
        feats, tiles, uniq = con.execute(
            "SELECT count(*), count(DISTINCT (tile_x, tile_y)), count(DISTINCT feature_id) "
            f"FROM features WHERE zoom = {z}").fetchone()
        by_geom = con.execute(
            f"SELECT geom_type, count(*) FROM features WHERE zoom = {z} GROUP BY 1 ORDER BY 1").fetchall()
    finally:
        con.close()
    return {"dataset": dataset_id, "zoom": int(z), "features": int(feats), "tiles": int(tiles),
            "unique_features": int(uniq), "geom_types": {int(g): int(c) for g, c in by_geom}}


MAX_COORDS = 64            # vertices returned per feature when include_coords is set
PATCH_BUDGET_CHARS = 14_000


def _dataset_geometry(client, dataset_id: str) -> tuple[int, dict]:
    """``(dims, units)`` for a dataset; falls back to 2D / unknown-units when the catalog is unreachable
    (e.g. analysing an already-downloaded directory offline)."""
    try:
        d = client.descriptor(dataset_id)
        entry = client.entry(dataset_id) if hasattr(client, "entry") else {}
        kind = d.get("mudm:kind") or entry.get("kind")
        return (3 if kind == "3d" else 2), resolve_units(entry, d)
    except Exception:
        return 2, resolve_units({}, {})


def _patch_feature(g: dict, fid: int, gt: int, tags, factor: float, include_coords: bool) -> dict:
    import numpy as np

    xyz = g["coords"]
    feat: dict[str, Any] = {"feature_id": int(fid), "geom_type": int(gt), "tags": jsonable(dict(tags) if tags else {}),
                            "n_vertices": int(len(xyz))}
    if len(xyz):
        um = xyz.astype(np.float64) * factor
        feat["bbox_um"] = [round(float(v), 3) for v in (*um.min(0), *um.max(0))]
        feat["centroid_um"] = [round(float(v), 3) for v in um.mean(0)]
    if "rings" in g:
        feat["n_rings"] = len(g["rings"])
    if "triangles" in g:
        feat["n_triangles"] = len(g["triangles"])
    if include_coords:
        feat["coords"] = xyz[:MAX_COORDS].tolist()
        if len(xyz) > MAX_COORDS:
            feat["coords_truncated"] = True
    return feat


def sample_patches(client: CatalogClient, dataset_id: str, n: int = 2, zoom: str | int | None = None,
                   max_features: int = 8, include_coords: bool = False, layer: str | None = None,
                   confirm_large: bool = False, dims: int | None = None, downloaded_dir: str | None = None) -> dict:
    """Up to ``n`` spatial PATCHES (tiles) of one level, read in place (``levels.open_level``: ``zoom`` defaults to
    the layer's coarsest). The densest tiles (most stored rows; a 3D tile is a (tile_x, tile_y, tile_d) cell and reports tile_d) come from the skeleton; each patch lists
    up to ``max_features`` of its rows with ``feature_id``, ``geom_type``, ``tags`` and a geometry SUMMARY in
    micrometres (``n_vertices``, ``bbox_um``, ``centroid_um``). The geometry of those rows only is fetched,
    behind the size gate of ``get_geometry`` (a gated fetch is returned as the result); a downloaded level is
    read from disk. ``include_coords=True`` adds the decoded vertices in STORED units (first 64 per feature).
    ``n`` is clamped to 1..16, ``max_features`` to 1..64, and the response to ~14k chars. The result has the
    ``level`` report and, when the level is not known to be complete, its sentence in ``note``."""
    import json
    from collections import Counter

    import numpy as np

    from . import select, skeleton

    n = max(1, min(int(n), 16))
    max_features = max(1, min(int(max_features), 64))
    level = _lod_level(client, dataset_id, zoom, layer, downloaded_dir)
    if level is None:
        return _sample_patches_downloaded(client, dataset_id, n, zoom, max_features, include_coords, dims,
                                          downloaded_dir)
    sk = skeleton.load_skeleton(client, level, confirm_large)
    if isinstance(sk, dict):
        return sk
    report, sentence = skeleton.describe_level(level, sk)
    notes = [sentence] if sentence else []
    dims = int(dims) if dims else level.dims
    units = level.units
    three = level.dims == 3   # a 3D tile is one cell of the 3D grid
    columns = ["tile_x", "tile_y", *(["tile_d"] if three else [])]
    cells = np.stack([sk[c].fill_null(0).to_numpy().astype(np.int64) for c in columns], axis=1)
    keys, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    order = np.argsort(-counts, kind="stable")[:n]   # densest first; unique sorts by tile_x, tile_y, tile_d
    picked = [(int(keys[i][0]), int(keys[i][1]), int(keys[i][2]) if three else 0, int(counts[i]),
               np.flatnonzero(inverse == i)[:max_features]) for i in order]
    rows = np.concatenate([p[4] for p in picked]) if picked else np.zeros(0, np.int64)
    ids = np.unique(sk["feature_id"].to_numpy()[rows]).astype(np.int64)
    held = set(sk["part"].take(rows).to_pylist())
    frags, refused = select.fetch_fragments(client, level, [p for p in level.parts if p in held], ids,
                                            confirm_large=confirm_large)
    if refused is not None:
        return {**refused, "dataset": dataset_id, "zoom": level.zoom, "layer": level.layer, "level": report,
                "note": " ".join(notes) or None}
    at: dict[tuple, list[int]] = {}
    if frags is not None:
        depth = frags["tile_d"].to_pylist() if three else [0] * frags.num_rows
        for i, key in enumerate(zip(frags["feature_id"].to_pylist(), frags["tile_x"].to_pylist(),
                                    frags["tile_y"].to_pylist(), depth)):
            at.setdefault(key, []).append(i)
    has_rings = frags is not None and "ring_lengths" in frags.column_names
    taken: Counter = Counter()
    fids, tag_col = sk["feature_id"], sk["tags"]
    patches, used, truncated = [], 0, False
    for px, py, pd, cnt, tile_rows in picked:
        feats = []
        for r in tile_rows:
            fid = int(fids[int(r)].as_py())
            key = (fid, px, py, pd)
            slots = at.get(key, [])
            i = slots[taken[key]] if taken[key] < len(slots) else None
            taken[key] += 1
            if i is None:
                pos = idx = b""
                rings, gt = [], int(sk["geom_type"][int(r)].as_py())
            else:
                pos, idx = frags["positions"][i].as_py() or b"", frags["indices"][i].as_py() or b""
                rings = (frags["ring_lengths"][i].as_py() if has_rings else None) or []
                gt = int(frags["geom_type"][i].as_py())
            g = decode_geometry(bytes(pos), bytes(idx), list(rings), gt, dims=dims)
            feat = _patch_feature(g, fid, gt, tag_col[int(r)].as_py(), units["um_per_unit"], include_coords)
            used += len(json.dumps(feat))
            if feats and used > PATCH_BUDGET_CHARS:
                truncated = True
                break
            feats.append(feat)
        patches.append({"tile_x": px, "tile_y": py, **({"tile_d": pd} if three else {}), "zoom": level.zoom,
                        "n_features": cnt, "features": feats})
        if truncated:
            break
    out = {"dataset": dataset_id, "zoom": level.zoom, "layer": level.layer, "level": report, "units": units,
           "n_patches": len(patches), "patches": patches}
    if include_coords:
        out["coords_unit"] = units["vertex_unit"]
    if truncated:
        out["truncated"] = True
        notes.append("Stopped early to keep the response small; lower n / max_features or drop include_coords.")
    if notes:
        out["note"] = " ".join(notes)
    return out


def _sample_patches_downloaded(client, dataset_id: str, n: int, zoom, max_features: int, include_coords: bool,
                               dims: int | None, downloaded_dir: str | None) -> dict:
    """The 0.1.0 sampling of one downloaded level, for when the catalog cannot be read."""
    import json

    import numpy as np
    auto_dims, units = _dataset_geometry(client, dataset_id)
    dims = int(dims) if dims else auto_dims
    f = units["um_per_unit"]
    con = _open_features(_features_root(client, dataset_id, downloaded_dir))
    truncated = False
    try:
        z = _resolve_zoom(con, zoom)
        tiles = con.execute(
            f"SELECT tile_x, tile_y, count(*) AS n FROM features WHERE zoom = {z} "
            f"GROUP BY 1, 2 ORDER BY n DESC, tile_x, tile_y LIMIT {n}").fetchall()
        colnames = {d[0] for d in con.execute("SELECT * FROM features LIMIT 0").description}
        has_rings = "ring_lengths" in colnames
        sel = "feature_id, geom_type, positions, indices, " + ("ring_lengths, " if has_rings else "") + "tags"
        patches, used = [], 0
        for tx, ty, cnt in tiles:
            rows = con.execute(
                f"SELECT {sel} FROM features "
                f"WHERE zoom = {z} AND tile_x = {tx} AND tile_y = {ty} LIMIT {max_features}").fetchall()
            feats = []
            for row in rows:
                if has_rings:
                    fid, gt, pos, idx, rings, tags = row
                else:
                    fid, gt, pos, idx, tags = row
                    rings = []
                g = decode_geometry(bytes(pos or b""), bytes(idx or b""), list(rings or []), int(gt), dims=dims)
                xyz = g["coords"]
                feat: dict[str, Any] = {"feature_id": int(fid), "geom_type": int(gt),
                                        "tags": jsonable(dict(tags) if tags else {}),
                                        "n_vertices": int(len(xyz))}
                if len(xyz):
                    um = xyz.astype(np.float64) * f
                    feat["bbox_um"] = [round(float(v), 3) for v in (*um.min(0), *um.max(0))]
                    feat["centroid_um"] = [round(float(v), 3) for v in um.mean(0)]
                if "rings" in g:
                    feat["n_rings"] = len(g["rings"])
                if "triangles" in g:
                    feat["n_triangles"] = len(g["triangles"])
                if include_coords:
                    feat["coords"] = xyz[:MAX_COORDS].tolist()
                    if len(xyz) > MAX_COORDS:
                        feat["coords_truncated"] = True
                used += len(json.dumps(feat))
                if feats and used > PATCH_BUDGET_CHARS:
                    truncated = True
                    break
                feats.append(feat)
            patches.append({"tile_x": int(tx), "tile_y": int(ty), "zoom": int(z),
                            "n_features": int(cnt), "features": feats})
            if truncated:
                break
    finally:
        con.close()
    out = {"dataset": dataset_id, "zoom": int(z), "units": units, "n_patches": len(patches), "patches": patches}
    if include_coords:
        out["coords_unit"] = units["vertex_unit"]
    if truncated:
        out["truncated"] = True
        out["note"] = "Stopped early to keep the response small; lower n / max_features or drop include_coords."
    return out

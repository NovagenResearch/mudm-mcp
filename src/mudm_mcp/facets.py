"""query_facets — SQL over a dataset's facet store (a per-cell / per-neuron attribute table published
as ONE parquet file next to the tiles), read in place over HTTP range requests: no download.

Facet stores by assay: Xenium ``expression`` (long: cell_id, gene, count) · CODEX / CosMx / MERSCOPE /
MIBI ``markers`` (wide: one column per marker or gene) · connectomes and reference anatomy ``properties``
(wide: one row per neuron / structure with cell_type, synapse counts, …). Visium has none.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .catalog_client import CatalogClient, _tmp_path
from . import cost
from .levels import gate, index_dir
from .sandbox import open_views, run_select
from .tools import facet_assets, sql_columns

MAX_SCHEMA_COLUMNS = 60
MAX_SCHEMA_CHARS = 3_000   # JSON of the ``schema`` list; with the rows and columns it keeps a result under 20,000


def _names(cols: list[str], cap: int = MAX_SCHEMA_COLUMNS) -> str:
    more = f", … (+{len(cols) - cap} more)" if len(cols) > cap else ""
    return ", ".join(cols[:cap]) + more


def typed_view(client: CatalogClient, dataset_id: str, store: dict, descriptor: dict,
               read: bool = True, revision: str | None = None) -> dict | None:
    """Expose a facet store with its numeric columns typed. Attribute tables often store numbers as text
    while the descriptor types the field ``number`` / ``integer``; such a column is cast to BIGINT when
    every value that parses is an exact integer, else DOUBLE. Values that do not parse (``"n/a"``) become NULL.

    Returns ``{"source", "select", "casts": {col: type}, "unparsed": {col: n}, "types": {col: type}, "read"}``
    (``unparsed`` only lists columns with failures; ``types`` is every column's type as the view exposes it).
    One DESCRIBE and one aggregate query over the store decide the types and count failures. The decision is
    cached per table in ``<cache>/<id>/index/<revision>/attributes.json`` for ``client.json_ttl_s``, like catalog JSON;
    the result's ``read`` says whether the table was read in this call (reported to ``cost`` as ``"remote"``,
    size unknown) or the decision came from that cache (``"cache"``). With ``read=False`` nothing is read:
    ``None`` when the decision is not cached."""
    url = store["url"]
    revision = revision or client.revision(dataset_id)   # callers holding the descriptor pass it: no second read
    numeric = _declared_numeric(descriptor)
    cached = _typing_cache(client, dataset_id, revision).get(url)
    fresh = _is_fresh(client, cached, numeric)
    if not (fresh or read):
        return None
    read = not fresh
    if read:
        cost.add(None, "remote")  # the fallback figure, used when the call is not measured over HTTP
        have, casts, unparsed = _decide_types(url, set(numeric))
        _store_typing(client, dataset_id, revision, url, {"time": time.time(), "declared_numeric": numeric,
                                                "columns": have, "casts": casts, "unparsed": unparsed})
    else:
        cost.add(0, "cache")
        have, casts, unparsed = cached["columns"], cached["casts"], cached["unparsed"]
    repl = []
    for c, t in casts.items():
        q = '"' + c.replace('"', '""') + '"'
        repl.append(f"TRY_CAST({q} AS {t}) AS {q}")  # BIGINT is cast from the text: no rounding via DOUBLE
    select = f"* REPLACE ({', '.join(repl)})" if repl else "*"
    return {"source": url, "select": select, "casts": casts, "unparsed": unparsed,
            "types": {c: casts.get(c, t) for c, t in have.items()}, "read": read}


def _declared_numeric(descriptor: dict) -> list[str]:
    """The columns the descriptor declares ``number`` or ``integer``, sorted."""
    declared = {}
    for layer in descriptor.get("vector_layers") or []:
        for name, dtype in (layer.get("fields") or {}).items():
            declared.setdefault(name, str(dtype).lower())
    return sorted(c for c, t in declared.items() if t in ("number", "integer"))


def _is_fresh(client: CatalogClient, cached: dict | None, numeric: list[str]) -> bool:
    """Whether a cached typing decision still holds: the same declared numeric columns, within the TTL."""
    return bool(cached) and cached.get("declared_numeric") == numeric \
        and time.time() - float(cached.get("time", 0)) < client.json_ttl_s


def gate_table(client: CatalogClient, dataset_id: str, store: dict, columns: set[str] | None,
               confirm_large: bool, typing: bool = False) -> dict | None:
    """``None`` when an attribute table may be read as asked, else the ``needs_confirmation`` result.

    The estimate is the compressed bytes of the table's columns whose lowercased name is in ``columns`` (all of
    them when ``columns`` is ``None``), from its footer (``index.store_footer``), plus, when ``typing`` is true
    and the table's typing decision is not cached, the text columns the descriptor declares numeric (the ones
    ``typed_view`` scans), each column counted once. An estimate of 0 passes without the gate. It is an upper
    bound: a filter on a sorted column fetches less. Nothing but the footer is read here, and a table that
    neither the SQL nor an uncached typing reads is not even looked at."""
    import duckdb  # lazy

    from . import index  # lazy: index imports tools

    descriptor, revision = fields_and_revision(client, dataset_id)
    url = store["url"]
    numeric = _declared_numeric(descriptor)
    scan = typing and not _is_fresh(client, _typing_cache(client, dataset_id, revision).get(url), numeric)
    if columns is not None and not columns and not scan:
        return None   # nothing is read, so there is nothing to size
    try:
        footer = index.store_footer(client, dataset_id, url)
    except ValueError as exc:
        if isinstance(exc.__cause__, duckdb.Error):
            raise exc.__cause__ from None   # as the read of an unreadable table always raised
        raise
    sizes = footer["bytes"]
    wanted = {n for n in sizes if columns is None or n.lower() in columns}
    if scan:
        wanted |= {n for n in footer["text"] if n in numeric}
    est = sum(sizes[n] for n in wanted)
    if est == 0:
        return None
    what = (f"reading {len(wanted)} of {len(sizes)} columns of the attribute table {store['name']} of "
            f"{dataset_id} (an upper estimate: the whole of each column read; a filter on a sorted column "
            "fetches less)")
    options = ["DESCRIBE facets lists the columns without reading them"] if columns is None else []
    if len(wanted) > 1 or columns is None:
        options.append("name only the columns the question needs")
    return gate(est, confirm_large, what=what, options=options)


def _decide_types(url: str, numeric: set[str]) -> tuple[dict[str, str], dict[str, str], dict[str, int]]:
    """``(column types as stored, casts, unparsed counts)`` of one attribute table, read from ``url``."""
    con = open_views({"t": {"source": url}})
    try:
        have = {r[0]: str(r[1]).upper() for r in con.execute("DESCRIBE t").fetchall()}
        text_cols = [c for c, t in have.items() if t == "VARCHAR" and c in numeric]
        casts: dict[str, str] = {}
        unparsed: dict[str, int] = {}
        if text_cols:
            aggs = []
            for c in text_cols:
                q = '"' + c.replace('"', '""') + '"'
                x = f"TRY_CAST({q} AS DOUBLE)"
                aggs.append(f"count(*) FILTER (WHERE {q} IS NOT NULL AND {x} IS NULL)")
                aggs.append(f"count(*) FILTER (WHERE {x} IS NOT NULL AND "
                            f"(NOT regexp_full_match({q}, '[+-]?[0-9]+') OR TRY_CAST({q} AS BIGINT) IS NULL))")
                # parses as a number but not as an exact BIGINT (DuckDB rounds '1.5' to 2, so test the text)
            row = con.execute("SELECT " + ", ".join(aggs) + " FROM t").fetchone()
            for i, c in enumerate(text_cols):
                bad, frac = row[2 * i], row[2 * i + 1]
                casts[c] = "DOUBLE" if frac else "BIGINT"
                if bad:
                    unparsed[c] = int(bad)
    finally:
        cost.close(con)
    return have, casts, unparsed


def _typing_path(client: CatalogClient, dataset_id: str, revision: str | None = None) -> Path:
    """``<cache>/<id>/index/<revision>/attributes.json`` (the dataset's current revision when not given)."""
    return index_dir(client, dataset_id, revision or client.revision(dataset_id)) / "attributes.json"


def _typing_cache(client: CatalogClient, dataset_id: str, revision: str) -> dict:
    """The cached typing decisions of a dataset's attribute tables, by table URL (empty when unreadable)."""
    try:
        return json.loads(_typing_path(client, dataset_id, revision).read_text())
    except (OSError, ValueError):
        return {}


def _store_typing(client: CatalogClient, dataset_id: str, revision: str, url: str, entry: dict) -> None:
    """Add one table's decision to the cache file (unique temporary name, then rename)."""
    path = _typing_path(client, dataset_id, revision)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        tmp.write_text(json.dumps({**_typing_cache(client, dataset_id, revision), url: entry}))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def fields_and_revision(client: CatalogClient, dataset_id: str) -> tuple[dict, str]:
    """``(descriptor, revision)``: the descriptor whose ``vector_layers`` declare the field types
    ``typed_view`` reads (the agent descriptor, else the viewer descriptor when only that one has them) and
    the dataset's ``CatalogClient.revision``, taken from the agent descriptor already read."""
    descriptor = client.descriptor(dataset_id)
    revision = client.revision(dataset_id, descriptor)
    if not descriptor.get("vector_layers"):
        found = client.viewer_descriptor(dataset_id)
        descriptor = found[1] if found else descriptor
    return descriptor, revision


def fields_descriptor(client: CatalogClient, dataset_id: str) -> dict:
    """The descriptor whose ``vector_layers`` declare the field types ``typed_view`` reads."""
    return fields_and_revision(client, dataset_id)[0]


def query_facets(client: CatalogClient, dataset_id: str, sql: str, facet: str | None = None,
                 max_rows: int = 200, confirm_large: bool = False) -> dict:
    """Run ONE read-only SELECT against a dataset's facet store, exposed as the view ``facets`` (the
    store's own name, e.g. ``expression`` or ``properties``, works as an alias).

    ``facet`` picks the store by name when a dataset has several. Returns the bounded result of
    ``run_select`` plus ``facet``, ``source`` (the file's URL) and ``schema`` — the file's REAL columns,
    (numeric columns stored as text are exposed as BIGINT / DOUBLE, see ``typed_view``; ``casts`` and
    ``unparsed`` report it), which can differ from what the descriptor advertises (``missing_columns`` lists advertised-but-absent
    ones). A read of columns larger than the limit (``gate_table``; ``count(*)`` reads none) returns the
    ``needs_confirmation`` result unchanged, before anything but the footer is read."""
    import duckdb  # lazy

    client.entry(dataset_id)  # unknown id -> DatasetNotFound with suggestions
    stores = facet_assets(client, dataset_id)
    if not stores:
        raise ValueError(f"{dataset_id} has no facet store (Visium datasets have none). "
                         "describe_dataset lists a dataset's facets; download + query reads the features.")
    names = [s["name"] for s in stores]
    if facet:
        store = next((s for s in stores if s["name"] == facet), None)
        if store is None:
            raise ValueError(f"{dataset_id} has no facet store named {facet!r}; available: {', '.join(names)}")
    elif len(stores) > 1:
        raise ValueError(f"{dataset_id} has several facet stores; pass facet= one of: {', '.join(names)}")
    else:
        store = stores[0]

    refused = gate_table(client, dataset_id, store, sql_columns(sql), confirm_large, typing=True)
    if refused is not None:
        return refused
    descriptor, revision = fields_and_revision(client, dataset_id)
    view = typed_view(client, dataset_id, store, descriptor, revision=revision)
    cost.add(None, "remote")   # this call reads the table itself, even when its typing came from the cache
    con = open_views({"facets": {"source": view["source"], "select": view["select"]}})
    try:
        # Agents often write FROM <store name> (e.g. FROM expression) because that is the name
        # describe_dataset shows: accept it as an alias of the `facets` view instead of failing.
        if store["name"].isidentifier() and store["name"].lower() != "facets":
            con.execute(f'CREATE VIEW "{store["name"]}" AS SELECT * FROM facets')
        schema = [{"name": r[0], "type": r[1]} for r in con.execute("DESCRIBE facets").fetchall()]
        cols = [c["name"] for c in schema]
        try:
            result = run_select(con, sql, max_rows=max_rows)
        except (duckdb.BinderException, duckdb.CatalogException) as exc:
            first = str(exc).split("\n", 1)[0]
            raise ValueError(f"{first} The view is named `facets`. Available columns: {_names(cols)}") from exc
    finally:
        cost.close(con)
    shown, used = [], 2
    for entry in schema[:MAX_SCHEMA_COLUMNS]:     # the leading entries that fit MAX_SCHEMA_CHARS
        used += len(json.dumps(entry)) + 2
        if shown and used > MAX_SCHEMA_CHARS:
            break
        shown.append(entry)
    out = {**result, "facet": store["name"], "layout": store["layout"], "source": store["url"],
           "n_columns": len(schema), "schema": shown, "casts": view["casts"]}
    if len(shown) < len(schema) and len(shown) < MAX_SCHEMA_COLUMNS:
        out["schema_omitted"] = len(schema) - len(shown)
    if view["unparsed"]:
        out["unparsed"] = view["unparsed"]
    missing = [c for c in store["columns"] if c not in cols]
    if missing:
        out["missing_columns"] = missing[:MAX_SCHEMA_COLUMNS]
    return out

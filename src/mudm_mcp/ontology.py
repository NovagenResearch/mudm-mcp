"""query_ontology: SQL over the catalog-wide ontology tables, which belong to no dataset.

``ontologies/index.json`` names the current edition and its Parquet tables, so a new edition needs no release of
this server. The files of an edition never change."""
from __future__ import annotations

from . import cost
from .catalog_client import CatalogClient
from .levels import gate
from .sandbox import open_views, run_select
from .tools import sql_references
from .vocab import _inside_catalog

INDEX = ("ontologies", "index.json")
NO_TABLES = "This catalog has no ontology tables."
BROKEN = "The ontology index of this catalog cannot be read."
ABOUT = ("edition", "state", "rows", "reviewed_rows", "note", "readme")   # handed on from the index as they are


def _index(client: CatalogClient) -> dict | None:
    """The ontology index, ``None`` when the catalog has none. ``ValueError`` when it is broken or out of reach."""
    import httpx  # lazy

    try:
        doc = client._try_fetch_json(*INDEX)
    except httpx.HTTPError as exc:
        raise ValueError(f"The ontology index of this catalog could not be fetched: {exc}") from exc
    except ValueError as exc:   # no JSON
        raise ValueError(BROKEN) from exc
    if doc is None:
        return None
    if not isinstance(doc, dict):
        raise ValueError(BROKEN)
    tables = doc.get("tables")
    if doc.get("edition") and not (isinstance(tables, dict) and tables
                                   and len({n.lower() for n in tables}) == len(tables)):
        raise ValueError(BROKEN)
    return doc


def edition(client: CatalogClient) -> dict:
    """``{"about": {"edition", "state", "rows", "reviewed_rows", "note", "readme"}, "tables": {name: {"url",
    "bytes"}}}`` of the current edition. Without one ``edition`` is ``None`` and there are no tables.
    ``reviewed_rows`` of ``rows`` are reviewed by people; ``None`` where the index does not say: not known, never 0.
    ``bytes`` comes from the index, or from the file when the index gives no usable number."""
    doc = _index(client)
    if doc is None:
        return {"about": dict.fromkeys(ABOUT) | {"note": NO_TABLES}, "tables": {}}
    about = {k: doc.get(k) for k in ABOUT}
    tables: dict[str, dict] = {}
    for name, spec in (doc["tables"] if about["edition"] else {}).items():
        spec = spec if isinstance(spec, dict) else {}
        rel = _inside_catalog(client, str(spec.get("href") or ""))
        if not name.isidentifier():
            raise ValueError(f"The ontology index names a table that cannot be a view: {name!r}")
        if rel is None:
            raise ValueError(f"The ontology index lists a table outside this catalog: {name!r}")
        size = spec.get("bytes")
        known = type(size) is int and size >= 0   # not a bool
        tables[name] = {"url": client.url(rel), "bytes": size if known else client.part_size("", rel)}
    return {"about": about, "tables": tables}


def query_ontology(client: CatalogClient, sql: str, max_rows: int = 200, confirm_large: bool = False) -> dict:
    """Run ONE read-only SELECT over the tables of the current edition, each a view of its own name.

    Returns the bounded result of ``run_select`` plus ``ontology`` (which edition, how many rows are reviewed, its
    note), ``{"status": "no_edition", "ontology"}`` when there is no edition now, or the ``needs_confirmation``
    result."""
    import duckdb  # lazy

    found = edition(client)
    about, tables = found["about"], found["tables"]
    if not tables:
        return {"status": "no_edition", "ontology": about}
    refs = sql_references(sql)
    read = None if refs is None else refs["tables"]
    if read is None or not read <= {n.lower() for n in tables} | refs["ctes"]:
        read = {n.lower() for n in tables}   # it may read anything, a table by its address too
    sizes = [t["bytes"] for n, t in tables.items() if n.lower() in read]
    refused = gate(None if None in sizes else sum(sizes), confirm_large, what="reading the ontology tables",
                   options=["name only the table the question needs"])
    if refused is not None:
        return refused
    cost.add(None, "remote")
    unreadable = (duckdb.HTTPException, duckdb.IOException, duckdb.InvalidInputException,
                  duckdb.PermissionException)   # the last: a file missing from a local catalog
    try:
        con = open_views({n: {"source": t["url"]} for n, t in tables.items()})
    except unreadable as exc:
        raise ValueError(_unreadable(about, exc)) from exc
    try:
        try:
            result = run_select(con, sql, max_rows=max_rows)
        except (duckdb.BinderException, duckdb.CatalogException) as exc:
            columns = {n: [r[0] for r in con.execute(f'DESCRIBE "{n}"').fetchall()] for n in tables}
            views = "; ".join(f"{n}({', '.join(names)})" for n, names in columns.items())
            raise ValueError(f"{str(exc).splitlines()[0]} Views and columns: {views}") from exc
        except (duckdb.HTTPException, duckdb.IOException) as exc:
            raise ValueError(_unreadable(about, exc)) from exc
    finally:
        cost.close(con)
    return {**result, "ontology": about}


def _unreadable(about: dict, exc: Exception) -> str:
    """What to tell an agent when the files of the edition do not open: DuckDB's own message names only a status."""
    return (f"The tables of ontology edition {about['edition']} cannot be read now. The index that names it is kept "
            f"for up to 24 hours, so the edition may have been withdrawn since; until then use search_features. {str(exc).splitlines()[0]}")

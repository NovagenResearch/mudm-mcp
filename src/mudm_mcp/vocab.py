"""search_features: find datasets by what they CONTAIN (attribute names, gene and marker names, categorical
values such as cell types) without knowing a dataset id.

Each dataset has a small vocabulary, built once per revision and cached at
``<cache>/<id>/index/<revision>/vocab.json`` (a revision's files do not change, so there is no age check;
a file written under earlier rules, without the current ``FORMAT``, is built again).
Building one reads: the attribute tables' column names and, for text columns that are categorical, their
value counts; the tag keys of one coarsest leaf; and the gene / marker names from the catalog's
``gene_list`` asset (else ``DISTINCT gene`` of a long expression table). Every read is bounded
(``MAX_VALUE_BYTES``) and reported to ``cost``.
"""
from __future__ import annotations

import contextvars
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from . import cost
from .catalog_client import CatalogClient, _tmp_path
from .facets import fields_and_revision, typed_view
from .levels import gate, index_dir, open_level
from .sandbox import open_views
from .tools import facet_assets, filter_entries

MAX_VALUE_BYTES = 50_000_000     # compressed bytes of text columns one table may cost; above it: names only
MAX_DISTINCT = 10_000            # a text column with more distinct values is not categorical
MAX_NAMES = 100_000              # names kept per dataset (a whole-transcriptome panel lists about 25,000)
MAX_TAG_KEYS = 200
MAX_TEXT = 120                   # characters of a name or value kept
WORKERS = 8
MAX_LIMIT = 50
MAX_LIST_BYTES = 5_000_000       # a catalog name list larger than this is ignored
RESPONSE_BUDGET_CHARS = 19_000   # compact JSON of the whole result (room is left for a cost block)
MAX_NOT_SEARCHED = 30
FORMAT = 2                       # of vocab.json; a file written under earlier rules (names cut unreported) is rebuilt
_PREFIXES = ("m_", "g_")


class OutOfBudget(Exception):
    """A table's read does not fit in what is left of the call's byte budget: the dataset is not read now and
    nothing of it is cached, so a later call (with a new budget) continues."""


def _src(url: str) -> str:
    return url if url.startswith(("http://", "https://")) else str(Path(url).resolve())


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _lit(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _footer(con, src: str) -> tuple[int, dict[str, list[int]]]:
    """``(footer bytes, {column: compressed bytes of each row group})`` of one Parquet file."""
    footer = con.execute(f"SELECT max(footer_size) FROM parquet_file_metadata({_lit(src)})").fetchone()[0]
    sizes: dict[str, list[int]] = {}
    for col, size in con.execute("SELECT path_in_schema, total_compressed_size FROM "
                                 f"parquet_metadata({_lit(src)}) ORDER BY row_group_id").fetchall():
        sizes.setdefault(col, []).append(int(size or 0))
    return int(footer or 0), sizes


def _permanent(exc: BaseException) -> bool:
    """Whether ``exc`` says a file the catalog lists does not exist (HTTP 403 / 404 / 410, a missing local
    file) or is a logic error of ours (``ValueError``): remembered, not retried. Anything else (timeout,
    connection error, HTTP 5xx, unclassified) is transient."""
    if isinstance(exc, (FileNotFoundError, ValueError)):
        return True
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None:
        return status in (403, 404, 410)
    text = str(exc)
    return any(t in text for t in ("No files found", "No such file", "does not exist", "HTTP 403", "HTTP 404",
                                   "HTTP 410", "Not Found", "Forbidden"))


def _inside_catalog(client: CatalogClient, href: str) -> str | None:
    """The catalog-relative path of ``href`` when it points inside the catalog (a relative href, an href
    under an HTTP catalog's base URL, a path under a directory catalog's root), else ``None``."""
    if "://" in href:
        if client.is_http and href.startswith(client.base_url + "/"):
            rel = href[len(client.base_url) + 1:]
        else:
            return None
    elif Path(href).is_absolute():
        if client.is_http:
            return None
        try:
            rel = Path(href).resolve().relative_to(client._local_root.resolve()).as_posix()
        except (ValueError, OSError):
            return None
    else:
        rel = href
    return rel if rel and ".." not in rel.split("/") else None


def _gene_list(client: CatalogClient, descriptor: dict) -> list[str] | None:
    """The names in the descriptor's ``gene_list`` asset (a JSON list of strings), read through
    ``client.fetch`` from inside the catalog only; ``None`` when there is none, it lies outside the
    catalog, is missing, is larger than ``MAX_LIST_BYTES`` or is not a list of strings. A transient read
    error propagates."""
    asset = client._asset(descriptor, "gene_list")
    rel = _inside_catalog(client, str((asset or {}).get("href") or ""))
    if rel is None:
        return None
    try:
        body = client.fetch(rel)
    except Exception as exc:
        if _permanent(exc):
            return None
        raise
    if len(body) > MAX_LIST_BYTES:
        return None
    try:
        names = json.loads(body)
    except ValueError:
        return None
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        return None
    return [n[:MAX_TEXT] for n in names if n]   # bounded by MAX_LIST_BYTES; _build applies MAX_NAMES


def _table(client: CatalogClient, dataset_id: str, store: dict, descriptor: dict, revision: str,
           want_genes: bool, out_names: list, out_values: dict, skipped: list) -> None:
    """Add one attribute table's column names, categorical text values and (long layout, when
    ``want_genes``) gene names to the vocabulary under construction."""
    long = store.get("layout") == "long"
    if long and not want_genes:
        return   # the catalog's name list stands in for the table: it is not read
    con = open_views({"t": {"source": store["url"]}})
    try:
        src = _src(store["url"])
        footer, sizes = _footer(con, src)
        cost.add(footer, "remote", estimated=True)
        have = {r[0]: str(r[1]).upper() for r in con.execute("DESCRIBE t").fetchall()}
        if not long:
            out_names += [{"name": c[:MAX_TEXT], "kind": "column"} for c in have]
        text = [c for c, t in have.items() if t == "VARCHAR" and not long]
        if long and want_genes and have.get("gene") == "VARCHAR":
            text = ["gene"]
        if not text:
            return
        if sum(sum(sizes.get(c, [0])) for c in text) > MAX_VALUE_BYTES:
            skipped.append(store["name"])
            return
        wanted = sum(sum(sizes.get(c, [0])) for c in text)   # the typing read below scans a subset of these
        refused = gate(wanted, False, what=f"reading {len(text)} text columns of the attribute table "
                                           f"{store['name']} of {dataset_id}", options=[], kept=True)
        if refused is not None:
            raise OutOfBudget(refused["hint"])
        cost.add(wanted, "remote", estimated=True)
        if not long:   # numbers stored as text are not categories
            view = typed_view(client, dataset_id, store, descriptor, revision=revision)
            text = [c for c in text if view["types"].get(c) == "VARCHAR"]
        most = MAX_NAMES + 1 if long else MAX_DISTINCT + 2   # gene names are names, not categorical values
        for c in text:
            rows = con.execute(f"SELECT {_q(c)}, count(*) FROM t GROUP BY 1").fetchmany(most)
            found = [(str(v)[:MAX_TEXT], int(n)) for v, n in rows if v is not None]
            n_nonnull = sum(n for _, n in found)
            if long:
                out_names += [{"name": v, "kind": "gene"} for v, _ in found]
            elif len(rows) <= MAX_DISTINCT and len(found) < n_nonnull:
                bucket = out_values.setdefault(c, {})
                for v, n in found:
                    bucket[v] = bucket.get(v, 0) + n
    finally:
        cost.close(con)


def _tag_keys(client: CatalogClient, dataset_id: str) -> list[str]:
    """The tag keys of the first row of one leaf of the default layer's coarsest level."""
    level = open_level(client, dataset_id)
    src = level.sources[0]
    if not src.startswith(("http://", "https://")) and not Path(src).is_file():
        raise FileNotFoundError(src)   # a listed leaf that does not exist: permanent
    con = open_views({"t": {"source": src, "hive": False}})
    try:
        footer, sizes = _footer(con, _src(src))
        cost.add(footer + (sizes.get("tags") or [0])[0], "remote", estimated=True)
        if "tags" not in {r[0] for r in con.execute("DESCRIBE t").fetchall()}:
            return []
        row = con.execute("SELECT map_keys(tags) FROM t LIMIT 1").fetchone()
        return [str(k)[:MAX_TEXT] for k in (row[0] if row and row[0] else [])][:MAX_TAG_KEYS]
    finally:
        cost.close(con)


def _build(client: CatalogClient, dataset_id: str) -> dict:
    descriptor, revision = fields_and_revision(client, dataset_id)
    stores = facet_assets(client, dataset_id)
    genes = _gene_list(client, descriptor)
    if genes is None:
        genes = _gene_list(client, client.descriptor(dataset_id))
    names: list[dict] = []
    values: dict[str, dict[str, int]] = {}
    skipped: list[str] = []
    for store in stores:
        try:
            _table(client, dataset_id, store, descriptor, revision, genes is None, names, values, skipped)
        except Exception as exc:
            if not _permanent(exc):
                raise   # transient: nothing is cached for this dataset
            # a listed file that does not exist contributes nothing
    try:
        names += [{"name": k, "kind": "tag"} for k in _tag_keys(client, dataset_id)]
    except Exception as exc:
        if not _permanent(exc):
            raise
    seen: set[str] = set()
    unique = []
    for n in names + [{"name": g, "kind": "listed"} for g in genes or []]:
        key = _strip(n["name"])
        if key not in seen:   # one entry per name: a column or tag wins over a name-list entry
            seen.add(key)
            unique.append(n)
    out: dict = {"format": FORMAT, "names": unique[:MAX_NAMES], "values": values}
    if len(unique) > MAX_NAMES:
        out["names_dropped"] = len(unique) - MAX_NAMES   # never cut without saying so: search_features reports it
    if skipped:
        out["values_skipped"] = skipped
    return out


def _strip(name: str) -> str:
    low = name.lower()
    return low[2:] if low.startswith(_PREFIXES) else low


def dataset_vocab(client: CatalogClient, dataset_id: str) -> dict:
    """``{"format", "names": [{"name", "kind": "column" | "tag" | "gene" | "listed"}],
    "values": {attribute: {value: count}}}``
    (plus ``"values_skipped"``: the tables too large to read values from, and ``"names_dropped"``: how many
    names beyond ``MAX_NAMES`` were not kept, a lower bound when they were read from a long table) of one
    dataset, cached per
    revision. A file the catalog lists but that does not exist is remembered (the vocabulary holds what could
    be read); any other failure raises and nothing is cached, so the next call tries again."""
    revision = client.revision(dataset_id)
    path = index_dir(client, dataset_id, revision) / "vocab.json"
    found = _read(path)
    if found is not None:
        cost.add(0, "cache")
        return found
    built = _build(client, dataset_id)
    tmp = _tmp_path(path)
    try:
        tmp.write_text(json.dumps(built))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return built


def _read(path: Path) -> dict | None:
    """The vocabulary cached at ``path`` when it was written under the current rules (``FORMAT``), else
    ``None``: a missing, unreadable or older file is built again."""
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) and found.get("format") == FORMAT else None


def _cached(client: CatalogClient, dataset_id: str) -> bool:
    try:
        return _read(index_dir(client, dataset_id, client.revision(dataset_id)) / "vocab.json") is not None
    except Exception:
        return False


def _one(client: CatalogClient, dataset_id: str, deadline: float) -> dict | None:
    """The vocabulary of one dataset; ``None`` when it is not cached and the deadline has passed, or when
    reading it failed for a transient reason."""
    if not _cached(client, dataset_id) and time.monotonic() >= deadline:
        return None
    try:
        return dataset_vocab(client, dataset_id)
    except Exception:
        return None   # transient: reported as not searched, tried again next call


def _hits(words: list[str], vocabulary: dict) -> list[tuple]:
    """``(attribute, value, count, kind)`` of every name or value of one vocabulary that contains all words."""
    found = []
    for n in vocabulary.get("names") or []:
        text = _strip(n["name"])
        if all(w in text for w in words):
            if n["kind"] in ("gene", "listed"):
                found.append(("gene" if n["kind"] == "gene" else "gene_list", n["name"], None, n["kind"]))
            else:
                found.append((n["name"], None, None, n["kind"]))
    for attribute, counts in (vocabulary.get("values") or {}).items():
        for value, count in counts.items():
            if all(w in value.lower() for w in words):
                found.append((attribute, value, count, "value"))
    return found


def search_features(client: CatalogClient, q: str, modality: str | None = None, organism: str | None = None,
                    technique: str | None = None, limit: int = 25, time_limit_s: float = 45.0) -> dict:
    """Search the CONTENT of the catalog's datasets: attribute names, gene and marker names (prefixes ``m_``
    and ``g_`` are ignored) and categorical values such as cell types. Case-insensitive; every word of ``q``
    must occur in the same name or value. Datasets are narrowed with the ``search_datasets`` filters. Returns
    ``{"q", "n_datasets_searched", "matches": [{"dataset", "label", "attribute", "value", "count", "kind"}],
    "not_searched", "note"}``, matches by count (the attribute-table rows with that value) descending, names
    last. Datasets without a cached vocabulary are read with 8 workers until ``time_limit_s``; the rest are
    listed in ``not_searched``, and calling again continues. The reads of one call are charged to its byte
    budget (``levels.gate``, the compressed bytes of the text columns read): a dataset that no longer fits is
    not read and not cached, and is listed in ``not_searched``. A dataset with more than ``MAX_NAMES`` names
    keeps the first ones only, and ``note`` names every such dataset."""
    words = str(q or "").lower().split()
    if not words:
        raise ValueError("q is empty: give a gene, marker, attribute name or value to look for.")
    limit = max(1, min(int(limit), MAX_LIMIT))
    entries = filter_entries(client.entries(), "", modality, organism, technique)
    deadline = time.monotonic() + max(0.0, float(time_limit_s))
    pool = ThreadPoolExecutor(max_workers=WORKERS)
    try:
        futures = {}
        for e in entries:   # each task needs its own copy of the caller's context (the cost tracker)
            ctx = contextvars.copy_context()
            futures[pool.submit(ctx.run, _one, client, e["id"], deadline)] = e
        wait(futures, timeout=max(0.0, deadline - time.monotonic()) + 5.0)
        done = {e["id"]: f.result() for f, e in futures.items() if f.done() and not f.cancelled()}
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    matches, searched, skipped_values, cut_names = [], 0, [], []
    for e in entries:
        vocabulary = done.get(e["id"])
        if vocabulary is None:
            continue
        searched += 1
        if vocabulary.get("values_skipped"):
            skipped_values.append(e["id"])
        if vocabulary.get("names_dropped"):
            cut_names.append(e["id"])
        for attribute, value, count, kind in _hits(words, vocabulary):
            matches.append({"dataset": e["id"], "label": e.get("label"), "attribute": attribute,
                            "value": value, "count": count, "kind": kind})
    matches.sort(key=lambda m: (m["count"] is None, -(m["count"] or 0), m["dataset"], m["attribute"],
                                str(m["value"])))
    pending = [e["id"] for e in entries if done.get(e["id"]) is None]
    notes = ["count is the number of attribute-table rows with that value, not a number of features at a level."]
    if pending:
        notes.append(f"{len(pending)} dataset(s) were not searched within {time_limit_s:g} s; call again to "
                     "continue (finished vocabularies are cached).")
    if skipped_values:
        notes.append("Values were not read for " + ", ".join(skipped_values[:MAX_NOT_SEARCHED])
                     + " (attribute tables too large); only their column and gene names are searched.")
    if cut_names:
        notes.append(f"The last names were not kept for {', '.join(cut_names[:MAX_NOT_SEARCHED])} (more than "
                     f"{MAX_NAMES:,} names in a dataset); a name not found there may be among them.")
    shown = matches[:limit]
    out = {"q": str(q), "n_datasets_searched": searched, "n_matches": len(matches), "matches": [],
           "not_searched": pending[:MAX_NOT_SEARCHED], "note": ""}
    if len(pending) > MAX_NOT_SEARCHED:
        out["n_not_searched"] = len(pending)
    listed = 'Matches of kind "listed" come from the dataset\'s name list in the catalog: gene names for ' \
             "transcript panels, cell-type or cluster labels for other techniques."
    reserve = len(_compact(out)) + sum(len(n) for n in notes) + len(listed) + 200   # note, truncated, left out
    used, kept = reserve, 0
    for m in shown:
        used += len(_compact(m)) + 1
        if used > RESPONSE_BUDGET_CHARS:
            break
        kept += 1
    out["matches"] = shown[:kept]
    if any(m["kind"] == "listed" for m in out["matches"]):
        notes.append(listed)
    if kept < len(shown):
        out["truncated"] = True
        notes.append(f"{len(matches) - kept} further matches were left out to keep the response small; "
                     "narrow q or the filters.")
    out["note"] = " ".join(notes)
    return out


def _compact(obj) -> str:
    return json.dumps(obj, separators=(",", ":"))

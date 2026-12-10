"""Levels of detail of a dataset's ``features.parquet``: resolve a zoom argument, list one level's leaves (the
catalog URLs, or the downloaded copy when every leaf is in the cache), read sizes from Parquet footers, and
the size gate every fetch passes through.

Footers are not small: where the geometry columns carry min/max statistics a leaf's footer is hundreds of
kilobytes (hemibrain: about 320 KB for 19 rows), so reading every footer of a level is a fetch like any
other. The footer statistics gathered when a level's skeleton is built are cached next to it
(``footer_table``) and reused, so geometry sizes are not fetched twice.

``tools`` imports this module, so ``tools`` is imported lazily inside the functions that need it.
"""
from __future__ import annotations

import contextvars
import os
import queue
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from . import cost
from .catalog_client import CatalogClient, _tmp_path
from .units import resolve_units

if TYPE_CHECKING:
    import pyarrow as pa

MAX_SCAN_FILES = 5000   # a level with more leaves is not scanned without confirm_large: minutes over HTTP
FOOTER_WORKERS = 8
CHEAP_COLUMNS = ("feature_id", "tile_x", "tile_y", "tile_d", "geom_type", "tags")
FOOTER_COLUMNS = ("part", "n_rows", "footer_bytes", "cheap_bytes", "positions_bytes", "indices_bytes",
                  "positions_uncompressed_bytes", "indices_uncompressed_bytes")


def resolve_zoom(feat: dict, zoom: int | str | None, zooms: list[int] | None = None) -> int:
    """The zoom a level argument names: ``None``, ``""`` and ``"coarsest"`` mean the coarsest zoom, ``"max"``
    the full-resolution one, anything else must be one of ``feat["zooms"]`` (an int or its text). ``zooms``
    (ascending) narrows the choice of coarsest and finest to those zooms, as for one layer."""
    word = zoom.strip().lower() if isinstance(zoom, str) else zoom
    if word in (None, "", "coarsest"):
        return (zooms or feat["zooms"])[0]
    if word == "max":
        return zooms[-1] if zooms else feat["full_res_zoom"]
    try:
        z = int(word)
    except (TypeError, ValueError):
        z = None
    if z not in feat["zooms"]:
        raise ValueError(f"zoom {zoom!r} is not available; valid zooms: {', '.join(map(str, feat['zooms']))} "
                         '(or "coarsest", "max")')
    return z


@dataclass
class Level:
    """One zoom (and one layer, for layered 2D data) of a dataset. ``parts`` are the catalog-relative leaf
    names; ``sources[i]`` is where ``parts[i]`` is read from: the downloaded file when ``local``, else the
    catalog URL (a local path for a local-directory catalog). ``units`` is ``units.resolve_units``;
    ``revision`` is ``CatalogClient.revision`` of the dataset when the level was opened."""
    dataset_id: str
    zoom: int
    layer: str | None
    dims: int
    parts: list[str]
    sources: list[str]
    local: bool
    units: dict
    revision: str
    finest: int                    # the finest zoom at which this level's layer has leaves
    declared_total: int | None     # the catalog entry's feature_count, when it counts this layer's features


def layer_zooms(feat: dict) -> dict[str | None, list[int]]:
    """For each layer of a features index (``None`` for unnamed parts), the ascending zooms with leaves."""
    from . import tools  # lazy: tools imports levels

    found: dict[str | None, set[int]] = {}
    for p in feat["parts"]:
        found.setdefault(tools._part_layer(p), set()).add(tools._part_zoom(p))
    return {layer: sorted(zs) for layer, zs in found.items()}


def default_layer(kind: str | None, zooms_by_layer: dict) -> str | None:
    """``"cells"`` for a non-3D dataset that has it at any zoom, else the only layer (``None`` when the parts
    are unnamed); several layers and no ``cells`` is a ``ValueError`` listing them."""
    names = [l for l in zooms_by_layer if l]
    if kind != "3d" and "cells" in names:
        return "cells"
    if len(zooms_by_layer) == 1:
        return next(iter(zooms_by_layer))
    raise ValueError(f"the dataset has several layers; pass layer= one of: {', '.join(names)}")


def open_level(client: CatalogClient, dataset_id: str, zoom: int | str | None = None,
               layer: str | None = None) -> Level:
    """Resolve ``layer`` first (default: ``default_layer``), then ``zoom`` among that layer's zooms (default:
    the layer's coarsest; ``"max"``: its finest) to a ``Level``. Reads from the cache when every leaf of the level is downloaded
    under ``<cache>/<id>/features/``. Listing the leaves reads catalog JSON only."""
    from . import tools  # lazy: tools imports levels

    feat = client.features(dataset_id)
    if not feat:
        raise ValueError(f"{dataset_id}: no features.parquet is published for this dataset")
    entry, descriptor = client.entry(dataset_id), client.descriptor(dataset_id)
    kind = descriptor.get("mudm:kind") or entry.get("kind")
    by_layer = layer_zooms(feat)
    if not by_layer:
        raise ValueError(f"{dataset_id}: no files are published")
    try:
        if layer and layer not in by_layer:
            if list(by_layer) == [None]:
                raise ValueError(f"layer {layer!r} not found in {dataset_id}: "
                                 "the dataset has one unnamed layer; omit layer")
            raise ValueError(f"layer {layer!r} not found in {dataset_id}; "
                             f"available: {', '.join(l for l in by_layer if l)}")
        try:
            default = default_layer(kind, by_layer)
        except ValueError:
            if not layer:
                raise
            default = None   # several layers and no default: an explicit layer is still fine
        layer = layer or default
        z = resolve_zoom(feat, zoom, by_layer[layer])
    except ValueError as exc:
        raise ValueError(exc if str(exc).startswith("layer ") else f"{dataset_id}: {exc}") from None
    if z not in by_layer[layer]:
        raise ValueError(f"layer {layer!r} of {dataset_id} has no files at zoom {z}; "
                         f"it exists at zooms: {', '.join(map(str, by_layer[layer]))}")
    parts = [p for p in feat["parts"] if tools._part_zoom(p) == z and tools._part_layer(p) == layer]
    count = entry.get("feature_count")
    declared = count if type(count) is int and count > 0 and layer == default else None
    revision = client.revision(dataset_id, descriptor)
    root = tools._features_root(client, dataset_id, None)
    local = held(root, z, parts, revision, dataset_id, root_kind(client, dataset_id, root, feat["base"]) == "catalog")
    sources = [str(root / p) for p in parts] if local else [client.url(feat["base"], p) for p in parts]
    return Level(dataset_id=dataset_id, zoom=z, layer=layer, dims=3 if kind == "3d" else 2, parts=parts,
                 sources=sources, local=local, units=resolve_units(entry, descriptor), revision=revision,
                 finest=by_layer[layer][-1], declared_total=declared)


def dataset_cache_dir(client: CatalogClient, dataset_id: str) -> Path:
    """``<cache>/<id>``, the one place every cache path of a dataset starts. The id comes from the catalog, so
    it must be a single plain path part (not empty, ``.`` or ``..``, no separator, not absolute); anything
    else is a ``ValueError``, before any file is touched."""
    text = str(dataset_id)
    if text in ("", ".", "..") or any(ch in text for ch in ("/", "\\", os.sep, "\0")):
        raise ValueError(f"invalid dataset id {dataset_id!r}: it must be one plain path part")
    return Path(client.cache_dir) / text


def root_kind(client: CatalogClient, dataset_id: str, root: Path, base: str) -> str:
    """What a features ``root`` is: ``"catalog"`` (a local-directory catalog's own leaf directory: always
    current, never stamped or cleaned), ``"default"`` (the server's ``<cache>/<id>/features``: its stale
    leaves may be removed) or ``"custom"`` (a directory the caller chose: nothing in it is ever removed)."""
    try:
        here = Path(root).resolve()
        if not client.is_http and here == Path(client.url(base)).resolve():
            return "catalog"
        if here == (dataset_cache_dir(client, dataset_id) / "features").resolve():
            return "default"
    except OSError:
        pass
    return "custom"


def zoom_stamp(root: Path, zoom: int) -> Path:
    """The stamp of one downloaded zoom: ``<root>/zoom=<zoom>/.revision``. Two lines: the revision its leaves
    came from, then the dataset id."""
    return Path(root) / f"zoom={zoom}" / ".revision"


def read_stamp(root: Path, zoom: int) -> tuple[str, str | None] | None:
    """``(revision, dataset id or None)`` of a zoom's stamp (a one-line stamp has no dataset id); ``None``
    when the stamp is absent, empty or unreadable."""
    try:
        lines = zoom_stamp(root, zoom).read_text().splitlines()
    except (OSError, ValueError):
        return None
    lines = [ln.strip() for ln in lines]
    if not lines or not lines[0]:
        return None
    return lines[0], (lines[1] or None) if len(lines) > 1 else None


def write_stamp(root: Path, zoom: int, revision: str, dataset_id: str) -> None:
    """Write a zoom's stamp under a unique temporary name, then rename."""
    path = zoom_stamp(root, zoom)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        tmp.write_text(f"{revision}\n{dataset_id}\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def stamp_problem(root: Path, zoom: int, revision: str, dataset_id: str) -> str | None:
    """``"revision"`` when the zoom's stamp names another revision, ``"dataset"`` when it names another dataset,
    else ``None`` (current, absent or without a dataset id)."""
    stamp = read_stamp(root, zoom)
    if stamp is None:
        return None
    if stamp[1] is not None and stamp[1] != dataset_id:
        return "dataset"
    return None if stamp[0] == revision else "revision"


def held(root: Path, zoom: int, parts: list[str], revision: str, dataset_id: str, catalog: bool = False) -> bool:
    """Whether ``parts`` (leaves of ``zoom``) are all under ``root`` and from ``revision`` of ``dataset_id``. A
    stamp naming another revision or dataset means no (nothing is written or removed). Leaves without a stamp
    (downloaded before stamps existed) are adopted: the stamp is written (a failure is ignored) and they count
    as held. ``catalog``: ``root`` is the catalog's own directory, always current and never stamped."""
    root = Path(root)
    if not all((root / p).is_file() for p in parts):
        return False
    if catalog:
        return True
    if read_stamp(root, zoom) is None:
        try:
            write_stamp(root, zoom, revision, dataset_id)
        except OSError:
            pass
        return True
    return stamp_problem(root, zoom, revision, dataset_id) is None


def index_dir(client: CatalogClient, dataset_id: str, revision: str) -> Path:
    """``<cache>/<id>/index/<revision>``: where the derived tables of that revision live. Creating it removes
    every other entry directly inside ``<cache>/<id>/index/`` (older revisions and the flat files of earlier
    versions); an existing directory is left as it is. Nothing outside ``index/`` is touched."""
    parent = dataset_cache_dir(client, dataset_id) / "index"
    path = parent / revision
    if path.is_dir():
        return path
    parent.mkdir(parents=True, exist_ok=True)
    try:
        path.mkdir()
    except FileExistsError:
        return path
    for entry in parent.iterdir():
        if entry == path:
            continue
        try:
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry, ignore_errors=True)
            else:
                entry.unlink(missing_ok=True)
        except OSError:
            pass
    return path


def index_dir_exists(client: CatalogClient, dataset_id: str) -> bool:
    """Whether ``<cache>/<id>/index`` exists: asking creates nothing, unlike ``index_dir``. Nothing derived
    has been cached for a dataset without it."""
    return (dataset_cache_dir(client, dataset_id) / "index").is_dir()


def sql_literal(text: str) -> str:
    """``text`` as a single-quoted SQL string literal."""
    return "'" + str(text).replace("'", "''") + "'"


REMOTE_BLOCK_BYTES = 65_536


def prepare_http(con) -> bool:
    """What a DuckDB connection needs after ``LOAD httpfs``, before its first HTTP read and before any lock of
    its configuration: a remote block of ``REMOTE_BLOCK_BYTES``, then ``cost.watch(con)`` (returned). DuckDB
    fetches a remote file smaller than its block whole on any read, a footer read included. With the default
    2 MiB block, 96 footers of a 120 MB level cost 98 MB (live, 2026-12-02). With 256 KiB blocks, the 2026-12-05
    build of ``xenium-mouse-brain-coronal`` (851 leaves, many under 256 KiB) cost 59 MB for ``get_lod`` on an
    empty cache; with 64 KiB blocks, 7.8 MB. A smaller block means more requests for a large column read
    (MANC motor neurons: 3.7 to 3.9 s at 256 KiB, 4.6 to 4.7 s at 64 KiB, 2026-12-10)."""
    import duckdb  # lazy

    try:
        con.execute(f"SET external_file_cache_remote_max_block_size = {int(REMOTE_BLOCK_BYTES)}")
    except duckdb.Error:
        pass   # a build without the setting reads as it reads; the measured bytes say what that cost
    return cost.watch(con)


def connect(level: Level):
    """A plain DuckDB connection for server-written reads of ``level``'s leaves, with httpfs loaded when they
    are remote. Never for agent SQL (that goes through ``sandbox.open_views``). The caller closes it."""
    import duckdb  # lazy

    con = duckdb.connect()
    try:
        if any(s.startswith(("http://", "https://")) for s in level.sources):
            con.execute("INSTALL httpfs; LOAD httpfs")
            prepare_http(con)
            # A leaf is opened more than once per call (schema, scan, footer sizes): reuse its HEAD
            # response and parsed footer instead of asking the server again.
            con.execute("SET enable_http_metadata_cache=true; SET parquet_metadata_cache=true")
    except BaseException:
        cost.close(con)
        raise
    return con


def unreadable(level: Level, exc: Exception, part: str | None = None) -> ValueError:
    """A ``ValueError`` naming the leaf DuckDB could not read; ``part`` is looked up in the error text when
    not given."""
    text = str(exc)
    if part is None:
        part = next((p for p, s in zip(level.parts, level.sources) if s in text), None)
    return ValueError(f"{level.dataset_id} zoom {level.zoom}: cannot read {part or 'the level files'}: "
                      f"{text.splitlines()[0] if text else type(exc).__name__}")


def level_file(client: CatalogClient, level: Level, stem: str) -> Path:
    """``<cache>/<id>/index/<revision>/<stem>_z<zoom>[_<layer>].parquet``: where per-level derived tables are
    cached (see ``index_dir``)."""
    layer = f"_{level.layer}" if level.layer else ""
    return index_dir(client, level.dataset_id, level.revision) / f"{stem}_z{level.zoom}{layer}.parquet"


def footers_path(client: CatalogClient, level: Level) -> Path:
    return level_file(client, level, "footers")


def write_atomic(table: pa.Table, path: Path) -> None:
    """Write ``table`` to ``path`` under a unique temporary name, then rename: readers never see a partial
    file and concurrent writers never collide."""
    import pyarrow.parquet as pq  # lazy

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        pq.write_table(table, tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def footer_table(client: CatalogClient, level: Level) -> pa.Table | None:
    """The cached footer statistics of ``level`` (``FOOTER_COLUMNS``, one row per part, all byte counts as
    stored in the footers), written when its skeleton was built; ``None`` when there is none yet. A local
    read: it reports nothing to ``cost``."""
    import pyarrow.parquet as pq  # lazy

    path = footers_path(client, level)
    return pq.read_table(path, partitioning=None) if path.is_file() else None


def read_footers(con, level: Level, parts: list[str]) -> pa.Table:
    """Footer statistics (``FOOTER_COLUMNS``) of ``parts``, read from the Parquet footers only (no data
    pages) by ``FOOTER_WORKERS`` concurrent cursors of ``con``. ``cheap_bytes`` is the compressed size of
    ``CHEAP_COLUMNS``. The first unreadable part stops the reads and raises ``unreadable``."""
    import duckdb  # lazy
    import pyarrow as pa

    src = dict(zip(level.parts, level.sources))
    top = "split_part(path_in_schema, ', ', 1)"
    cheap = ", ".join(map(sql_literal, CHEAP_COLUMNS))
    opened = [con.cursor() for _ in range(min(FOOTER_WORKERS, len(parts)))]
    idle: queue.SimpleQueue = queue.SimpleQueue()
    for cur in opened:
        idle.put(cur)

    def read(part: str) -> tuple:
        f = sql_literal(src[part])
        cur = idle.get()
        try:
            row = cur.execute(
                f"SELECT fm.num_rows, fm.footer_size, m.* FROM parquet_file_metadata({f}) fm, ("
                f"SELECT coalesce(sum(total_compressed_size) FILTER (WHERE {top} IN ({cheap})), 0), "
                f"coalesce(sum(total_compressed_size) FILTER (WHERE {top} = 'positions'), 0), "
                f"coalesce(sum(total_compressed_size) FILTER (WHERE {top} = 'indices'), 0), "
                f"coalesce(sum(total_uncompressed_size) FILTER (WHERE {top} = 'positions'), 0), "
                f"coalesce(sum(total_uncompressed_size) FILTER (WHERE {top} = 'indices'), 0) "
                f"FROM parquet_metadata({f})) m").fetchone()
        except duckdb.Error as exc:
            raise unreadable(level, exc, part) from exc
        finally:
            idle.put(cur)
        return (part, *(int(v or 0) for v in row))

    rows: list[tuple] = []
    if parts:
        pool = ThreadPoolExecutor(max_workers=len(opened))
        try:
            rows = list(pool.map(read, parts))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)   # after an error, skip the footers not yet read
            for cur in opened:
                cur.close()
    return pa.table({c: pa.array([r[i] for r in rows], pa.string() if c == "part" else pa.int64())
                     for i, c in enumerate(FOOTER_COLUMNS)})


def geometry_bytes(client: CatalogClient, level: Level, parts: list[str] | None = None) -> dict[str, int]:
    """Compressed bytes of the geometry (``positions`` + ``indices``) in each of ``parts`` (default: every
    leaf of the level): what fetching the geometry of those leaves costs. Taken from ``footer_table`` when
    the level's skeleton has been built; only parts it does not cover are read from their footers."""
    parts = list(dict.fromkeys(level.parts if parts is None else parts))
    known = set(level.parts)
    for p in parts:
        if p not in known:
            raise ValueError(f"{p!r} is not a file of {level.dataset_id} zoom {level.zoom}")
    if not parts:
        return {}
    wanted, sizes = set(parts), {}
    cached = footer_table(client, level)
    if cached is not None:
        for p, a, b in zip(*(cached[c].to_pylist() for c in ("part", "positions_bytes", "indices_bytes"))):
            if p in wanted:
                sizes[p] = a + b
        if sizes:
            cost.add(0, "cache")
    missing = [p for p in parts if p not in sizes]
    if missing:
        con = connect(level)
        try:
            read = read_footers(con, level, missing)
        finally:
            cost.close(con)
        if level.local:
            cost.add(0, "cache")
        else:
            cost.add(sum(read["footer_bytes"].to_pylist()), "remote", estimated=True)
        for p, a, b in zip(*(read[c].to_pylist() for c in ("part", "positions_bytes", "indices_bytes"))):
            sizes[p] = a + b
    return {p: sizes[p] for p in parts}


def evenly_spaced(items: list, k: int) -> list:
    """Up to ``k`` items spread evenly over ``items`` (all of them when there are at most ``k``)."""
    n = len(items)
    return list(items) if n <= k else [items[i * n // k] for i in range(k)]


def coarser_levels(client: CatalogClient, level: Level) -> list[tuple[int, int]]:
    """``(zoom, n_files)`` of every zoom coarser than ``level`` in the same layer, coarsest first."""
    from . import tools  # lazy: tools imports levels

    counts: dict[int, int] = {}
    for p in client.features(level.dataset_id)["parts"]:
        z = tools._part_zoom(p)
        if z < level.zoom and tools._part_layer(p) == level.layer:
            counts[z] = counts.get(z, 0) + 1
    return sorted(counts.items())


def files_phrase(n: int) -> str:
    return f"{n:,} file" + ("" if n == 1 else "s")


class _Budget:
    """The bytes one tool call has been allowed to fetch through ``gate``; shared by its worker threads."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.spent = 0
        self.repeats = 0   # the estimates let through that a repeated call would fetch again (not kept)


_budget: contextvars.ContextVar[_Budget | None] = contextvars.ContextVar("mudm_budget", default=None)


@contextmanager
def budget():
    """One byte budget for the fetches ``gate`` lets through inside this block (one tool call). A
    ``ContextVar``, like ``cost.track``, so worker threads started with ``contextvars.copy_context()`` share it."""
    token = _budget.set(_Budget())
    try:
        yield
    finally:
        _budget.reset(token)


def gate(est_bytes: int | None, confirm_large: bool, *, what: str, options: list[str],
         max_bytes: int | None = None, kept: bool = False) -> dict | None:
    """``None`` when a fetch may proceed (confirmed, or estimated at most the limit). Otherwise the
    ``needs_confirmation`` result naming the size, the limit and the cheaper ``options``. An unknown size
    (``None``) always needs confirmation.

    The limit is ``max_bytes``, which defaults to ``tools.DEFAULT_MAX_BYTES`` read at call time. Inside
    ``budget()`` and without ``confirm_large`` it is also reduced by what the call has used: the larger of the
    bytes earlier fetches were allowed and the bytes ``cost.fetched()`` says were fetched. A fetch let through
    sets the total to that base plus its estimate. ``kept`` says the fetch stays in the cache, so a repeated call
    does not make it again; "call again" is offered only when something kept was fetched and a repeat that
    fetches the rest again still has room for this fetch. The result's ``max_bytes`` is the full limit and
    ``remaining_bytes`` what was left for this fetch."""
    from . import cost, tools  # lazy: tools imports levels

    full = int(tools.DEFAULT_MAX_BYTES if max_bytes is None else max_bytes)
    if confirm_large:
        return None
    b = _budget.get()
    with b.lock if b is not None else nullcontext():
        base = max(b.spent, cost.fetched()) if b is not None else 0
        repeats = b.repeats if b is not None else 0
        remaining = max(0, min(full, int(tools.DEFAULT_MAX_BYTES) - base) if b is not None else full)
        if est_bytes is not None and est_bytes <= remaining:
            if b is not None:
                b.spent = base + int(est_bytes)
                if not kept:
                    b.repeats += int(est_bytes)
            return None
    size = "of unknown size" if est_bytes is None else f"about {est_bytes / 1e6:,.0f} MB"
    opts = list(options)
    shown = base if est_bytes is not None and est_bytes <= full else 0   # a fresh call would refuse it too
    if shown and est_bytes + repeats <= full and base > repeats:
        opts.append("call again: what was fetched is cached")
    if not any("confirm_large" in o for o in opts):
        opts.append("pass confirm_large=true to fetch it anyway")
    earlier = (f"; this call has already fetched about {shown / 1e6:,.0f} MB of its {full / 1e6:,.0f} MB limit"
               if shown else f" (limit {full / 1e6:,.0f} MB)")
    return {"status": "needs_confirmation", "est_bytes": est_bytes, "max_bytes": full,
            "remaining_bytes": remaining,
            "hint": f"{what[:1].upper()}{what[1:]} is {size}{earlier}. Options: " + "; ".join(opts) + "."}


def scan_gate(client: CatalogClient, level: Level, confirm_large: bool) -> dict | None:
    """``None`` when every leaf of ``level`` may be scanned: confirmed, or at most ``MAX_SCAN_FILES`` leaves.
    Otherwise a ``needs_confirmation`` result (``est_bytes`` None) naming the file count and the coarser
    levels small enough to scan."""
    from . import tools  # lazy: tools imports levels

    n = len(level.parts)
    if confirm_large or n <= MAX_SCAN_FILES:
        return None
    smaller = [f"zoom {z} ({files_phrase(k)})" for z, k in coarser_levels(client, level) if k <= MAX_SCAN_FILES]
    options = ([f"a coarser level: {', '.join(smaller)}"] if smaller else [])
    options.append(f"pass confirm_large=true to scan all {files_phrase(n)} anyway")
    return {"status": "needs_confirmation", "est_bytes": None, "max_bytes": int(tools.DEFAULT_MAX_BYTES),
            "n_files": n, "max_files": MAX_SCAN_FILES,
            "hint": f"Zoom {level.zoom} of {level.dataset_id} has {files_phrase(n)}; one call scans at most "
                    f"{MAX_SCAN_FILES:,} (more takes minutes over HTTP). Options: " + "; ".join(options) + "."}

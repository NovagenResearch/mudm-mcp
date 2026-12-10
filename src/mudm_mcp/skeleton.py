"""The skeleton of a level: every row's cheap columns (feature id, tile, geometry type, tags) and the leaf it
lives in, read from all of the level's leaves in one DuckDB scan and cached as one local Parquet file. It
tells which leaves hold which features and is the table in-place SQL runs over.

No geometry data is read, but every leaf's Parquet footer is: the cost per leaf is its footer plus the cheap
columns, and footers can be hundreds of kilobytes where the geometry columns carry min/max statistics
(hemibrain: about 320 KB per leaf, so about 355 MB for its 1,162-leaf coarsest level). A remote build is
therefore gated on an estimate from a sample of footers. The footer statistics of every leaf are cached
next to the skeleton (``levels.footer_table``). Leaves are immutable per catalog build, so both files are
reused without an age check.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from . import cost, levels
from .catalog_client import CatalogClient
from .levels import Level

if TYPE_CHECKING:
    import pyarrow as pa

COLUMNS = levels.CHEAP_COLUMNS
_MAY_LACK = {"tile_d": "USMALLINT", "tags": "MAP(VARCHAR, VARCHAR)"}   # 2D leaves have no tile_d
SAMPLE_FOOTERS = 8   # footers read to estimate a remote build; levels with at most this many leaves just scan


def skeleton_path(client: CatalogClient, level: Level) -> Path:
    """``<cache>/<id>/index/skeleton_z<zoom>[_<layer>].parquet``."""
    return levels.level_file(client, level, "skeleton")


def load_skeleton(client: CatalogClient, level: Level, confirm_large: bool = False) -> pa.Table | dict:
    """The level's skeleton as a ``pa.Table``: ``feature_id`` (uint32), ``tile_x``, ``tile_y``, ``tile_d``
    (null for 2D), ``geom_type``, ``tags`` (map) and ``part`` (the catalog-relative leaf name), one row per
    stored row (a feature split over tiles has several).

    Built on first use and cached at ``skeleton_path``, with the level's footer statistics at
    ``levels.footers_path``; later calls read the cache. Unless ``confirm_large``, a build returns the
    ``needs_confirmation`` dict when the level has more than ``levels.MAX_SCAN_FILES`` leaves, or when it is
    remote and its estimated size (leaves x the mean footer plus cheap columns of ``SAMPLE_FOOTERS`` evenly
    spaced leaves) exceeds the size gate. An unreadable leaf fails the call with a ``ValueError`` naming it,
    and nothing is cached."""
    import pyarrow.parquet as pq  # lazy

    path = skeleton_path(client, level)
    if path.is_file():
        cost.add(0, "cache")
        return pq.read_table(path, partitioning=None)
    refused = levels.scan_gate(client, level, confirm_large)
    if refused is not None:
        return refused
    con = levels.connect(level)   # one connection: sampled footers stay cached for the scan
    try:
        if not (confirm_large or level.local) and len(level.parts) > SAMPLE_FOOTERS:
            refused = _size_gate(con, client, level)
            if refused is not None:
                return refused
        table = _scan(con, level)
        footers = levels.read_footers(con, level, level.parts)
    finally:
        cost.close(con)
    if level.local:
        cost.add(0, "cache")
    else:
        cost.add(sum(footers["footer_bytes"].to_pylist()) + sum(footers["cheap_bytes"].to_pylist()), "remote",
                 estimated=True)
    levels.write_atomic(footers, levels.footers_path(client, level))   # first: a skeleton implies its footers
    levels.write_atomic(table, path)
    return table


def tag_keys(table: pa.Table) -> list[str]:
    """The tag keys of a skeleton's first row: what the link is resolved from (``links.resolve_link``)."""
    first = table["tags"][0].as_py() if table.num_rows else None
    return [str(key) for key, _ in first or []]


def _size_gate(con, client: CatalogClient, level: Level) -> dict | None:
    """The size gate for a remote build, on leaves x the mean (footer + cheap columns) of a sample."""
    sample = levels.read_footers(con, level, levels.evenly_spaced(level.parts, SAMPLE_FOOTERS))
    read = sum(sample["footer_bytes"].to_pylist()) + sum(sample["cheap_bytes"].to_pylist())
    n = len(level.parts)
    est = round(read / sample.num_rows * n)
    fewer = [f"zoom {z} ({levels.files_phrase(k)})" for z, k in levels.coarser_levels(client, level) if k < n]
    refused = levels.gate(est, False, what=f"reading zoom {level.zoom} of {level.dataset_id} "
                                           f"({levels.files_phrase(n)}: each file's footer plus its ids, tags "
                                           f"and tiles; estimated by sampling "
                                           f"{levels.files_phrase(sample.num_rows)})",
                          options=[f"a coarser level with fewer files: {', '.join(fewer)}"] if fewer else [],
                          kept=True)
    if refused is not None:
        cost.add(read, "remote", estimated=True)   # the sample is all that was fetched
    return refused


def _scan(con, level: Level) -> pa.Table:
    """One ``read_parquet`` over every leaf, ``filename`` mapped back to the part name."""
    import duckdb  # lazy
    import pyarrow as pa
    import pyarrow.compute as pc

    try:
        first = levels.sql_literal(level.sources[0])
        have = {r[0] for r in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet({first}, hive_partitioning=false)").fetchall()}
        cols = [f"NULL::{_MAY_LACK[c]} AS {c}" if c in _MAY_LACK and c not in have else c for c in COLUMNS]
        files = "[" + ", ".join(map(levels.sql_literal, level.sources)) + "]"
        table = con.sql(f"SELECT {', '.join(cols)}, filename "
                        f"FROM read_parquet({files}, filename=true, hive_partitioning=false)").to_arrow_table()
    except duckdb.Error as exc:
        raise levels.unreadable(level, exc) from exc
    where = pc.index_in(table["filename"], value_set=pa.array(level.sources, pa.string()))
    if where.null_count:
        raise ValueError(f"{level.dataset_id} zoom {level.zoom}: the scan returned rows from an unexpected file")
    part = pc.take(pa.array(level.parts, pa.string()), where)
    return table.drop_columns(["filename"]).append_column("part", part)


def level_report(level: Level, table: pa.Table, total: int | None) -> dict:
    """Whether the level holds every feature of its layer: ``{"zoom", "layer", "complete", "n_features",
    "n_features_total"}``. ``n_features`` counts the distinct ``feature_id`` of the level's skeleton. The finest
    zoom of the layer defines the total; elsewhere ``total`` decides (``complete`` is ``None`` when it is
    unknown, or below the count, so not the count of this layer)."""
    import pyarrow.compute as pc  # lazy

    n = pc.count_distinct(table["feature_id"]).as_py()
    if level.zoom == level.finest:
        complete, total = True, n
    elif total is None or n > total:
        complete, total = None, None
    else:
        complete = n == total
    return {"zoom": level.zoom, "layer": level.layer, "complete": complete, "n_features": n,
            "n_features_total": total}


def describe_level(level: Level, table: pa.Table) -> tuple[dict, str | None]:
    """``level_report`` against the catalog's declared total, and the sentence a tool adds to its ``note``
    (``None`` when the level is complete). Reads nothing."""
    report = level_report(level, table, level.declared_total)
    where = f" of layer {level.layer}" if level.layer else ""
    if report["complete"] is False:
        return report, (f"Zoom {level.zoom} holds {report['n_features']:,} of {report['n_features_total']:,} "
                        f"features{where}; zoom {level.finest} (full resolution) holds all of them.")
    if report["complete"] is None:
        return report, (f"It is not known whether zoom {level.zoom} holds every feature{where}; "
                        f"zoom {level.finest} (full resolution) does.")
    return report, None

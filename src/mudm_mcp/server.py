"""mudm-mcp: local stdio MCP server. A client of the static muDM catalog (default https://ngrf.mudm.io).
It reads the catalog in place over HTTP, or from a local directory, and runs every query on the user's
machine. It hosts no backend.

The ``tool`` decorator is the only place that opens a cost tracker and a byte budget for a call, so every
response carries ``cost`` and the fetches of one call share one size limit.
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import time

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from . import __version__, cost, facets, levels, ontology, select, spatial, tools, vocab
from .catalog_client import CatalogClient, DatasetNotFound

DEFAULT_BASE_URL = "https://ngrf.mudm.io"
MAX_RESPONSE_CHARS = 20_000   # a response longer than this (compact JSON, ``cost`` included) is not returned
MAX_ERROR_CHARS = 2_000       # an error message is cut to this length

INSTRUCTIONS = """\
muDM is a public catalog of about 180 spatial-omics and connectome datasets (Xenium, CODEX, CosMx, MERSCOPE,
MIBI, Visium; Drosophila EM connectomes; 3D reference anatomy), served as static Parquet tiles from
ngrf.mudm.io. This server runs on your machine and reads the catalog in place. Only download copies a level
in full; the other tools fetch the parts they need and cache derived tables.

Typical flow:
1. search_datasets(q="mouse brain") finds a dataset id. search_features(q="kenyon") finds datasets by
   content: gene, marker and attribute names and values such as cell types. It compares letters.
   query_ontology(sql) finds them by meaning: a kind of neuron, tumour or organ, whatever the word used.
2. describe_dataset(id) gives layers, columns, units, attribute tables and the size of each level.
3. query_facets(id, sql) answers questions about the attribute table alone (cell types, gene counts).
4. query(id, sql) returns geometry rows of one level, joined to the attribute table through "link".
5. get_lod(id) shows what each level of detail costs. A selection (feature_ids or where) adds exact counts.
6. get_geometry(id, ...) returns the shapes of selected features at one level. save=true writes a Parquet
   training file to the cache.
7. count_features(id, bbox_um) counts features in a region given in micrometres (2D and 3D).
8. sample_patches(id) samples tiles of one level as training patches.
9. download(id) is for repeated heavy use of one level. Most questions do not need it.

Levels. query, get_geometry, get_lod, count_features and sample_patches read one level of one layer and
take zoom and layer. The layer is chosen first. The default zoom is the coarsest level of that layer
(get_lod without zoom lists every level); zoom="max" is full resolution. download has its own defaults,
given in its description. Every result that reads a level reports it
under "level". There "complete" is true, false or null, and "note" says so when the level does not hold
every feature (some datasets subsample points or drop features at coarse levels). A region tested at a
coarse level of a 3D dataset is approximate, and the result says so.

Rules.
- Geometry is muDM binary, so SQL cannot read vertices. Some attribute tables carry each feature's
  bounding box and its centre in micrometres: x_min_um, y_min_um, x_max_um, y_max_um, x_center_um,
  y_center_um, and in 3D z_min_um, z_max_um, z_center_um. Where describe_dataset lists these columns,
  query_facets can filter and sort on them in SQL. Otherwise use bbox_um in micrometres.
- "link" is the value that joins geometry rows to the attribute table. Results show it typed like the
  table's column. A count of features is not always a count of cells or neurons; count_distinct_links and
  n_distinct_links give the latter.
- Fetches are estimated before they are made, from Parquet footers: level geometry, skeletons, feature
  indexes and the columns of attribute tables a query reads. A fetch whose estimate, added to what the
  call has fetched so far, passes 500 MB, or whose size is not known, is not made: the result has status
  "needs_confirmation" with the estimate and cheaper options. Ask the user, then repeat with
  confirm_large=true. Catalog files, footers and the skeleton of a level with at most 8 files are read
  without an estimate (such a skeleton was at most 72 MB on 2026-12-02); their bytes count toward the
  500 MB. Estimates are approximate. A skeleton of a larger level is sized from a sample of its files,
  and its read has measured up to 1.4 times the estimate, so a call can pass 500 MB by the error of its
  last estimate. "cost" reports what was fetched.
- Every response carries "cost": seconds, bytes fetched and sources. Over HTTP the bytes are measured from
  the HTTP responses, and bytes_estimated is true only when they could not be measured.
  bytes_fetched is null when the size is not known.
- SQL is a single read-only SELECT and results are capped (max_rows). A result above 20,000 characters
  is not returned: the result has status "too_large" and a hint for narrowing the call.
"""

# A read-only tool fetches and keeps only small metadata: catalog files, sampled footer statistics and column
# names. A cache-writing tool may fetch up to the size limit and stores derived tables (skeleton, feature
# index, vocabulary, exports, downloads) under the cache directory. Hosts may auto-approve read-only tools.
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=True)
WRITES_CACHE = ToolAnnotations(read_only_hint=False, destructive_hint=False, idempotent_hint=True,
                               open_world_hint=True)

mcp = MCPServer("mudm-mcp", instructions=INSTRUCTIONS, version=__version__,
                website_url="https://ngrf.mudm.io")
_client: CatalogClient | None = None


def _tool_error(message: str) -> ToolError:
    """A ``ToolError`` whose message is cut to ``MAX_ERROR_CHARS``."""
    if len(message) > MAX_ERROR_CHARS:
        message = f"{message[:MAX_ERROR_CHARS]} ... ({len(message) - MAX_ERROR_CHARS:,} more characters)"
    return ToolError(message)


def tool_errors(fn):
    """Turn expected failures into ``ToolError`` with a message the agent can act on (mcp 2.x hides the
    text of other exceptions from the client). Unexpected exceptions propagate unchanged."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except DatasetNotFound as exc:
            hint = f" Did you mean: {', '.join(exc.suggestions)}?" if exc.suggestions else ""
            raise _tool_error(f"Unknown dataset '{exc.dataset_id}'.{hint} "
                              "Use search_datasets to list ids.") from exc
        except (ValueError, FileNotFoundError) as exc:
            raise _tool_error(f"{fn.__name__}: {exc}") from exc
        except Exception as exc:
            if type(exc).__module__.split(".")[0] in ("duckdb", "httpx", "_duckdb"):
                raise _tool_error(f"{fn.__name__}: {exc}") from exc
            raise
    return wrapper


def with_cost(fn):
    """Run ``fn`` inside one cost tracker and one byte budget (the only place either is opened) and add
    ``"cost"`` to a dict result. The cost is read after ``fn`` has returned, so every connection is closed."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.monotonic()
        with cost.track() as tracker, levels.budget():
            result = fn(*args, **kwargs)
        if isinstance(result, dict):
            result = {**result, "cost": tracker.as_dict(time.monotonic() - start)}
        return result
    return wrapper


def bounded(fn):
    """Replace a dict result whose compact JSON is longer than ``MAX_RESPONSE_CHARS`` with a short
    ``too_large`` result (and its ``cost``, when it has one). Any other result is returned unchanged."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        if not isinstance(result, dict):
            return result
        chars = len(json.dumps(result, separators=(",", ":"), ensure_ascii=False))
        if chars <= MAX_RESPONSE_CHARS:
            return result
        return {"status": "too_large", "chars": chars, "max_chars": MAX_RESPONSE_CHARS,
                "hint": f"The result of {fn.__name__} is {chars:,} characters, above the "
                        f"{MAX_RESPONSE_CHARS:,}-character limit, and was not returned. Narrow the call: "
                        "fewer columns or rows (max_rows), fewer features (max_features), or a group_by "
                        "with shorter values.",
                "cost": result.get("cost")}
    return wrapper


def _get_client() -> CatalogClient:
    """The catalog client, configured from MUDM_BASE_URL / MUDM_CACHE_DIR (set by ``main``)."""
    global _client
    if _client is None:
        _client = CatalogClient(os.environ.get("MUDM_BASE_URL", DEFAULT_BASE_URL),
                                os.environ.get("MUDM_CACHE_DIR") or None)
    return _client


def tool(annotations: ToolAnnotations):
    """Register ``fn`` as an MCP tool and return the plain (dict-returning, error-mapped) function.

    Over the wire the result is ONE compact JSON text block. The SDK's default for a dict is the same data
    twice (pretty-printed text + structured content), which roughly triples the characters a host has to
    read; the size limit (``MAX_RESPONSE_CHARS``, ``cost`` included) is measured on this compact form and is
    enforced here, by ``bounded``."""
    def register(fn):
        safe = tool_errors(bounded(with_cost(fn)))

        @functools.wraps(safe)
        def wire(*args, **kwargs) -> str:
            return json.dumps(safe(*args, **kwargs), separators=(",", ":"), ensure_ascii=False)

        mcp.tool(annotations=annotations, structured_output=False)(wire)
        return safe
    return register


@tool(READ_ONLY)
def search_datasets(q: str = "", modality: str | None = None, organism: str | None = None,
                    technique: str | None = None, tissue: str | None = None, limit: int = 25,
                    offset: int = 0, sort: str = "featured") -> dict:
    """Find datasets in the muDM catalog by their description. Start here. With no arguments it gives an
    overview of everything the catalog holds.

    Arguments: ``q`` is free text, and every word of it must occur (case-insensitive) in the id, label,
    summary, organism, technique, tissue, condition or tags, so one or two words work best. ``modality``
    ("2d" for spatial omics, "3d" for connectomes and anatomy), ``organism`` (Latin or common name),
    ``technique`` ("xenium", "codex", "visium") and ``tissue`` are case-insensitive substring filters.
    ``sort`` is "featured" or "size" (most features first). ``limit`` is at most 50; page with ``offset``.
    Example: search_datasets(organism="human", tissue="breast", sort="size")

    Returns ``count``, an ``overview`` (how the matches split by modality, technique, organism and tissue)
    and up to ``limit`` summaries. ``feature_count`` is cells for 2D data and neurons or structures for 3D.
    Fetches only the catalog index. Never asks for confirmation."""
    return tools.search_datasets(_get_client(), q=q, modality=modality, organism=organism,
                                 technique=technique, tissue=tissue, limit=limit, offset=offset, sort=sort)


@tool(WRITES_CACHE)
def search_features(q: str, modality: str | None = None, organism: str | None = None,
                    technique: str | None = None, limit: int = 25) -> dict:
    """Find datasets by their content: attribute names, gene and marker names, and categorical values such
    as cell types. Use it when the question names a gene or a cell type rather than a dataset.

    Arguments: ``q`` is case-insensitive and every word must occur in the same name or value (the prefixes
    ``m_`` and ``g_`` of marker and gene columns are ignored). ``modality``, ``organism`` and ``technique``
    narrow the datasets as in search_datasets. ``limit`` caps the matches.
    Example: search_features(q="kenyon", modality="3d")

    Returns matches ``{dataset, label, attribute, value, count, kind}``, largest ``count`` first (the number
    of attribute-table rows with that value), names last. Fetches each dataset's attribute table once, within
    a time limit, and caches a vocabulary of it. Datasets not yet read are listed in ``not_searched``; call
    again to continue. The reads of one call share the 500 MB limit; datasets left unread are in
    ``not_searched``. Over the whole catalog the first calls read many tables, so narrow with the filters."""
    return vocab.search_features(_get_client(), q, modality=modality, organism=organism, technique=technique,
                                 limit=limit)


@tool(READ_ONLY)
def describe_dataset(dataset_id: str) -> dict:
    """What a dataset contains. Call it before querying.

    Argument: ``dataset_id`` from search_datasets. Example: describe_dataset("xenium-mouse-brain-coronal")

    Returns assay, organism and tissue, license and citation, the dataset ``revision``, vertex ``units``
    (the stored unit and the factor to micrometres), ``layers`` with the zooms each has, the real
    ``parquet_columns`` read from a leaf's footer, the per-feature ``attributes`` and where each lives (a
    key of the ``tags`` map, or a column of an attribute table), ``link`` (the tag and the table column
    that join geometry to the attribute table), the attribute tables themselves (``facets``), ``lod`` with
    the files, rows and size of each zoom (all layers together; get_lod gives one layer), and ``bounds_um`` when the catalog gives it or a feature index is cached.
    Fetches the catalog descriptor, a sample of Parquet footers for each zoom and the first rows of one
    leaf: a few megabytes on first use. Never asks for confirmation."""
    return tools.describe_dataset(_get_client(), dataset_id)


@tool(READ_ONLY)
def get_access(dataset_id: str) -> dict:
    """How to read a dataset directly, outside this server. Use it when the user wants their own code to
    read the files.

    Argument: ``dataset_id``. Example: get_access("xenium-mouse-brain-coronal")

    Returns the Parquet URL template with the part count and estimated size of each zoom, the attribute
    file URLs, the raster, vector and 3D tile endpoints, bulk archives, the vertex units and a short Python
    snippet that decodes the geometry. Fetches the catalog descriptor, the sizes of sampled files, the footer and first ``tags`` row of one
    file, and the footer of the attribute table. Never asks for
    confirmation."""
    return tools.get_access(_get_client(), dataset_id)


@tool(READ_ONLY)
def query_facets(dataset_id: str, sql: str, facet: str | None = None, max_rows: int = 200,
                 confirm_large: bool = False) -> dict:
    """Query a dataset's per-cell or per-neuron attribute table with SQL. No download: the Parquet file is
    read in place. Use it for "how many", "which cell types" and "which genes" questions.

    Arguments: ``sql`` is ONE DuckDB SELECT against the view ``facets`` (the store's own name, such as
    ``properties``, also works; DESCRIBE facets lists the columns). ``facet`` names the table when a
    dataset has several. ``max_rows`` caps the rows (default 200, at most 5000). The table depends on the
    assay:
    - Connectomes and anatomy, ``properties``, one row per neuron (body_id, cell_type, instance, pre, post and more).
    - Xenium, ``expression``, long form (cell_id, gene, count), control probes such as BLANK_* included.
    - CODEX, CosMx, MERSCOPE, MIBI, ``markers``, one row per cell and one column per marker or gene.
    Numbers stored as text are exposed as BIGINT or DOUBLE; ``casts`` and ``unparsed`` in the result say
    which columns and how many values did not parse.
    Position: some tables carry each feature's bounding box and its centre in micrometres (x_min_um,
    y_min_um, x_max_um, y_max_um, x_center_um, y_center_um; in 3D also z_min_um, z_max_um, z_center_um;
    a 2D table may hold the nucleus box under the prefix nucleus_). describe_dataset names each table and
    its columns. Where these columns are listed, SQL selects by region, distance or nearest centre, such
    as WHERE x_max_um >= 100 AND x_min_um <= 200 for boxes that overlap x from 100 to 200.
    Example: query_facets("hemibrain", "SELECT cell_type, count(*) AS n FROM facets GROUP BY 1 ORDER BY n DESC")

    Returns ``rows``, the real ``schema`` of the file, ``truncated`` and the file's ``source``. Fetches the
    footer and the columns the SELECT reads. When those columns are larger than the limit (an upper estimate:
    a filter on a sorted column fetches less) the result is ``needs_confirmation`` until
    ``confirm_large=true``; ``count(*)`` reads no column."""
    return facets.query_facets(_get_client(), dataset_id, sql, facet=facet, max_rows=max_rows,
                               confirm_large=confirm_large)


@tool(READ_ONLY)
def query_ontology(sql: str, max_rows: int = 200, confirm_large: bool = False) -> dict:
    """Find datasets, columns and labels by meaning, over the whole catalog: a kind of neuron, tumour or organ,
    whatever word a dataset uses. Two tables tie words of the catalog to terms of public ontologies (CL, UBERON,
    MONDO, PR, NCIT, FBbt and more). A tie is a finding aid: look at the data before you rely on it. Not in the
    tables: genes measured as RNA, and stains used only to outline cells (named in the column
    segmentation_method). Use search_features for both.

    Arguments: ``sql`` is ONE DuckDB SELECT over two views; ``max_rows`` as in query_facets.
    - ``ties``, one row for each word, place, aspect and term: ``subject_label`` (the word), ``entry`` (dataset
      id), ``level`` (entry, the whole dataset; kind; column; value, only the rows with that value), ``file``,
      ``field``, ``aspect`` (cell type, structure, tissue, disease, model, protein, molecule, quantity, unit and
      more), ``predicate_id``, ``object_id`` and ``object_label`` (the term), ``label_origin``, ``method``,
      ``comment``.
    - ``ancestors``: ``term``, ``ancestor``, ``path`` (is_a or part_of), ids only.
    How to ask:
    - Find ids with SELECT DISTINCT aspect, object_id, object_label FROM ties WHERE object_label ILIKE '%CD31%'
      OR subject_label ILIKE '%CD31%': the term of a marker has the full protein name. Try every name: HLA-DR
      and MHC class II have different ids. A general term may be only in ``ancestors``, without its name:
      cholinergic neuron is CL:0000108, GABAergic neuron CL:0000617. Test another id you know in the same way.
    - What a neuron releases is here what the ontology says of its type; of some types it says nothing. A
      dataset's own column (aspect 'molecule') may say more, or otherwise: report both.
    - Take the term itself AND the terms below it: path = 'is_a' for cells, diseases and proteins, either path
      for organs, with aspect IN ('tissue', 'structure'). Filter on ``aspect``, show ``level``. Count with
      DISTINCT.
    - Under skos:exactMatch and skos:broadMatch the word is a kind of the term (a structure may be a part of
      it). Other ties need a query of their own. skos:narrowMatch: a word wider than the term (a label for two
      kinds of cells, a marker tied to one protein chain). skos:relatedMatch: a word near the term, such as
      aspect 'model' (an animal model of a disease) and object_id 'PATO:0000461' (normal: a healthy sample, or
      the normal tissue beside a tumour). Many controls have no such row: also try
      search_datasets(q="healthy"). A label such as T/NK cell may be tied to a wider term only (lymphocyte).
    - ``label_origin`` of a cell type: producer, it came with the data, given by a person or a program; tool, a
      program guessed it; pipeline, this catalog named the cell after its strongest stain.
    - A position or size without a row of aspect 'unit' is mostly in pixels.
    Example: query_ontology("SELECT entry, file, field, count(DISTINCT subject_label) AS labels FROM ties WHERE
    aspect = 'cell type' AND predicate_id IN ('skos:exactMatch', 'skos:broadMatch') AND (object_id =
    'CL:0000540' OR object_id IN (SELECT term FROM ancestors WHERE ancestor = 'CL:0000540' AND path = 'is_a'))
    GROUP BY ALL ORDER BY labels DESC")
    From a row with level = 'value' to its cells: query_facets(entry, sql, facet=<file without .parquet>), where
    column ``field`` equals ``subject_label`` (brain_regions holds lists: match one item); if ``file`` is tiles,
    use query with tags['<field>']. One dataset may label the same cells in several columns, with very different
    counts: list every ``field``, name the column with each count, and never add columns up.

    Returns ``rows`` and ``ontology``: the edition, its ``state``, how many of its ``rows`` people have
    reviewed (``reviewed_rows``; null: not known) and a ``note`` naming the datasets left out: check these with
    search_features. Tell the user how many are reviewed. Long results are cut, often below 100 rows (see
    ``truncated``), and a long text ends in ...: group by entry and leave out ``comment``. No row is never a
    "no": some words have no term; also try search_features. Many datasets have no cell labels: those with a
    row of aspect 'cell type' and level 'value' can answer, and only for the kinds their labels tell apart.
    Status ``no_edition`` means there are no tables now. Reads a few megabytes at most."""
    return ontology.query_ontology(_get_client(), sql, max_rows=max_rows, confirm_large=confirm_large)


@tool(WRITES_CACHE)
def count_features(dataset_id: str, bbox_um: list[float] | None = None, layer: str | None = None,
                   group_by: str | None = None, zoom: int | str | None = None, mode: str | None = None,
                   confirm_large: bool = False) -> dict:
    """Count the features of one level inside a region given in MICROMETRES, in 2D and 3D datasets.

    Arguments: ``bbox_um`` is [xmin, ymin, xmax, ymax] for 2D or [xmin, ymin, zmin, xmax, ymax, zmax] for
    3D (omit it to count everything; describe_dataset reports ``bounds_um``). Stored units are converted;
    never pass pixels. ``mode`` is "centroid" (a feature counts when its centroid is inside; the 2D
    default) or "intersects" (its bounding box overlaps; the 3D default). ``layer`` defaults to "cells" for
    2D. ``group_by`` is a key of ``tags`` such as "cell_type", or a column of a wide attribute table.
    ``zoom`` is a level number, "coarsest" (default) or "max".
    Example: count_features("xenium-mouse-brain-coronal", bbox_um=[2000, 2000, 2500, 2500])

    Returns ``count``, ``count_distinct_links`` (distinct cells or neurons, which can be fewer than
    ``count``), ``total_features``, ``groups``, ``region``, ``level`` and, when the level does not hold every
    feature, ``note``. At a coarse level of a 3D dataset the region test is approximate, and the result says
    so. Fetches the level's skeleton (ids, tags, tiles), cached after the first call. With ``bbox_um`` it also
    builds the level's feature index from the geometry; without ``bbox_um`` it builds the index only when
    that read is at most 50 MB (the index gives ``extent_um``). Each fetch is gated, and the fetches of one call
    share one 500 MB limit; larger fetches return ``needs_confirmation`` until ``confirm_large=true``.

    A point layer such as ``transcripts`` is read by region: with ``bbox_um``, only the files whose tiles
    overlap the box are fetched, each time (their points are not cached), after one read of every file's footer
    (cached). ``group_by`` is then a tag key such as "gene_name"; ``region`` adds ``files_read`` and ``files``;
    ``total_features``, ``count_distinct_links`` and ``extent_um`` are null (not computed), unless the level's
    feature index is already cached, which then answers with all three. Where the files of a level are not
    split by tile, or the box overlaps every file, the count goes through the feature index as for other
    layers. Pass ``zoom="max"`` to count every point.
    Example: count_features("atera-kidney-ffpe", bbox_um=[5900, 3400, 6100, 3600], layer="transcripts",
    zoom="max", group_by="gene_name")"""
    return spatial.count_features(_get_client(), dataset_id, bbox_um=bbox_um, layer=layer, zoom=zoom,
                                  group_by=group_by, mode=mode, confirm_large=confirm_large)


@tool(WRITES_CACHE)
def download(dataset_id: str, zoom: int | str | None = None, layers: list[str] | None = None,
             confirm_large: bool = False) -> dict:
    """Copy one zoom of a dataset's feature Parquet files into the local cache. Needed only for repeated
    heavy use of one level; query, get_geometry, get_lod, sample_patches and count_features read in place.
    A level whose every file is in the cache is read from disk by those tools.

    Arguments: ``zoom`` is a number from describe_dataset's ``lod`` or "max". The defaults are full
    resolution with the ``cells`` layer for 2D datasets, and the coarsest zoom for 3D datasets. ``layers``
    lists layer names. Example: download("xenium-mouse-brain-coronal", zoom=2)

    Returns the local path and totals. Files already in the cache are skipped, and files of an older
    revision of the same zoom are replaced. A download estimated above 500 MB, or of unknown size, is not
    started: the result has ``status: "needs_confirmation"``, the size and cheaper options. Ask the user,
    then repeat with ``confirm_large=true``."""
    return tools.download(_get_client(), dataset_id, zoom=zoom, layers=layers, confirm_large=confirm_large)


@tool(WRITES_CACHE)
def query(dataset_id: str, sql: str, max_rows: int = 200, zoom: int | str | None = None,
          layer: str | None = None, geometry_columns: bool = False, confirm_large: bool = False) -> dict:
    """Run ONE read-only DuckDB SELECT over the geometry rows of one level, joined to the attribute table.

    Level: ``layer`` is chosen first, then ``zoom`` ("coarsest" or omitted, a number, or "max"). The level
    is read from the cache when every file of that level is downloaded, else in place. No other level is
    substituted. Views: ``features`` has one row per stored fragment. In place its columns are feature_id,
    tile_x, tile_y, tile_d, geom_type, tags (a MAP: tags['cell_type']), part, zoom and ``link``. A
    downloaded level has every column of the file, including the binary geometry (shown as ``<binary NB>``).
    ``facets`` is the attribute table when the dataset has one, and ``link`` is typed like its link column,
    so ``features f JOIN facets fa ON f.link = fa.body_id`` works; ``join_hint`` names the join.
    ``geometry_columns=true`` adds n_vertices, n_triangles and n_bytes per row, which reads the level's
    geometry once. Vertex coordinates cannot be filtered in SQL; use bbox_um in get_geometry or
    count_features, or in query_facets the bounding-box columns of an attribute table that has them.
    Example: query("hemibrain", "SELECT count(DISTINCT f.feature_id) FROM features f JOIN facets fa ON
    f.link = fa.body_id WHERE fa.cell_type LIKE 'KC%'")

    Returns ``rows`` capped at ``max_rows`` (default 200, at most 5000; ``truncated``), ``zoom``,
    ``layer``, ``level`` (how many features the level holds and whether that is all of them, ``complete``
    true, false or null), ``note`` when it is not, ``source`` ("remote" or "cache") and ``join_hint``.
    The first call on a level reads its skeleton in place, a few columns of every file, and caches it.
    The fetches of one call are gated: above 500 MB in total, or of unknown size, the result is
    ``needs_confirmation`` until ``confirm_large=true``. The attribute table is read when the SQL or the
    link needs it: only the columns the SQL names, gated with the rest of the call."""
    return tools.query(_get_client(), dataset_id, sql, max_rows=max_rows, zoom=zoom, layer=layer,
                       geometry_columns=geometry_columns, confirm_large=confirm_large)


@tool(WRITES_CACHE)
def get_geometry(dataset_id: str, feature_ids: list[int] | None = None, where: str | None = None,
                 bbox_um: list[float] | None = None, mode: str | None = None, zoom: int | str | None = None,
                 layer: str | None = None, max_features: int = 20, save: bool = False,
                 confirm_large: bool = False) -> dict:
    """The shapes of selected features at one level, summarised, or saved as a training file.

    Selection: a feature is selected when it matches every argument given; with none given, every feature.
    ``feature_ids`` is a list of ids. ``where`` is one SQL boolean expression over ``f`` (the level's
    skeleton) and ``fa`` (the attribute table, joined on ``link``), for example "fa.cell_type LIKE 'KC%'".
    ``bbox_um`` is a region in micrometres ([xmin, ymin, xmax, ymax], or six numbers for 3D), tested by
    ``mode`` "centroid" (2D default) or "intersects" (3D default). Level: ``layer`` first, then ``zoom``
    ("coarsest" by default, a number, or "max").
    Example: get_geometry("hemibrain", where="fa.cell_type LIKE 'KC%'", max_features=5)

    Returns, for each listed feature (``max_features``, 1 to 200, and under 20,000 characters in all),
    ``feature_id``, ``link``, ``geom_type``, ``n_rows``, ``n_vertices``, ``n_triangles``, ``n_bytes``,
    ``bbox_um``, ``centroid_um`` (micrometres) and ``tags``. ``totals`` and ``n_distinct_links`` cover the
    whole selection. ``level`` reports the level (``complete`` true, false or null) and ``note`` says so
    when it does not hold every feature.
    ``save=true`` also writes every selected feature to a Parquet file in the cache, one row per stored
    fragment with vertices in stored units, the attribute row of its link, and metadata naming the dataset,
    revision, zoom, units and the factor to micrometres. ``saved`` gives its path and a two-line snippet
    that reads it.
    Fetches the level's skeleton (cached), the attribute table when ``where`` or the link needs it, the
    feature index when ``bbox_um`` is given, and then the geometry of the leaves that hold the selection. A
    level read in place is gated on those bytes together; the fetches of one call share one 500 MB limit, and
    a larger fetch returns ``needs_confirmation`` until ``confirm_large=true``. A downloaded level is read
    from disk."""
    return select.get_geometry(_get_client(), dataset_id, feature_ids=feature_ids, where=where,
                               bbox_um=bbox_um, mode=mode, zoom=zoom, layer=layer, max_features=max_features,
                               save=save, confirm_large=confirm_large)


@tool(WRITES_CACHE)
def sample_patches(dataset_id: str, n: int = 2, zoom: int | str | None = None, max_features: int = 8,
                   include_coords: bool = False, layer: str | None = None,
                   confirm_large: bool = False) -> dict:
    """Sample spatial PATCHES (tiles) of one level: the unit for ML training.

    Arguments: ``n`` tiles (1 to 16), the densest first; each lists up to ``max_features`` features
    (1 to 64). ``zoom`` is a number, "max" or omitted for the layer's coarsest level, and ``layer`` is
    chosen first. At the coarsest level one tile can hold the whole dataset; a finer ``zoom`` gives smaller
    patches. ``include_coords=true`` adds the vertices in stored units, the first 64 per feature.
    Example: sample_patches("xenium-mouse-brain-coronal", n=4, zoom=3)

    Returns each patch with the ``feature_id``, ``geom_type``, ``tags`` and a geometry summary in micrometres
    (``n_vertices``, ``bbox_um``, ``centroid_um``) of its features; a 3D tile also reports ``tile_d``. The
    result has the ``level`` report (``complete`` true, false or null) and a ``note`` when the level does not
    hold every feature. Fetches the level's skeleton (cached) and the geometry of the files that hold the listed features,
    gated: above 500 MB in total the result is ``needs_confirmation`` until ``confirm_large=true``."""
    return tools.sample_patches(_get_client(), dataset_id, n=n, zoom=zoom, max_features=max_features,
                                include_coords=include_coords, layer=layer, confirm_large=confirm_large)


@tool(WRITES_CACHE)
def get_lod(dataset_id: str, zoom: int | str | None = None, feature_ids: list[int] | None = None,
            where: str | None = None, layer: str | None = None, confirm_large: bool = False) -> dict:
    """What each level of detail (zoom) of a layer holds and costs. Use it to choose a level before reading
    geometry.

    Arguments: with ``zoom`` omitted, every level of the layer is listed. Naming one ``zoom`` (a number,
    "coarsest" or "max") reads that level's skeleton and also returns its row, tile and unique-feature
    counts and geometry-type breakdown, with ``level`` (``complete`` true, false or null) and ``note``.
    ``feature_ids`` and ``where`` (as in get_geometry) select features: each level then adds exact
    ``n_features``, ``n_vertices``, ``n_triangles`` and ``n_bytes`` of the selection and
    ``ratio_to_finest``. With ``zoom`` omitted the selection is made at the layer's coarsest level and carried
    to the other levels by feature id; with one ``zoom`` named it is made at that level, and only that level
    is returned.
    Example: get_lod("xenium-mouse-brain-coronal")

    Without a selection each level reports ``n_files``, ``rows``, ``geometry_bytes`` and ``est_vertices``
    from the Parquet footers; for a level with many files these are estimated from a sample and marked
    ``estimated``. With a selection it reads the skeleton and geometry of every level. Each fetch is gated,
    and the fetches of one call share one 500 MB limit: a level past that is returned as
    ``needs_confirmation`` and the other levels are still returned. Repeat with ``confirm_large=true`` to
    read it."""
    return tools.get_lod(_get_client(), dataset_id, zoom=zoom, feature_ids=feature_ids, where=where,
                         layer=layer, confirm_large=confirm_large)


def main(argv: list[str] | None = None) -> int:
    """Console entry (`mudm-mcp`): set the catalog origin + cache, then run the stdio MCP server."""
    ap = argparse.ArgumentParser(
        prog="mudm-mcp",
        description="Local stdio MCP server for the muDM spatial-data catalog. Started by an MCP host "
                    "(Claude Code, Claude Desktop, Cursor, ...); it reads the static catalog and runs "
                    "all analysis on this machine.")
    ap.add_argument("--base-url", default=os.environ.get("MUDM_BASE_URL", DEFAULT_BASE_URL),
                    help="catalog origin to read (default: %(default)s)")
    ap.add_argument("--cache-dir", default=os.environ.get("MUDM_CACHE_DIR"),
                    help="local cache/download dir (default: ~/.cache/mudm-mcp/<host>)")
    a = ap.parse_args(argv)
    os.environ["MUDM_BASE_URL"] = a.base_url
    if a.cache_dir:
        os.environ["MUDM_CACHE_DIR"] = a.cache_dir
    mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

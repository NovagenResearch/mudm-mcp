# mudm-mcp

Ask an AI assistant about the [muDM](https://ngrf.mudm.io) spatial-data catalog: about 180 public datasets of
spatial transcriptomics and proteomics (Xenium, CODEX, CosMx, MERSCOPE, MIBI, Visium), *Drosophila* EM connectomes
and 3D reference anatomy.

`mudm-mcp` is a small [Model Context Protocol](https://modelcontextprotocol.io) server that runs **on your own
machine**. Your assistant (Claude Code, Claude Desktop, Cursor and others) starts it, and through it can find datasets,
describe them, query per-cell and per-neuron attributes, join them to geometry, count features in a region, and
read the shapes of selected features. Data is read in place over HTTP; only the parts a call needs are fetched.
There is no account, no API key and no hosted backend: it reads the public static catalog.

## Quickstart

You need [uv](https://docs.astral.sh/uv/getting-started/installation/).

**Claude Code**

```bash
claude mcp add mudm -- uvx mudm-mcp
```

Start a new session and type `/mcp`: `mudm` should be listed as connected.

**Claude Desktop**: add this to `claude_desktop_config.json` (Settings, Developer, Edit Config) and restart:

```json
{
  "mcpServers": {
    "mudm": { "command": "uvx", "args": ["mudm-mcp"] }
  }
}
```

If Claude Desktop reports that it cannot find `uvx`, give its full path instead (run `which uvx`; typically
`/Users/you/.local/bin/uvx`).

**Any other MCP host**: register a stdio server with the command `uvx mudm-mcp`.

**From a source checkout** (no PyPI needed; use this to run an unreleased version). Clone this repository, then
give the host the checkout's path instead of `uvx mudm-mcp`:

```bash
claude mcp add mudm -- uv run --directory /path/to/mudm-mcp mudm-mcp
```

The first launch downloads the Python dependencies (about 0.5 GB into uv's cache, a few seconds on a fast
connection); later launches start in under a second. The first call that reads Parquet over HTTP also fetches DuckDB's
`httpfs` extension (about 20 MB) from DuckDB's extension server.

Then ask, for example:

- *"Find a mouse brain spatial transcriptomics dataset in muDM and describe it."*
- *"How many cells are in the 500 µm square from (2000, 2000) to (2500, 2500) of that section?"*
- *"How many Kenyon cells are in the hemibrain connectome, by type?"*
- *"Which datasets have dopaminergic neurons, and what are they called in each?"*
- *"Which genes have the most transcripts in the Xenium mouse brain coronal section?"*
- *"Show me the shapes of five Kenyon cells of type KCg-m in the hemibrain."*

[`docs/demo.md`](docs/demo.md) is a ten-minute walk-through of these prompts with the answers to expect, and
[`docs/measurements-0.2.md`](docs/measurements-0.2.md) records what the calls cost on the live catalog.

To remove the server again: `claude mcp remove mudm` (or delete the entry from the Claude Desktop config).

## Tools

| Tool | What it does | Stores in the cache |
|---|---|---|
| `search_datasets` | Find datasets by free text (`"mouse brain"`) or by modality, organism, technique, tissue | catalog metadata |
| `search_features` | Find datasets by content: gene, marker and attribute names and values such as cell types | catalog metadata, vocabularies, column types |
| `describe_dataset` | What a dataset contains: assay, license, citation, layers, columns, attributes, link key, units, sizes per zoom | catalog metadata, footer statistics (sampled for levels with many files), attribute table column names and sizes |
| `get_access` | URLs and a decode snippet for reading the data directly, outside this server | catalog metadata, attribute table column names and sizes |
| `query_facets` | SQL over the per-cell or per-neuron attribute table (gene counts, markers, cell types), read in place | catalog metadata, column types and sizes of the attribute table |
| `query_ontology` | SQL over the catalog-wide tables that tie the words of the datasets to ontology terms: find datasets, columns and labels by meaning | catalog metadata |
| `count_features` | Count features inside a region given in micrometres (2D and 3D), optionally grouped by a tag or attribute column; a region of a point layer such as transcripts is read from the files whose tiles overlap it | catalog metadata; the skeleton and footer table; the feature index when a region is given, or when building it reads at most 50 MB; for a region of a point layer, the tile range of each file of the level instead |
| `query` | SQL (DuckDB) over the geometry rows of one level, joined to the attribute table through `link`; reads the level in place or from a download | catalog metadata, the skeleton and footer table, attribute names and column types (not the attribute table) |
| `get_geometry` | Shapes of selected features at one level (by id, SQL `where`, or region), summarised; `save=true` writes a Parquet training file | catalog metadata, the skeleton and footer table, the feature index for a region, attribute names and column types, exports for `save=true` |
| `get_lod` | What each level of detail holds and costs; with a selection or a named zoom, exact counts | catalog metadata, footer statistics (sampled for levels with many files); with a selection or a named zoom, the skeleton and footer table |
| `sample_patches` | Sample tiles of one level as spatial patches, with per-feature geometry summaries (for ML) | catalog metadata, the skeleton and footer table |
| `download` | Copy one zoom level of the feature Parquet into the local cache (size-gated) | catalog metadata, the level's files |

## What a call costs

Every response carries `cost`: seconds, bytes fetched and sources. Over HTTP the bytes are measured from the
HTTP responses. Each fetch is estimated from Parquet footers before it is made. A fetch whose estimate, added
to what the call has already fetched, passes 500 MB, or whose size is unknown, is not made; that part of the
result is `needs_confirmation` with the estimate. Catalog files, footers and the skeleton of a level with at most 8 files are read without an estimate (the
largest such skeleton in the catalog on 2026-12-02 was 72 MB); their bytes count toward the 500 MB. Estimates
are approximate: a skeleton read has measured up to 1.38 times its estimate, so a call can pass 500 MB by the
error of its last estimate. The table above lists what each tool stores. Measurements were made with DuckDB
2.0.0 and a remote block size of 256 KiB; the server now caps the remote block size at 64 KiB where the
DuckDB build knows that setting, so footer reads of leaves under 256 KiB fetch less than measured here.

## Things worth knowing

**Units.** Datasets store their vertices in different units: Xenium in image pixels (0.2125 µm each), the other
2D platforms in micrometres, the connectomes in nanometres, the reference anatomy in metres. `describe_dataset`
reports the stored unit and the factor to micrometres, and every tool argument or result named `*_um` is in
micrometres, already converted.

**Geometry is not GeoParquet.** Feature geometry is muDM binary tile geometry (packed float32 vertices), so SQL
cannot read vertices. Use `bbox_um` in `count_features` or `get_geometry` for regions and
`sample_patches` for patches; `get_access` returns a three-line Python snippet for decoding it yourself.

**Bounding boxes in SQL.** The attribute tables of some datasets carry each feature's bounding box and its
centre in micrometres: `x_min_um`, `y_min_um`, `x_max_um`, `y_max_um`, `x_center_um`, `y_center_um`, and in 3D
`z_min_um`, `z_max_um`, `z_center_um` (a 2D table may hold the nucleus box under the prefix `nucleus_`). Where
`describe_dataset` lists these columns, `query_facets` can select by region, distance or nearest centre in SQL.

**Ontology terms.** The catalog has tables that tie the words of its datasets (cell types, neuron types, tissues,
diseases, stained proteins) to terms of public ontologies, for all datasets together; `query_ontology` reads them in
place. Each dataset's own word is kept beside the term. The ties are made by a computer, and how many of them people have
reviewed comes with every answer (`ontology.reviewed_rows` of `ontology.rows`). Some words have no term, so finding no row never means that
a dataset lacks something. The tables, their README and older editions are at
[ngrf.mudm.io/ontologies](https://ngrf.mudm.io/ontologies/).

**Levels.** `query`, `get_geometry`, `get_lod`, `count_features` and `sample_patches` read one level of one
layer. The layer is chosen first; the default zoom is the coarsest level that layer has (`get_lod` without
`zoom` lists every level), and `zoom="max"` is full resolution. `download` has its own defaults, given in its
description. Results carry `level` (`complete` is true, false or null) and a `note` when the level does not hold
every feature.

**Large reads are size-gated.** The fetches of one call share one 500 MB limit (the largest `bytes_fetched` of a
single call in [`docs/measurements-0.2.md`](docs/measurements-0.2.md) is 496,664,454). A fetch that would pass it is
not made; the tool reports the estimate and cheaper options, and proceeds only with `confirm_large=true`.
(The hemibrain at full resolution is about 300 GB.) Most questions need no download: `query_facets`, `query`,
`get_geometry` and `get_lod` read the remote files in place.

**SQL is sandboxed and bounded.** `query`, `query_facets` and `query_ontology` accept one read-only `SELECT`. The
DuckDB connection can read only the named dataset's skeleton, downloaded leaves and attribute tables, or, for
`query_ontology`, the ontology tables: no other files or URLs, no writes. Results are capped (200 rows by default) and flagged `truncated` when more exist. A result above 20,000 characters is not returned; the result then has
status `too_large` and a hint for narrowing the call.

**Cache.** Downloads, derived tables (skeletons, feature indexes, vocabularies, exports) and catalog metadata
live in `~/.cache/mudm-mcp/` (override with `MUDM_CACHE_DIR` or `--cache-dir`). Catalog metadata refreshes after
24 hours. Delete the directory to reclaim space.

**Known rough edges.** The measured costs are in [`docs/measurements-0.2.md`](docs/measurements-0.2.md); the
caveats that affect answers are listed in the "Known rough edges" section of [`docs/demo.md`](docs/demo.md).

**Another catalog.** `--base-url` (or `MUDM_BASE_URL`) points the server at a different muDM static catalog,
including a local build directory.

## Development

```bash
uv sync
uv run pytest tests/ -x --tb=short      # offline tests
uv run pytest -m live                    # contract tests against the live catalog
uv run python scripts/host_smoke.py      # drive the server over stdio, end to end
```

## Part of the muDM family

- [`mudm`](https://github.com/NovagenResearch/mudm): the data model
- [`mudm-tools`](https://github.com/NovagenResearch/mudm-tools): the tiling and conversion engine and viewers
- `mudm-data`: produces and serves the static catalog this client reads

## License

MIT. The datasets carry their own licenses and citations; `describe_dataset` reports them.

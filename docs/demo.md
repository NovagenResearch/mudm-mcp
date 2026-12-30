# Demo script

A warm-up and four short flows that show an AI assistant discovering and querying muDM data through
`mudm-mcp`. It takes about ten minutes. You type the prompts; the assistant picks the tools. The wording of its
answers varies from run to run, but the numbers below should not. The times and byte counts were measured against
the live catalog (`https://ngrf.mudm.io`) on 2026-12-02, running the calls in this order on one new, empty cache;
they are the `cost` of each call. The answers were checked again on 2026-12-10, after the catalog grew to 125
datasets and `xenium-mouse-brain-coronal` was rebuilt (2026-12-05); the times and byte counts are still those of
2026-12-02. Flow D was added and measured on 2026-12-29. Further measurements are in [`measurements-0.2.md`](measurements-0.2.md).

## Before you start

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
   [Claude Code](https://claude.com/claude-code). You need an internet connection; no account or key for muDM.
2. Register the server (once): `claude mcp add mudm -- uvx mudm-mcp`.
   From a source checkout instead: `claude mcp add mudm -- uv run --directory /path/to/mudm-mcp mudm-mcp`.
3. Start a new Claude Code session with `claude` and type `/mcp`. `mudm` should be listed as connected.
   The first launch downloads the dependencies and can take a few seconds longer.
4. Type the prompts below, in order, in that one session (the Flow A prompts build on each other). The first
   time the assistant uses a tool, Claude Code asks for permission: allow it.

## Warm-up: "I'm new here"

**Prompt:** *I'm new to muDM. What kinds of data does it have, and which human breast cancer dataset has the most cells?*

- Expected calls: `search_datasets()` then `search_datasets(organism="human", tissue="breast", sort="size")`
- Result: 125 datasets (117 2D spatial omics, 8 3D); 93 human, 24 mouse, 6 *Drosophila*, 1 macaque, 1 rat. The
  largest human breast dataset is `visium-hd-breast-cancer` with 1,466,755 features.
- Cost: the first call fetches the catalog index (141,825 bytes, 0.14 s); the second fetches nothing.

## Flow A: find a dataset, describe it, count cells in a region

**Prompt 1:** *Find a mouse brain spatial transcriptomics dataset in muDM.*

- Expected call: `search_datasets(q="mouse brain")`
- Result: 16 datasets, among them `xenium-mouse-brain-coronal`, `merscope-mouse-brain`, `visium-hd-mouse-brain`.

**Prompt 2:** *Describe the Xenium mouse brain coronal section.*

- Expected call: `describe_dataset("xenium-mouse-brain-coronal")` (2,193,921 bytes, 2.31 s)
- Points to bring out: 130,870 cells; layers `cells`, `nuclei`, `transcripts`; vertices stored in pixels,
  0.2125 µm each; an `expression` facet table (cell_id, gene, count); sizes per zoom level.

**Prompt 3:** *How many cells are in the 500 µm square from (2000, 2000) to (2500, 2500)?*

- Expected call: `count_features("xenium-mouse-brain-coronal", bbox_um=[2000, 2000, 2500, 2500])`
- Result: **762** of 130,870 cells (1.35 s and 10,448,114 bytes on the first call).
- What it shows: the box is in micrometres although the file stores pixels; the tool converts.

**Optional prompt 4:** *Which genes have the most transcripts in that section?*

- Expected call: `query_facets("xenium-mouse-brain-coronal", "SELECT gene, sum(count) AS total FROM facets GROUP BY 1 ORDER BY total DESC LIMIT 5", facet="expression")`
- Result: Slc17a7 1,281,040 · Dner 877,859 · Nrn1 818,995 · Rims3 582,081 · Epha4 580,546. No download; 6,892,748 bytes
  fetched in 0.87 s.
- Note: the expression table also holds control probes (`BLANK_*` and similar); none is in the top 5.

## Flow B: a connectome question with no download

**Prompt:** *How many Kenyon cells are in the hemibrain connectome, by type?*

- Expected call: `query_facets("hemibrain", "SELECT cell_type, count(*) AS n FROM facets WHERE cell_type LIKE 'KC%' GROUP BY 1 ORDER BY n DESC")` (1.09 s, 2,740,283 bytes)
- Result: **1,846** neurons in 14 `KC...` types; the largest are KCg-m 590, KCab-m 342, KCab-s 223.
- Caveat to say aloud: this counts cell types whose name starts with `KC`, which is the hemibrain naming
  convention for Kenyon cells, not a curated list.
- What it shows: the 25,000 rows of the hemibrain attribute table (25,000 distinct `body_id`) queried in place over
  HTTP; nothing is downloaded.

## Flow C: join the attribute table to geometry, in place

**Prompt:** *Show me the shapes of five Kenyon cells of type KCg-m in the hemibrain, and what each level of detail costs.*

- Expected calls: `query("hemibrain", "SELECT count(DISTINCT f.feature_id) FROM features f JOIN facets fa ON f.link = fa.body_id WHERE fa.cell_type LIKE 'KC%'")`,
  then `get_lod("hemibrain", where="fa.cell_type = 'KCg-m'")`, then
  `get_geometry("hemibrain", where="fa.cell_type = 'KCg-m'", max_features=5)`.
- Result of the join: **1,846**, the same as Flow B, now counted over geometry rows. In this sequence the call
  takes 6.08 s and fetches 363,419,424 bytes, because it reads the footers of the 1,162 files of the coarsest
  level once; on a new cache of its own it fetched 366,239,165 bytes (7.53 s), and a repeat takes about 0.5 s and
  fetches 250,783 bytes.
- Result of `get_lod`: at zoom 0 the 590 KCg-m neurons have 1,878,971 vertices and 57,514,812 bytes of geometry (`n_bytes` counts the
  uncompressed positions and indices of the selection's own rows).
  The finer levels come back as `needs_confirmation` with their estimates, because the fetches of one call share
  one 500 MB limit (this call fetched 493,671,224 bytes in 9.68 s).
- Result of `get_geometry`: 590 selected at zoom 0, five listed with vertex counts, bounding boxes in micrometres
  and tags. The call took 3.34 s and fetched 300,911,640 bytes, more than `n_bytes`, because it reads the compressed
  geometry column chunks of the 138 files that hold the selection.
- Caveat to say aloud: if `get_geometry` is the first call on a new cache, it can return `needs_confirmation`,
  because the skeleton build (363,168,641 bytes, inside a first call that fetched 366,239,165 bytes) leaves too
  little of the 500 MB limit for the geometry (7.25 s, no geometry returned). The hint offers to call again; the skeleton is then cached and the call proceeds without
  `confirm_large` (4.04 s).
- What it shows: a question about a cell type is answered with geometry, with no download of the 2.6 GB level.

## Flow D: ask by meaning, over all datasets

**Prompt:** *Which datasets have dopaminergic neurons, and what are they called in each?*

- Expected calls: `query_ontology` two or three times: first the ids of the terms
  (`SELECT DISTINCT aspect, object_id, object_label FROM ties WHERE object_label ILIKE '%dopaminergic%' OR ...`), then the
  datasets and their labels tied to dopaminergic neuron (`CL:0000700`) or to a term below it in `ancestors`.
- Result with edition 0.1-machine on 2026-12-29: four connectomes. `malecns` has 74 labels, `hemibrain` 66,
  `malecns-courtship` 3 and `manc-full` 2; in the hemibrain they are cell types such as `PAM01_a` and `PAL01`. A later
  edition may give other numbers.
- Cost: 0.6 to 0.7 s and 509,598 to 746,056 bytes for each call.
- Caveats to say aloud: a computer made the ties and no person has reviewed them (the answer says so under `ontology`: `reviewed_rows` is 0);
  and `banc` and `flywire` are not in this edition (its `note` names what is left out), so they are not a "no".
- What it shows: none of these labels contains the word "dopaminergic", so a search by letters would not find them.

## If someone asks "can I get the whole thing?"

**Prompt:** *Download the hemibrain.*

- Expected call: `download("hemibrain")`
- Result: nothing is downloaded. The tool answers that the coarsest level alone is 1,162 files, about 2,643 MB
  (full resolution is about 300 GB), and suggests `query_facets` instead.

## Known rough edges

- Models sometimes add up a result table themselves and slip by one; ask for totals in the SQL (`sum(...)`).
- The first 3D region question (`count_features` with a six-number box) on FlyWire and hemibrain asks to confirm a
  read of 1,541,184,661 and 2,535,635,293 bytes. MANC did not ask (170,640,451 bytes).
- SQL cannot read vertices, because geometry is muDM binary; use `bbox_um`. Where an attribute table lists
  bounding-box columns (`x_min_um` and the like, in micrometres), `query_facets` can filter on those.
- The finest levels of large connectomes are not scanned without confirmation: `get_lod` with a selection holds
  them back.
- The coarsest level of `banc` and `malecns` lacks a few features (8 of 134,942 and 127 of 176,570), and results
  say so under `level`.
- The agent descriptors of `hra-female` and `hra-male` list files that are not on the server (HEAD requests
  found 5 of 43 and 5 of 44 files; the others answer 403); tools that read every file of a finer level fail on
  them. Their coarsest level is one file and works, but holds 696 of 795 and 665 of 761 features.
- `transcripts` layers exist only at the four finest zooms and are subsampled below full resolution.
- The first full-resolution selection on a large connectome reads that level's skeleton once: for
  `get_geometry("manc-full", feature_ids=[10000, 10001], zoom="max")` the first call took 11.45 s and fetched
  327,888,833 bytes, a repeat 1.90 s and 99,962,426 bytes.
- A region tested at a coarse level of a 3D dataset is approximate, and the result says so.
- `est_vertices` in `get_lod` is an upper estimate (up to about 18% high on hemibrain; measured on 2026-12-02 with a separate script).
- Hemibrain is slow on first use: its coarsest level has 1,162 files with footers of about 320 KB each, and the
  first call that needs the level reads them: the skeleton build fetches 363,168,641 bytes, and the whole first
  call 366,239,165 bytes (7.1 to 7.5 s in three runs).
- Geometry reads are not cached: a repeat fetches the same geometry bytes again (hemibrain KCg-m 300,911,640),
  and only the skeleton read is saved.
- The catalog asset named `gene_list` holds gene names for Xenium panels but cell-type or cluster labels for CODEX,
  MIBI, CosMx and Visium, so `search_features` reports its entries as kind `listed`. Cell types of CODEX, MIBI and
  CosMx live only in feature tags, so `search_features` gives no counts for them (`count_features` with `group_by`
  does).
- A geometry read of a large column arrives in 64 KiB requests (142 requests for the 9 MB of the Flow A box count,
  measured on 2026-12-10), which costs round trips on a slow link.
- The attribute-table gate is an upper estimate. On the six attribute tables above 500 MB (counted on 2026-12-02), a query
  that filters a sorted column asks for confirmation although it would fetch little.
- A level listing with a selection (`get_lod` with `where`) reads a skeleton and geometry at every level and can
  use a large part of the shared 500 MB limit: on FlyWire it fetched 496,664,454 bytes in one call, the largest of
  any call measured.
- Xenium cells carry no `cell_type` tag, so `count_features(group_by="cell_type")` does not apply there.
- The two Visium datasets have no facet table.

## Afterwards

- Remove the server: `claude mcp remove mudm`.
- Reclaim disk space: delete `~/.cache/mudm-mcp/` (these flows left 14,308 KiB there on 2026-12-02).

## How these numbers were checked

- `uv run python scripts/host_smoke.py` (from a source checkout) replays the four flows over the MCP stdio
  protocol against the live catalog and compares the numbers of Flows A to C. For Flow D it checks that the hemibrain
  is found and that a row leads to its neurons; its numbers belong to one edition and were measured on 2026-12-29.
- `uv run pytest -m live` checks the numbers of Flows A to C, and the link keys, level reports and size limits, in process.
- The prompts were also run as real agent sessions (headless Claude Code, Sonnet and Haiku, only the mudm tools
  available) from an empty home directory: each answered correctly in 2 to 4 tool calls and 5 to 13 seconds.
  The warm-up and Flows A and B were run as agent sessions on 2026-11-10; Flows C and D were not.

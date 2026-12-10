# Measurements of mudm-mcp 0.2.0 on the live catalog

Measured on 2026-12-02 against `https://ngrf.mudm.io` with the tool functions of the server (version 0.2.0,
DuckDB 2.0.0, Python 3.13.15). Figures that were not measured again for this document are marked "measured on
2026-12-02 with a separate script".

## Machine and connection

- Machine: Apple M5 Max, `arm64`, 48 GiB of memory (`hw.memsize` 51,539,607,552 bytes), Darwin 25.6.0.
- Connection: the link speed was not measured and no speed test was run. The hemibrain first join fetched
  366,239,165 bytes in 7.11 s, which puts a lower bound of about 50 MB/s on the throughput of that call. The call
  includes DuckDB's own work, so this is not a measurement of the link.

## Method

- Every row starts from a new, empty cache directory. Each call is made through the server function
  (`mudm_mcp.server`), so the result carries `cost`.
- "Call 1" is the first call on that cache. "Call 2" is the same call again in the same process. "Call 3" is the
  same call in a new process on the same cache.
- Times are `cost.elapsed_s`. Wall clock was also measured with `time.perf_counter()` around each call; the
  largest difference between the two over all calls in this document was 0.005 s.
- Bytes are `cost.bytes_fetched`. Over HTTP the server measures them as the lengths of the HTTP responses that
  DuckDB logged, plus the catalog files the client fetched. `bytes_estimated` was `false` in every call below, so
  no figure is an estimate.
- DuckDB's remote block size is capped at 256 KiB (`external_file_cache_remote_max_block_size`). Without the
  cap, DuckDB read a whole remote file smaller than its 2 MiB default block on any read, a footer read included.
  Measured on 2026-12-02 with a separate script, before the cap: `get_lod("xenium-mouse-brain-coronal")` fetched
  98,254,998 bytes and `describe_dataset` of the same dataset 48,768,002 bytes. After the cap, measured here:
  `get_lod` 1,887,678 bytes and `describe_dataset` 2,335,746 bytes.
- `confirm_large` was not passed in any measurement. A result of `needs_confirmation` is recorded as the result.
- Selections: MANC (`manc-full`) the 737 motor neurons (`fa.neuron_class = 'motor neuron'`); FlyWire (`flywire`)
  the 47 neurons of cell type EPG (`fa.cell_type = 'EPG'`); hemibrain the 590 neurons of cell type KCg-m
  (`fa.cell_type = 'KCg-m'`). For `get_lod` (c) the selection is the 8 feature ids 10000 to 10007 in all three
  datasets. Reads are of the coarsest level (zoom 0) unless a row says otherwise. `get_geometry` was called with
  `max_features=5`.
- Raw outputs, one file per call, were kept for every figure.

## Design targets

For attribute-selected coarse geometry (row (a)): MANC under 5 s; FlyWire and hemibrain under 30 s on the first
call and under 5 s once the skeleton is cached. Rows (b), (c) and (d) have no target and are reported as
measured.

## Results

(a) `get_geometry` of an attribute selection at the coarsest level. (b) `query` joining `features` to `facets`
and counting the selection. (c) `get_lod` with a selection. (d) the first 3D `count_features` over the whole
dataset.

### MANC (`manc-full`)

| Call | Call 1 (new cache) | Call 2 (same process) | Call 3 (new process) |
|---|---|---|---|
| (a) 737 motor neurons | 4.27 s, 170,016,131 B | 2.12 s, 165,965,945 B | 2.56 s, 165,965,945 B |
| (b) join, 737 | 2.28 s, 4,225,450 B | 0.45 s, 175,264 B | 0.50 s, 175,264 B |
| (c) `get_lod`, 8 ids | 15.80 s, 330,058,848 B; zoom 4 held back (`est_bytes` 239,620,111) | 6.27 s, 316,696,268 B; zoom 4 read | 6.25 s, 316,720,844 B; zoom 4 read |
| (d) `count_features`, 3D box | 3.87 s, 170,640,451 B; no confirmation asked; count 23,546 of 23,546 | not run | not run |

Row (a) met its target on the first call (4.27 s) and on both repeats.

### FlyWire (`flywire`)

| Call | Call 1 (new cache) | Call 2 (same process) | Call 3 (new process) |
|---|---|---|---|
| (a) 47 EPG neurons | 6.29 s, 162,683,620 B | 3.05 s, 118,418,476 B | 2.43 s, 118,418,476 B |
| (b) join, 47 | 4.73 s, 45,395,588 B | 0.64 s, 1,142,732 B | 0.80 s, 1,142,732 B |
| (c) `get_lod`, 8 ids | 24.76 s, 496,664,454 B; zoom 3 held back (`est_bytes` 37,538,842) and zoom 4 (`est_bytes` null) | 3.55 s, 55,180,998 B; zoom 3 read, zoom 4 held back | 3.59 s, 55,180,998 B; zoom 3 read, zoom 4 held back |
| (d) `count_features`, 3D box | 3.74 s, 44,191,520 B; `needs_confirmation`, `est_bytes` 1,541,184,661; not confirmed | not run | not run |

Row (a) met its targets: 6.29 s on the first call, 3.05 s and 2.43 s on repeats.

### Hemibrain (`hemibrain`)

| Call | Call 1 (new cache) | Call 2 (same process) | Call 3 (new process) |
|---|---|---|---|
| (a) 590 KCg-m neurons | 7.25 s, 366,239,165 B; `needs_confirmation` (`est_bytes` 300,336,486); no geometry returned | 4.04 s, 300,911,640 B | 3.95 s, 300,911,640 B |
| (b) join, 590 | 7.11 s, 366,239,165 B | 0.46 s, 250,783 B | 0.54 s, 250,783 B |
| (c) `get_lod`, 8 ids | 8.35 s, 373,868,949 B; zoom 0 exact, zooms 1 to 4 held back | 12.80 s, 436,011,954 B; zoom 1 and 2 read, zooms 3 and 4 held back | 2.46 s, 14,941,871 B; same levels as call 2 |
| (d) `count_features`, 3D box | 6.59 s, 365,871,840 B; `needs_confirmation`, `est_bytes` 2,535,635,293; not confirmed | not run | not run |

In row (a) the first call (366,239,165 bytes, of which the skeleton build is 363,168,641) returns no geometry, and the geometry
(`est_bytes` 300,336,486) no longer fits in the call's 500 MB limit. The hint offers to call again, because the
skeleton is now cached. The first call and the second together took 11.29 s, under the 30 s target; once the
skeleton is cached the call took 4.04 s and 3.95 s, under the 5 s target.

The join over `LIKE 'KC%'` (1,846 neurons) on another new cache: 7.53 s and 366,239,165 B, then 0.44 s and
0.58 s with 250,783 B. `get_lod` with `where="fa.cell_type LIKE 'KC%'"` on a new cache: call 1 9.01 s,
372,150,507 B; call 2 11.65 s, 424,418,974 B; call 3 1.36 s, 3,348,891 B. Every level, zoom 0 included
(`est_bytes` 688,346,730), came back as `needs_confirmation`.

### Why hemibrain is slow on first use

The coarsest level has 1,162 files, and each footer is about 320 KB because it carries minimum and maximum
statistics for the geometry columns. The first call that needs the level reads all 1,162 footers: the skeleton build fetches 363,168,641
bytes (table below); the whole first call fetched 366,239,165 bytes, which include the catalog files and the
attribute columns. Later calls read the cached skeleton.

## Skeleton size estimates against measured reads

The estimate is the one the gate makes: on a new cache with the size limit set to 1 byte, `load_skeleton` reads 8
footers and returns `needs_confirmation` with `est_bytes`. The measured read is `cost.bytes_fetched` of the same
build on another new cache with the default limit.

| Level | Files | Estimate (B) | Measured read (B) | Measured / estimate |
|---|---|---|---|---|
| `manc-full` zoom 4 | 1,681 | 164,389,613 | 226,990,166 | 1.38 |
| `hemibrain` zoom 0 | 1,162 | 375,529,495 | 363,168,641 | 0.97 |
| `flywire` zoom 0 | 604 | 45,842,392 | 42,928,720 | 0.94 |
| `flywire` zoom 3 | 2,411 | 309,248,723 | 339,851,618 | 1.10 |

The largest ratio is 1.38. The largest `bytes_fetched` of any single call in this document is 496,664,454
(FlyWire `get_lod`, call 1); no call passed 500,000,000.

## Other measurements

### A selection at full resolution (`get_geometry("manc-full", feature_ids=[10000, 10001], zoom="max")`)

| Call | Result |
|---|---|
| Call 1 (new cache) | 11.45 s, 327,888,833 B; zoom 4 of 1,681 files; skeleton built; no confirmation asked |
| Call 2 (same process) | 1.90 s, 99,962,426 B |
| Call 3 (new process) | 2.05 s, 99,962,426 B |

### Calls that the shared limit splits

| Call | Ran | Held back |
|---|---|---|
| MANC `get_lod`, 8 ids, call 1 (15.80 s, 330,058,848 B) | zooms 0 to 3 with exact counts | zoom 4 (`est_bytes` 239,620,111); call 2 read it |
| FlyWire `get_lod`, 8 ids, call 1 (24.76 s, 496,664,454 B) | zooms 0 to 2 with exact counts | zoom 3 (`est_bytes` 37,538,842) and zoom 4 (null); call 2 read zoom 3 |
| Hemibrain `get_lod`, 8 ids, call 1 (8.35 s, 373,868,949 B) | zoom 0 with exact counts (8 features, 870,528 `n_bytes`) | zooms 1 to 4 (`est_bytes` 220,908,401; 187,992,863; 1,822,585,848; null) |
| Hemibrain `get_geometry`, 590 neurons, call 1 (7.25 s, 366,239,165 B) | the skeleton of 1,162 files | the geometry (`est_bytes` 300,336,486); call 2 read it without confirmation |

### Catalog search and description

| Call | Call 1 (new cache) | Call 2 | Call 3 (new process) |
|---|---|---|---|
| `search_features("motor neuron")`, all 102 datasets | 13.77 s, 119,541,171 B; no dataset left unsearched | not run | 0.19 s, 0 B |
| `describe_dataset("xenium-mouse-brain-coronal")` | 2.37 s, 2,335,746 B | 1.19 s, 675,449 B | 1.30 s, 675,449 B |
| `get_lod("xenium-mouse-brain-coronal")` | 2.94 s, 1,887,678 B | 0.05 s, 0 B | 0.07 s, 0 B |

### Attribute tables (`query_facets`)

| Dataset and statement | Call 1 (new cache) | Call 2 (same process) | Call 3 (new process) |
|---|---|---|---|
| `xenium-lymph-node-reactive-prime5k` (expression table, summed column bytes 1,545,074,285; file 1,545,851,866 B), `SELECT count(*)`: 157,120,741 | 1.65 s, 2,827,382 B | 0.50 s, 779,226 B | 0.52 s, 779,226 B |
| same table, gene totals over `gene` and `count`, top 5 (EEF1G 5,036,963) | 3.40 s, 48,759,926 B | 2.45 s, 46,711,770 B | 2.50 s, 46,711,770 B |
| same table, `SELECT cell_id, gene, count ... WHERE gene = 'CD3E'` | `needs_confirmation`, `est_bytes` 1,545,074,285; 0.74 s, 1,268,930 B | 0.02 s, 0 B, refused again | 0.05 s, 0 B, refused again |
| `xenium-mouse-brain-coronal` (expression table, summed column bytes 63,441,961; file 63,487,590 B), gene totals, top 5 (Slc17a7 1,281,040) | 1.37 s, 7,133,665 B | 0.60 s, 6,823,526 B | 0.65 s, 6,823,526 B |
| same table, `SELECT cell_id, count ... WHERE gene = 'Slc17a7'` (first 200 rows of the result) | 1.39 s, 1,350,113 B | 0.63 s, 1,039,974 B | 0.68 s, 1,039,974 B |

The `count(*)` was answered from the footer. The statement that names all three columns was refused on the
estimate for the whole table, before any column was read.

### Files that exist for `hra-female` and `hra-male`

HEAD requests to every file the descriptor lists, for zooms 0 to 4: `hra-female` lists 43 files, of which 5 answer
200 and 38 answer 403; `hra-male` lists 44 files, of which 5 answer 200 and 39 answer 403. The coarsest level of
each is one file and works. `query` of that level counts 696 of 795 and 665 of 761 features.

### Measured on 2026-12-02 with a separate script

- `est_vertices` divided by the true vertex count on single leaves: `manc-full` zoom 0 `part_000` 1.003; `banc`
  zoom 0 `part_000` 1.003; `xenium-mouse-brain-coronal` cells zoom 0 1.040; `hemibrain` zoom 0 `part_000` 1.149 and
  `part_500` 1.178.
- A geometry read of a large column arrives in 256 KiB requests: 36 requests for 9 MB.

## Observations

1. The first 3D `count_features` on `manc-full` is not held back: its estimate is under 500 MB, and it fetched
   170,640,451 bytes. On FlyWire and hemibrain it returns `needs_confirmation` (`est_bytes` 1,541,184,661 and
   2,535,635,293) after reading 44,191,520 and 365,871,840 bytes.
2. On hemibrain the first geometry call after an empty cache returns `needs_confirmation`, because the skeleton
   build (363,168,641 B, inside a first call of 366,239,165 B) leaves too little of the 500 MB limit for the geometry. The skeleton stays cached, and the
   second call succeeds without `confirm_large`.
3. Geometry is not cached. A repeat fetches the same geometry bytes (hemibrain 300,911,640 B, MANC 165,965,945 B,
   MANC `get_lod` of 8 ids 316.7 MB). A repeat took 1.7 times less time than the first call in MANC row (a) and 15.5 times less in hemibrain row
   (b); this is consistent with the skeleton read no longer being needed.
4. A `get_lod` with a selection reads a skeleton and geometry at every level and can use a large part of the
   limit: FlyWire fetched 496,664,454 bytes in one call and held back zoom 3 and zoom 4.
5. `get_lod` on hemibrain with `where="fa.cell_type LIKE 'KC%'"` returns `needs_confirmation` for every level,
   including zoom 0 (`est_bytes` 688,346,730). With `KCg-m`, zoom 0 returns exact counts.
6. `hra-female` and `hra-male` are incomplete at zoom 0 (696 of 795 and 665 of 761 features); their finer levels
   fail with HTTP 403 on the first missing file.
7. The elapsed time for the same 366,239,165 bytes varied: the first hemibrain call took 7.11 s, 7.25 s and
   7.53 s in three runs.

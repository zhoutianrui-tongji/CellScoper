# Configuration (params.yaml)

The defaults suit most runs. Start with the [common settings](#common-settings); the [advanced settings](#advanced-settings) cover the remaining options in `config/params.yaml`. All fields are optional. CLI flags control inputs, output paths, and resume behavior; module parameters are set in YAML.

## Common settings { #common-settings }

| Parameter | Default | When to change it |
| --- | --- | --- |
| `module5.lens_spots_per_epoch` | `0` (all) | Set `1000000` for whole sections, so each training epoch uses that many random MetaSpots. |
| `module1.remove_foreign_transcripts` | `true` | Set `false` for sparse cultured cells that do not touch. It filters probable spillover from neighbouring cells. |
| `module3.target_sites_per_metaspot` | `15` | Lower it for smaller MetaSpots, raise it for larger ones. It is the target number of distinct x-y transcript sites per MetaSpot. |
| `module5.metadomain_q` | `0.2` | Lower it for stricter MetaDomain assignment. It is the accepted false share against gene-shuffled cells. |
| `annotation.evidence_axis_q` | `0.2` | Lower it for stricter structure labels. It is the accepted false-label estimate. |
| `annotation.enable` | `true` | Set `false` to find MetaDomains without structure labels or cell × structure tables. |
| `runtime.n_jobs` | `12` | Match the CPU cores available to the run. |

Save only the settings you change and pass the file with `--config`:

```yaml
# settings.yaml
module5:
  lens_spots_per_epoch: 1000000
runtime:
  n_jobs: 24
```

## Loading & precedence

- `--config` accepts a YAML file recursively merged over the packaged defaults — only specify keys you want to override.
- The merged configuration plus CLI overrides is written atomically to `effective_params.yaml` (used by all stages and `CELLSCOPER_CONFIG`) and committed as `params_used.yaml` upon completion.
- Explicit CLI/Python arguments always take precedence over YAML.
- Options removed in v1.1.0 stop the run with an error that names them; delete them from the configuration file.
- Unknown or misspelled options have no effect. The run continues and prints a warning at startup that names each one and suggests the closest known option.

## Advanced settings { #advanced-settings }

These options are grouped by pipeline step, in the order of `config/params.yaml`.

### `io`

The transcript table is written as `final_data.parquet` (sharded runs use `final_data_dataset/`) and the AnnData objects as lzf-compressed `.h5ad`. Inputs and bundled references are fingerprinted with SHA-256 in `run_manifest.json`.

| Parameter | Default | Description |
| --- | --- | --- |
| `cell_structure_features` | `true` | Write `cell_structure_features.parquet` and `gene_structure_composition.parquet` (requires annotation). |
| `write_intermediate` | `true` | Write resume checkpoints under `intermediate_dirname` (`intermediate_results`). |
| `write_intermediate_figures` | `true` | Write diagnostic plots to `figures/`. |
| `resume_from` | `null` | Force rerun from stage (`load_inputs`, `preprocess`, `build_anndata`, `annotate`, or `write_outputs`). |
| `show_sample` | `true` | Top-level option; print top-5 preview rows of each input table. |

### `execution` { #execution }

`profile: auto` records a profile from the realized MetaSpot count: `exact` up to `exact_max_metaspots` (200,000), `sampled` up to `sampled_max_metaspots` (2,000,000), and `streaming` above. Results do not depend on the profile; an explicit `exact` above its limit stops the run.

Parquet inputs with more than `sharded_min_transcripts` (`600000000`) transcripts run in shards of whole cells, at most `shard_max_transcripts` (`400000000`) per shard (`cellscoper/sharded_pipeline.py`). Shards divide only per-cell work; the foreign-transcript table, gene embedding, LENS, MetaDomains, label thresholds and amount ranking use the whole section, so labels equal those of an in-memory run. Sharded runs write transcripts to `final_data_dataset/part-*.parquet` (one file per shard, with `_manifest.json` and `_SUCCESS`), read `module5.lens_spots_per_epoch: 0` as 1,000,000, and keep `X_lens` but not `X_gene_embedding` in `adata1.h5ad`. The resolved plan is saved to `intermediate_results/execution_plan.json` and `adata1.uns["execution_plan"]`.

### `module1` (geometry)

Nuclear membership comes from the nucleus polygons; distances are to the nearest boundary vertex; the angle around the nucleus enters as sin/cos.

| Parameter | Default | Description |
| --- | --- | --- |
| `foreign_max_relative_expression` | `0.2` | Drop transcripts whose gene expression in the cell's coarse group is ≤ this fraction of its peak group. |
| `winsor_perc_low` / `winsor_perc_high` | `1` / `99` | Winsorization percentiles for geometry features. |

### `module2` (local composition)

Each transcript is summarized by the Gaussian distance-weighted bag of the `top_g` (`1024`) most frequent genes among its `bow_knn_k` (`12`) nearest same-cell transcripts, normalised to term frequencies, weighted by IDF `log1p(N / (1 + df))`, and projected to `svd_n_components` (`24`) dimensions by sparse random projection. IDF is fitted on whole cells, at most `max_rows_per_cell_for_svd` (`256`) rows per cell and `max_svd_rows` (`100000`) rows, and applied cell by cell in Module 3 (`parallel_chunk_cells`: `8`).

### `module3` (MetaSpots)

Each cell side (nucleus, cytoplasm) is split into spatially connected MetaSpots via spatially constrained Ward clustering on standardized geometry + Module 2 features; MetaSpots never cross the nuclear boundary. When every transcript of a cell side has a finite `z_location`, connectivity and clustering run in 3D (the MetaSpot count still follows x-y sites).

| Parameter | Default | Description |
| --- | --- | --- |
| `min_metaspots_per_cell` / `max_metaspots_per_cell` | `20` / `1000` | Per-cell MetaSpot count bounds. |
| `n_segmentation_features` | `24` | Number of highest-variance features used in Ward clustering. |
| `min_segment_points` | `30` | Cell sides below this transcript count form a single MetaSpot. |
| `spatial_connectivity_k` / `spatial_radius_quantile` / `spatial_radius_factor` | `8` / `0.9` / `1.5` | Spatial k-NN graph limits within factor × quantile of nearest-neighbour spacing. |
| `spatial_smoothing_iterations` / `spatial_smoothing_min_fraction` | `1` / `0.6` | Smoothing passes and minimum weighted vote share for relabelling when constrained clustering is unavailable. |
| `spatial_min_component_size` | `5` | Smaller disconnected pieces merge into a neighbour. |
| `spatial_compactness` | `1.0` | Weight of spatial coordinates in Ward clustering. |
| `parallel_chunk_cells` / `parallel_n_jobs` / `sequential_cells` | `256` / `12` / `32` | Scheduling only; results do not change. |

### `module5` (representations & MetaDomains)

#### MetaSpot representation

In non-sharded runs, two representations are stored in `adata1.obsm`: the spatial gene embedding (`X_gene_embedding`, `cellscoper/spatial_gene_embedding.py`, concatenated at 3×, 7× and 14× the median nearest-neighbour distance) and **LENS** (`X_lens`, `cellscoper/lens.py`). LENS is a two-layer Transformer reading a MetaSpot's frozen GE tokens plus up to 32 nearby same-side transcripts, hiding 25% of genes and predicting them against the cell side's own RNA, so it learns local departure from the cell side's own composition (32-d `z`, 10% cells held out for early stopping, prefers the CUDA GPU with most free memory).

| Parameter | Default | Description |
| --- | --- | --- |
| `gene_embedding_pair_radius` / `gene_embedding_neighbour_radius` | `auto` | Radii in coordinate units, or `auto`. |
| `gene_embedding_dim` / `gene_embedding_max_cells` | `32` / `20000` | Dimensions per scale and cells used to fit gene vectors (`gene_embedding_min_gene_count`: `100`, `gene_embedding_pseudo_count`: `5.0`). |
| `lens_max_epochs` | `200` | Maximum training epochs (early stopping usually finishes much sooner). |
| `lens_null_cells` | `10000` | Cells encoded with side-shuffled gene identities as null background. |

#### MetaDomains

MetaDomains are structure types found from LENS without reference genes (`cellscoper/metadomain_discovery.py`, `random_seed`: `42`):

1. `z` is smoothed over ~50 transcripts of neighbouring same-side MetaSpots and whitened by the null covariance (`lens_null_cells`).
2. MetaSpots beating the null norm at false share `metadomain_q` (`0.2`) are detected per side × depth quartile.
3. HDBSCAN on unit directions (10 PCA dims, ≤ 20,000 MetaSpots balanced by side) proposes candidate modes.
4. Candidates must replicate across random cell halves (mutual best match, cosine ≥ 0.8) in ≥ 3 of 5 restarts.
5. Each MetaSpot takes its highest-scoring domain above the null threshold, or `-1` (background). A nucleus-boundary check flags domains tracking raw nuclear-cytoplasmic contrast (`|r| >= 0.5`, ≥ 20% across boundary).

### `annotation`

- `enable` (`true`): run subcellular annotation.

#### Label rule { #label-rule }

Annotation (`cellscoper/evidence_table.py`) uses the bundled 20-study RNA localization evidence table (`src/rna_localization_evidence.tsv`):

- **Per-study LENS gate**: each study of a structure with at least 20 panel genes is tested on its own in the LENS decoder against expression-matched random gene sets (z threshold 3, Bonferroni-corrected for the number of studies). Structures passing in ≥ 2 studies are labelled. Nuclear structures drop genes with ER or mitochondrial evidence.
- **Structure axes**: on each side only genes without evidence for another structure of that side are used, so the ER and Mitochondria axes stay distinct. The direction (mean marker vector minus mean gene vector, in GE and the LENS decoder) is smoothed over `evidence_axis_smooth_transcripts` (`50`) transcripts. Gene identities shuffled within cell sides give `subcellular_q__*`, the estimated share of false labels at a score.
- **Amount and place**: each structure starts from the MetaSpots with `q <= evidence_axis_q` (`0.2`). Cell sides with ≥ 50 transcripts then get a signal — the share of the structure's markers among transcripts of reference genes, shrunk toward the dataset share for cells with few transcripts — mapped by quantile interpolation onto cells with detected markers (zero without any). Within each cell the MetaSpots with the highest structure score are labelled until the cell's share is reached.
- **Layers & `subcellular_annotation`**: each structure has a boolean layer `subcellular_label__<structure>`; layers may overlap. `subcellular_annotation` keeps one label per MetaSpot (lowest `q`; ties go to ER), else `Nucleus`/`Cytosol`.

#### Held-out validation

Held-out validation (`evidence_validation_folds`: `5`, `evidence_bootstrap`: `2000`, `evidence_axis_validation_cells`: `3000`, `evidence_min_gene_transcripts`: `50`) checks independent marker enrichment without altering labels. `evidence_max_cells` (`10000`) bounds the cells used to set thresholds; `evidence_seed` (`0`). `evidence_min_resolution` (`0.7`) checks symmetric cross-half nucleus vs. cytoplasm accuracy (`resolution.status`: `pass`, `fail`, or `indeterminate` when fewer than 30 genes or 30 cells have enough transcripts for the test); below it only `Nucleus`/`Cytosol` is reported.

#### Reference { #reference }

The evidence table holds one row per gene, structure, study and assay (20 studies, 12,117 genes); `annotation.evidence_table_file` replaces it (tab-separated columns `gene`, `structure`, `study`, `percentile`).

| Structure | Studies (assay) |
| --- | --- |
| ER | Fazal 2019 (APEX-seq), Kaewsapsak 2017 (APEX-RIP), Li 2022 (MERR APEX-seq), Xia 2019 (MERFISH), Wang 2019 (CAP-seq), Hou 2026 (PhotoPL), Luo 2025 (LOCL-TL), Horste 2023 (rough ER sorting) |
| Mitochondria | Fazal 2019 (APEX-seq), Sharma 2026 (APEX-seq), Wang 2019 (CAP-seq), Villanueva 2024 (sLoRNA), Hou 2026 (PhotoPL), Kaewsapsak 2017 (APEX-RIP, matrix), CAT-seq 2025, Luo 2025 (LOCL-TL), Qin 2021 (SYNJ2BP RIP-seq) |
| Nuclear Speckle | Barutcu 2022 (APEX2-seq), Khyzha 2025 (RT&Tag), McIntyre 2025 (SON APEX-seq), Wu 2024 (ARTR-seq) |
| Lamina | Fazal 2019 (APEX-seq), Barutcu 2022 (APEX2-seq), Li 2022 (APEX-seq), Tran 2021 (APEX-RIP), Knutson 2025 (μMap-seq) |
| Nucleolus | Fazal 2019 (APEX-seq), Engel 2022 (Halo-seq), Knutson 2025 (μMap-seq), Barutcu 2022 (APEX2-seq), Ahola 2026 (Halo-seq) |
| Nuclear Pore | Fazal 2019 (APEX-seq) |

Nuclear Pore has a single study and cannot pass the two-study gate. When at least four `MT-*` genes are measured, they are added to the Mitochondria markers. Panel genes named by a previous HGNC symbol or an alias are matched through `src/hgnc_symbol_map.tsv` (`cellscoper/gene_symbols.py`). `annotation.reference_exclude_genes_file` holds genes out of the reference (plain text, one gene symbol per line).

### `runtime` & environment variables

- **Runtime**: `joblib_backend` (`loky`; or `threading`), `blas_threads` (`1`), `numba_threads` (`4`).
- **Env vars**: `CELLSCOPER_CONFIG`, `CELLSCOPER_N_JOBS`, `CELLSCOPER_JOBLIB_BACKEND`, `CELLSCOPER_CLUSTER_CHUNK`, `CELLSCOPER_FORCE_THREADS`.

## Cell x structure table { #cell-x-structure-table }

`io.cell_structure_features: true` writes:

- `cell_structure_features.parquet`: per cell side and feature (`metaspot_share`, `transcript_share`, `layer_metaspot_share` / `layer_transcript_share`, `concentration` with group `pooled_concentration`, and `reference_coverage`).
- `gene_structure_composition.parquet`: per gene, `in_nucleus`, and final label (`n_transcripts`, `fraction`).

## Change impact and resume { #change-impact-and-resume }

For non-sharded runs, each stage and module fingerprints its configuration keys, inputs, and schema (`cellscoper/config.py`). A run reruns from the earliest changed stage and otherwise continues after the last completed stage; `resume_from` starts from a named stage and `--no-resume` recomputes everything without reading checkpoints. See [resume options](running.md#resume-a-run) before using `--dry-run-diff`. Every CLI run records `run_manifest.json`. Output directories written by v1.0.0 cannot be resumed.

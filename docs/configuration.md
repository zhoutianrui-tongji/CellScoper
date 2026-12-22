# Configuration (params.yaml)

The defaults suit most runs. Start with the [common settings](#common-settings); the [advanced settings](#advanced-settings) cover the remaining options in `config/params.yaml`. All fields are optional. CLI flags control inputs, output paths, and resume behavior; module parameters are set in YAML.

## Common settings { #common-settings }

| Parameter | Default | When to change it |
| --- | --- | --- |
| `module1.remove_foreign_transcripts` | `true` | Set `false` for sparse cultured cells that do not touch. It filters probable spillover from neighbouring cells. |
| `module3.target_sites_per_metaspot` | `15` | Lower it for smaller MetaSpots, raise it for larger ones. It is the target number of distinct x-y transcript sites per MetaSpot. |
| `module5.metadomain_q` | `0.2` | Lower it for stricter MetaDomain assignment. It is the accepted false share against gene-shuffled cells. |
| `annotation.evidence_axis_q` | `0.2` | Lower it for stricter structure labels. It is the accepted false-label estimate. |
| `annotation.enable` | `true` | Set `false` to find MetaDomains without structure labels or cell × structure tables. |
| `runtime.n_jobs` | `12` | Match the CPU cores available to the run. |

Save only the settings you change and pass the file with `--config`:

```yaml
# settings.yaml
module3:
  target_sites_per_metaspot: 20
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

Parquet inputs with more than `sharded_min_transcripts` (`600000000`) transcripts run in shards of whole cells, at most `shard_max_transcripts` (`400000000`) per shard (`cellscoper/sharded_pipeline.py`). Shards divide only per-cell work; the foreign-transcript table, gene embedding, LENS, MetaDomains, label thresholds and amount ranking use the whole section, so labels equal those of an in-memory run. Sharded runs write transcripts to `final_data_dataset/part-*.parquet` (one file per shard, with `_manifest.json` and `_SUCCESS`) and keep `X_lens` but not `X_gene_embedding` in `adata1.h5ad`. The resolved plan is saved to `intermediate_results/execution_plan.json` and `adata1.uns["execution_plan"]`.

`profile: auto` records a profile from the realized MetaSpot count: `exact` up to `exact_max_metaspots` (200,000), `sampled` up to `sampled_max_metaspots` (2,000,000), and `streaming` above. Results do not depend on the profile; an explicit `exact` above its limit stops the run.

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
| `lens_spots_per_epoch` | `0` (automatic) | MetaSpots per training epoch. Automatic uses all of them up to 1,000,000 and a random 1,000,000 per epoch in larger sections. |
| `lens_null_cells` | `10000` | Cells encoded with side-shuffled gene identities as null background. |

#### MetaDomains

MetaDomains are structure types found from LENS without reference genes (`cellscoper/metadomain_discovery.py`, `random_seed`: `42`):

1. `z` is smoothed over ~50 transcripts of neighbouring same-side MetaSpots and whitened by the null covariance (`lens_null_cells`).
2. MetaSpots beating the null norm at false share `metadomain_q` (`0.2`) are detected per side × depth quartile.
3. HDBSCAN on unit directions (10 PCA dims, ≤ 20,000 MetaSpots balanced by side) proposes candidate modes.
4. Candidates must replicate across random cell halves (mutual best match, cosine ≥ 0.8) in ≥ 3 of 5 restarts.
5. Each MetaSpot takes its highest-scoring domain above the null threshold, or `-1` (background). A nucleus-boundary check flags domains tracking raw nuclear-cytoplasmic contrast (`|r| >= 0.5`, ≥ 20% across boundary).

### `annotation` { #annotation }

[Structure annotation](annotation.md) explains how these settings are used. `enable` and `evidence_axis_q` are listed under [common settings](#common-settings).

| Parameter | Default | Description |
| --- | --- | --- |
| `evidence_table_file` | empty | Custom [reference](annotation.md#reference); empty uses the bundled 20-study table. |
| `reference_exclude_genes_file` | not set | Genes to leave out of the reference (plain text, one symbol per line). |
| `evidence_min_resolution` | `0.7` | Minimum accuracy of telling nucleus from cytoplasm; below it only `Nucleus`/`Cytosol` are reported. |
| `evidence_axis_smooth_transcripts` | `50` | Structure scores are averaged over about this many neighbouring transcripts. |
| `evidence_max_cells` | `10000` | Cells used to set the label thresholds. |
| `evidence_validation_folds` / `evidence_bootstrap` | `5` / `2000` | Folds and bootstrap samples of the held-out validation (report only). |
| `evidence_axis_validation_cells` / `evidence_min_gene_transcripts` | `3000` / `50` | Cells used, and minimum transcripts per gene, in the held-out validation (report only). |
| `evidence_seed` | `0` | Random seed of the annotation. |

### `runtime` & environment variables

- **Runtime**: `joblib_backend` (`loky`; or `threading`), `blas_threads` (`1`), `numba_threads` (`4`).
- **Env vars**: `CELLSCOPER_CONFIG`, `CELLSCOPER_N_JOBS`, `CELLSCOPER_JOBLIB_BACKEND`, `CELLSCOPER_CLUSTER_CHUNK`, `CELLSCOPER_FORCE_THREADS`.

## Change impact and resume { #change-impact-and-resume }

For non-sharded runs, each stage and module fingerprints its configuration keys, inputs, and schema (`cellscoper/config.py`). A run reruns from the earliest changed stage and otherwise continues after the last completed stage; `resume_from` starts from a named stage and `--no-resume` recomputes everything without reading checkpoints. `--dry-run-diff` prints the planned start and changes no records; see [resume options](running.md#resume-a-run). Every other CLI run records `run_manifest.json`. Output directories written by v1.0.0 cannot be resumed.

# Configuration (params.yaml)

This reference describes the options read from `config/params.yaml`. All fields are optional; omitted fields fall back to the defaults below. CLI flags control inputs, output paths, and resume behavior; module parameters are set in YAML.

## Loading & precedence

- `--config` accepts a YAML file recursively merged over the packaged defaults — only specify keys you want to override.
- The merged configuration plus CLI overrides is written atomically to `effective_params.yaml` (used by all stages and `CELLSCOPER_CONFIG`) and committed as `params_used.yaml` upon completion.
- Explicit CLI/Python arguments always take precedence over YAML.

## `io`

| Parameter | Default | Description |
| --- | --- | --- |
| `final_format` | `parquet` | Final transcript table format (`csv` or `parquet`). |
| `h5ad_compression` | `lzf` | Compression for `.h5ad` files (`lzf`, `gzip`, or `None`). |
| `write_csv_copy` | `false` | Also write a CSV copy of the final transcript table. |
| `cell_structure_features` | `true` | Write `cell_structure_features.parquet` and `gene_structure_composition.parquet` (requires annotation). |
| `write_intermediate` | `true` | Write stage checkpoints under `intermediate_dirname` (`intermediate_results`). |
| `lite_intermediate` | `true` | Keep only the checkpoints required for resume. |
| `write_intermediate_figures` | `true` | Write diagnostic plots to `figures/`. |
| `write_diagnostic_tables` | `false` | Write compact audit tables such as the Module 3 segmentation audit (`write_diagnostic_csv` / `_parquet`). |
| `write_partitioned_dataset` | `false` | Under `streaming`, also write `final_data_dataset/` (cell-aligned Parquet with `manifest.json` and `_SUCCESS`). |
| `drop_embeddings` | `false` | Write a compact `adata1.h5ad` keeping only `X_lens`. |
| `provenance_hash_inputs` | `true` | Record SHA256 hashes of inputs and bundled references in `run_manifest.json`. |
| `resume_policy` | `auto` | Resume policy (`auto`, `minimal`, or `force`). |
| `resume_from` | `null` | Force rerun from stage (`load_inputs`, `preprocess`, `build_anndata`, `annotate`, or `write_outputs`). |
| `show_sample` | `true` | Top-level option; print top-5 preview rows of each input table. |

## `execution` { #execution }

`profile: auto` routes from the realized MetaSpot count:

| Profile | MetaSpot range | Behavior |
| --- | --- | --- |
| `exact` | ≤ 200,000 | Full in-memory diagnostics and tables. |
| `sampled` | ≤ 2,000,000 | Sampled diagnostics; full results. |
| `streaming` | > 2,000,000 | Skips full diagnostic tables; supports `io.write_partitioned_dataset` (`partition_rows`: `1000000`). |

For Parquet inputs exceeding `sharded_min_transcripts` (`600000000`), `cellscoper/sharded_pipeline.py` processes independent per-cell work in shards of whole cells up to `shard_max_transcripts` (`400000000`) each, while learning, thresholds, and amount ranking remain whole-section. The resolved plan is saved to `intermediate_results/execution_plan.json` and `adata1.uns["execution_plan"]`.

## `module1` (geometry)

| Parameter | Default | Description |
| --- | --- | --- |
| `include_directional` | `true` | Add `sin`/`cos` directional features around the nucleus. |
| `use_input_nucleus_flags` | `false` | Reuse input `overlaps_nucleus` instead of recomputing from nucleus polygons. |
| `boundary_distance` | `vertex` | Distance to nearest boundary vertex (`vertex`) or polygon edges (`edge`). |
| `remove_foreign_transcripts` | `true` | Filter probable spillover from neighbouring cells (typically ~5–6% of transcripts). |
| `foreign_max_relative_expression` | `0.2` | Drop transcripts whose gene expression in the cell's coarse group is ≤ this fraction of its peak group. |
| `winsor_perc_low` / `winsor_perc_high` | `1` / `99` | Winsorization percentiles for geometry features. |

## `module2` (local composition)

Each transcript is summarized by the distance-weighted bag of the `top_g` (`1024`) most frequent genes among its `bow_knn_k` (`12`) nearest same-cell transcripts (`bow_weight_mode`: `gaussian|inv|uniform`), with TF normalisation (`tf_norm`) and IDF weighting (`use_tfidf`, `idf_mode`: `log1p|log|none`), projected to `svd_n_components` (`24`) dimensions via sparse random projection. IDF is fitted on up to `svd_sample_cells` (`5000`) cells, `max_rows_per_cell_for_svd` (`256`) rows per cell, and `max_svd_rows` (`100000`) rows, applied cell by cell in Module 3 (`parallel_chunk_cells`: `8`).

## `module3` (MetaSpots)

Each cell side (nucleus, cytoplasm) is split into spatially connected MetaSpots via spatially constrained Ward clustering on standardized geometry + Module 2 features; MetaSpots never cross the nuclear boundary.

| Parameter | Default | Description |
| --- | --- | --- |
| `target_sites_per_metaspot` | `15` | Target distinct x-y transcript sites per MetaSpot. |
| `min_metaspots_per_cell` / `max_metaspots_per_cell` | `20` / `1000` | Per-cell MetaSpot count bounds. |
| `use_z_location` | `true` | Build 3D spatial graph and clustering when `z_location` is present (count still follows x-y sites). |
| `n_segmentation_features` | `24` | Number of highest-variance features used in Ward clustering. |
| `min_segment_points` | `30` | Minimum transcripts on a cell side before forming a single MetaSpot. |
| `spatial_connectivity_k` / `_quantile` / `_factor` | `8` / `0.9` / `1.5` | Spatial k-NN graph limits within factor × quantile of nearest-neighbour spacing. |
| `spatial_min_component_size` | `5` | Smaller disconnected pieces merge into a neighbour. |
| `spatial_compactness` | `1.0` | Weight of spatial coordinates in Ward clustering. |

## `module5` (representations & MetaDomains)

### MetaSpot representation

Two representations are stored in `adata1.obsm`: the spatial gene embedding (`X_gene_embedding`, `cellscoper/spatial_gene_embedding.py`) and **LENS** (`X_lens`, `cellscoper/lens.py`). LENS is a two-layer Transformer reading a MetaSpot's frozen GE tokens plus up to 32 nearby same-side transcripts, hiding 25% of genes to learn local departure from the cell side's own composition (32-d `z`, 10% cells held out for early stopping, prefers CUDA GPU with most free memory).

| Parameter | Default | Description |
| --- | --- | --- |
| `gene_embedding_scale` | `multiscale` | `multiscale` concatenates embeddings at 3×, 7×, 14× median NN distance; `density` uses one scale. |
| `gene_embedding_dim` / `max_cells` | `32` / `20000` | Dimensions per scale (`min_gene_count`: `100`, `pseudo_count`: `5.0`). |
| `lens_max_epochs` | `200` | Maximum training epochs (early stopping usually finishes much sooner). |
| `lens_spots_per_epoch` | `0` | If `> 0`, sample that many random MetaSpots per epoch (use `1000000` for whole sections). |
| `lens_null_cells` | `10000` | Cells encoded with side-shuffled gene identities as null background. |
| `lens_background` | `own` | `own` (default since v1.0.0) predicts against the cell side's own RNA; `learned` mixes whole-section profile. |
| `lens_absolute_position` | `false` | Whether to feed absolute radial distances into LENS. |

### MetaDomains

MetaDomains are structure types found from LENS without reference genes (`cellscoper/metadomain_discovery.py`, `random_seed`: `42`):

1. `z` is smoothed over ~50 transcripts of neighbouring same-side MetaSpots and whitened by the null covariance (`lens_null_cells`).
2. MetaSpots beating the null norm at false share `metadomain_q` (`0.2`) are detected per side × depth quartile.
3. HDBSCAN on unit directions (10 PCA dims, ≤ 20,000 MetaSpots balanced by side) proposes candidate modes.
4. Candidates must replicate across random cell halves (mutual best match, cosine ≥ 0.8) in ≥ 3 of 5 restarts.
5. Each MetaSpot takes its highest-scoring domain above the null threshold, or `-1` (background). A nucleus-boundary check flags domains tracking raw nuclear-cytoplasmic contrast (`|r| >= 0.5`, ≥ 20% across boundary).

## `module6` (MetaDomain AnnData)

- `h5ad_compression_override` (`true`): apply `io.h5ad_compression` to `adata2.h5ad`.
- `save_shape_summary` (`true`): save `module6_adata2_shape.*`.

## `annotation`

- `enable` (`true`): run subcellular annotation (`method: none` skips annotation).

### Label rule { #label-rule }

`evidence_label_rule` (`evidence_table|lens_count|axis`, default `evidence_table`; `lens_count` was the default in v1.0.0).

=== "`evidence_table` (default)"

    Implemented in `cellscoper/evidence_table.py` using the bundled 20-study RNA localization evidence table (`src/rna_localization_evidence.tsv`):

    - **Per-study LENS gate**: each study of a structure is gated in the LENS decoder (Bonferroni-corrected z threshold); structures passing in ≥ 2 studies are labelled. Nuclear structures drop genes with ER or mitochondrial evidence.
    - **Structure-specific axes**: `evidence_axis_specific_cytoplasm: true` (default) uses only structure-specific evidence genes on each side so ER and Mitochondria axes stay distinct.
    - **Overlapping layers & `subcellular_annotation`**: MetaSpots clearing `subcellular_q__* <= evidence_axis_q` form boolean layers `subcellular_label__<structure>`. `subcellular_annotation` keeps one label per MetaSpot (lowest `q`; ties go to ER).
    - **Per-cell amount (`evidence_layer_amount`)**: `cell_signal` (default, cells with ≥ 50 cytoplasmic transcripts) computes each structure's marker share within reference-covered genes (`evidence_amount_signal: covered`, or `top_genes` dropping top `evidence_amount_top_genes: 20`), applies empirical-Bayes shrinkage (`evidence_amount_shrink: true`), and maps positive `q`-layer shares by quantile interpolation onto cells containing ≥ 1 marker gene (`evidence_amount_rounding: nearest`, `evidence_amount_protect_q: null`). `evidence_amount_nuclear: true` applies the same depth-free sizing to nuclear structures; `spatial` uses raw `q`-threshold layers.

=== "`lens_count` (v1.0.0)"

    Implemented in `cellscoper/lens_count.py`: gates structures by held-out markers vs. expression-matched random gene sets in LENS (`z >= 3`), sets per-side transcript amount via `evidence_amount_threshold` (`otsu|random|permuted`, default `otsu`), and places MetaSpots by the mean rank of LENS evidence and structure-axis score.

=== "`axis`"

    Labels MetaSpots directly above the gene-shuffled structure-axis threshold (`evidence_axis_q`).

### Structure axes & held-out validation

Reference markers define a direction (mean marker vector minus mean gene vector) in GE and LENS (`evidence_axis_source`: `auto|ge|lens|ge+lens`), smoothed over `evidence_axis_smooth_transcripts` (`50`) transcripts (`evidence_axis_q`: `0.2`, `evidence_marker_margin`: `0.2`, `evidence_max_cells`: `10000`, `evidence_seed`: `0`).

Label columns: `subcellular_annotation`, `subcellular_annotation_support` (`segmentation|validated|unvalidated`), [validated and exploratory views](outputs.md#which-labels-have-support), `subcellular_annotation_placed`, `subcellular_score__*`, `subcellular_q__*`, and (`lens_count` only) `subcellular_evidence__*`.

Held-out validation (`evidence_validation_folds`: `5`, `evidence_bootstrap`: `2000`, `evidence_axis_validation_cells`: `3000`, `evidence_min_gene_transcripts`: `50`) checks independent marker enrichment without altering labels. `evidence_min_resolution` (`0.7`) checks symmetric cross-half nucleus vs. cytoplasm accuracy (`resolution.status`: `pass`, `fail`, or `indeterminate` if < 30 eligible genes).

### Reference { #reference }

Without `--gold-data`, CellScoper uses bundled HGNC-standardized references (matched across panel aliases via `src/hgnc_symbol_map.tsv` and `cellscoper/gene_symbols.py`; `MT-*` genes ≥ 4 are added to Mitochondria):

| Structure | Source (`extra_reference_markers.tsv` + APEX-seq / RNALocate v3) | Genes |
|---|---|---:|
| ER | CAP-seq ER-membrane RNAs (Wang et al. 2019) + APEX-seq ER | 329 |
| Mitochondria | Outer mitochondrial membrane RNAs in ≥ 2 of APEX-seq, CAP-seq, LOCL-TL, SYNJ2BP RIP-seq (no signal peptide) | 248 |
| Lamina | Constitutive LMNB1 pA-DamID domains (80 kb; 4DN) | 2,602 |
| Nuclear Speckle | Top 10% SON TSA-seq at TSS across 4 cell lines (4DN) | 980 |
| Nucleolus | Top 10% nucleolar TSA-seq at TSS across 4 cell lines (4DN) | 276 |

The `evidence_table` rule uses `src/rna_localization_evidence.tsv` (20 studies, 12,117 genes across ER, Mitochondria, Nuclear Speckle, Lamina, Nucleolus, and Nuclear Pore). Use `reference_exclude_genes_file` to hold out custom gene lists; `--gold-data` replaces the bundled reference as given.

## Cell x structure table { #cell-x-structure-table }

`io.cell_structure_features: true` writes:
- `cell_structure_features.parquet`: per cell side and feature (`metaspot_share`, `transcript_share`, `layer_metaspot_share` / `layer_transcript_share`, `concentration` with group `pooled_concentration`, and `reference_coverage`).
- `gene_structure_composition.parquet`: per gene, `in_nucleus`, and final label (`n_transcripts`, `fraction`).

## `runtime` & environment variables

- **Runtime**: `n_jobs`, `joblib_backend` (`threading|loky`), `blas_threads`, `numba_threads`, `scanpy_n_jobs`, `use_threadpoolctl`.
- **Env vars**: `CELLSCOPER_CONFIG`, `CELLSCOPER_N_JOBS`, `CELLSCOPER_JOBLIB_BACKEND`, `CELLSCOPER_CLUSTER_CHUNK`, `CELLSCOPER_FORCE_THREADS`.

## Change impact and resume { #change-impact-and-resume }

Each stage fingerprints its configuration keys, inputs, and schema (`cellscoper/config.py`). `resume_policy: minimal` reruns from the earliest changed stage, `auto` resumes after the last completed stage, and `force` reruns everything. Use `--dry-run-diff` to preview planned stages. Every CLI run records `run_manifest.json`.

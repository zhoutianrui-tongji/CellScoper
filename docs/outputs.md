# Reading results

Open `sample_out/OUTPUT_GUIDE.md` for the run summary and figure index.

## Which domains did CellScoper find?

Count MetaSpots per domain and review the marker support for their labels. Run this from the directory containing `sample_out`.

```python
import anndata as ad

spots = ad.read_h5ad("sample_out/adata1.h5ad", backed="r")
print(spots.obs["meta-domain"].value_counts())
print(spots.obs["subcellular_annotation_support"].value_counts())
spots.file.close()
```

Exclude background (`-1`) when counting domains. When reading older runs, check the IDs directly because v1.0.0 summaries include the background row. If every MetaSpot has ID `-1`, the run found no non-background domains. Domain IDs belong to a single run — compare gene profiles and spatial patterns before linking domains across samples.

## Which labels have support?

Open `evidence_annotation_report.json`. Check `resolution.determinable` and `resolution.status` (`pass`, `fail`, or `indeterminate`) before interpreting `resolution.passed`. Check `label_rule` and `supported_structures` for the final calls.

!!! note "Interpreting annotation labels"
    Under the default `evidence_table` rule (as with `lens_count`), `subcellular_annotation`, `subcellular_annotation_validated`, and `subcellular_annotation_exploratory` carry the same supported calls; individual structures also write overlapping boolean layers `subcellular_label__<structure>`. Only the [axis rule](configuration.md#label-rule) produces separate filtered views. The fallback labels `Nucleus` and `Cytosol` describe segmentation — a structure label indicates RNA enrichment, not a measured organelle boundary.

## How much RNA carries a label?

In `cell_structure_features.parquet`, `transcript_share` measures the fraction of a cell side’s transcripts assigned to a label. Compare cells at matched RNA depth; the pair `concentration` statistic measures spatial arrangement separately without depth bias. See the [feature definitions](configuration.md#cell-x-structure-table).

```python
import pandas as pd

features = pd.read_parquet("sample_out/cell_structure_features.parquet")
print(
    features.groupby(["kind", "feature", "in_nucleus"])["transcript_share"]
    .mean()
    .round(3)
)
```

## File index

| File | Granularity | Key contents |
| --- | --- | --- |
| `adata1.h5ad` | MetaSpot | Annotations, `meta-domain` (`-1` = background), `X_gene_embedding`, `X_lens`, and `uns["metadomain_discovery"]`. |
| `adata2.h5ad` | MetaDomain | Pooled domain counts and geometry summaries from M6 (`-1` = background). |
| `final_data.csv` / `.parquet` | Transcript | Transcript coordinates with `metaspot_in_cell`, `metaspot`, `meta-domain`, and annotation columns. |
| `cell_structure_features.parquet` | Cell × feature | Per-side `metaspot_share`, `transcript_share`, `layer_*_share`, `concentration`, and `reference_coverage`. |
| `gene_structure_composition.parquet` | Gene × side | Per-gene transcript counts and fraction assigned to each final label on each cell side. |
| `evidence_annotation_report.json` | Structure | `resolution`, `label_rule`, `supported_structures`, thresholds, and held-out marker tests. |
| `OUTPUT_GUIDE.md` | Run summary | Generated index of run outputs and diagnostic figures. |
| `figures/01–10_*.png` | Diagnostic plots | Per-step visual checks (spillover, MetaSpots, GE, LENS, MetaDomains, validation, depth bias, example cells, LENS RGB). |
| `effective_params.yaml` / `params_used.yaml` / `run_manifest.json` | Provenance | Resolved configuration and input, reference, and code hashes. |

### Key fields inside `adata1.h5ad`

- **`obs`**: `subcellular_annotation` (placed structure, else `Nucleus`/`Cytosol`), `subcellular_label__<structure>` (per-structure boolean layers under `evidence_table`), `subcellular_annotation_support` (`segmentation`, `validated`, or `unvalidated`), `subcellular_annotation_validated`, `subcellular_annotation_exploratory`, `subcellular_annotation_placed` (best MetaSpot per structure per cell, display only), `subcellular_annotation_domain`, per-structure `subcellular_score__*` / `subcellular_q__*`, and `meta-domain` / `meta-domain_score`.
- **`obsm`**: `X_gene_embedding` and `X_lens` (with `io.drop_embeddings: true`, only `X_lens` is kept).
- **`uns["metadomain_discovery"]`**: cell side, nucleus share, decoder gene profile, top genes, and nucleus-boundary flag of each MetaDomain.
- **Diagnostics**: `intermediate_results/module5_lens_training.csv` holds the LENS training curve; `intermediate_results/module3_metaspots_per_cell_hist.png` shows MetaSpots per cell after segmentation. Figures without enough markers may be skipped.

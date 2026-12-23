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

![Bar charts of MetaDomain sizes with top genes, and MetaSpots above threshold in real and gene-shuffled cells](example-metadomains.png)

`figures/06_metadomains.png` from the [1,000-cell example](tutorial.ipynb). (a) Three MetaDomains, with their size, nuclear share and most enriched genes. (b) Each is far more common in real cells than after shuffling the genes.

## Which labels have support? { #which-labels-have-support }

Open `evidence_annotation_report.json`. Check `resolution.determinable` and `resolution.status` (`pass`, `fail`, or `indeterminate`) before interpreting `resolution.passed`. A `fail` leaves only segmentation labels. With `indeterminate`, annotation proceeds without the resolution check. Review `supported_structures` alongside the separate held-out validation results.

![Held-out marker enrichment, final label shares and per-study gate for each structure](example-validation.png)

`figures/07_annotation_validation.png` from the same run. (a) Held-out marker RNA in labelled regions relative to the rest; values above 1 mean enrichment. (b) Share of MetaSpots with each final label. (c) One dot per study; a structure needs at least two studies to the right of its line. Lamina, Nuclear Speckle, ER and Mitochondria pass. Nucleolus and Nuclear Pore do not, so they are not labelled.

!!! note "Interpreting annotation labels"
    `subcellular_annotation` keeps one label per MetaSpot; each structure also writes a boolean layer `subcellular_label__<structure>`, and layers may overlap (see the [label rule](annotation.md#label-rule)). The fallback labels `Nucleus` and `Cytosol` describe segmentation — a structure label indicates RNA enrichment, not a measured organelle boundary.

    `subcellular_annotation_support` is `validated` for every structure label. It means that the structure passed the per-study gate in panel (c). The held-out check in panel (a) is separate and does not remove labels. If the interval of a labelled structure in (a) reaches 1 or below, treat its label as tentative.

## How much RNA carries a label?

In `cell_structure_features.parquet`, `transcript_share` measures the fraction of a cell side’s transcripts assigned to a label. To compare the amount of a structure, use `layer_transcript_share`, which counts the structure's own layer. Compare cells at matched RNA depth.

!!! warning "A share of 0 can mean “not supported”"
    Structures missing from `supported_structures` stay in the table with a share of 0 in every cell. This means that the data did not support labelling them; it says nothing about whether the cells contain them. In the 1,000-cell example this applies to Nucleolus and Nuclear Pore. `read_structures` leaves them out.

```python
from cellscoper import read_structures  # CellScoper 1.3.0 or later

structures = read_structures("sample_out")  # AnnData: cells × supported structures
print(structures.var)                        # evidence for each structure
print(structures.to_df().median().round(3))  # typical share per cell
```

In cells with fewer than 50 transcripts on the structure's side the value is missing: too few to measure. [See it used on real data](xenium.ipynb).

### Columns of the cell × structure table { #cell-structure-columns }

`cell_structure_features.parquet` has one row per cell, cell side and feature.

| Column | Meaning | When to use it |
| --- | --- | --- |
| `cell_id`, `in_nucleus` | Cell, and its side (`True` = nucleus, `False` = cytoplasm). | Join with your cell metadata. |
| `kind`, `feature` | `structure` or `metadomain`, and its name (`ER`, `MD0`, …). | Select rows. |
| `n_transcripts`, `n_metaspots` | Transcripts and MetaSpots on this cell side. | Match cells by RNA depth. |
| `layer_transcript_share`, `layer_metaspot_share` | Share of the side's transcripts or MetaSpots in the structure's own layer. Layers may overlap, so shares can add up to more than 1. Empty for MetaDomains. | Compare the amount of a structure. |
| `transcript_share`, `metaspot_share` | The same shares counted from the single final label or the MetaDomain. | Amounts of MetaDomains; composition in which each MetaSpot counts once. |
| `concentration` | How closely the feature's genes sit together: `pair_obs / pair_exp`. 1 = as if genes were shuffled within the cell side; above 1 = clustered. Empty on sides with fewer than 20 transcripts. | Compare spatial clustering between groups of cells with [`pooled_concentration`](#pooled-concentration); single cells are noisy. |
| `pairs`, `pair_obs`, `pair_exp` | Neighbouring transcript pairs, their weighted sum over pairs of different genes, and its expected value after shuffling. | Pool cells: `sum(pair_obs) / sum(pair_exp)`. |
| `reference_coverage` | Share of the side's transcripts from genes in the [reference](annotation.md#reference). | Check it before comparing cell types; low coverage underestimates structure amounts. |

`concentration` is computed from gene weights, so unsupported structures have values too. Leave them out.

Single cells are noisy, so pool `concentration` by group:
{: #pooled-concentration }

```python
import pandas as pd
from cellscoper.cell_features import pooled_concentration

features = pd.read_parquet("sample_out/cell_structure_features.parquet")
cell_types = adata.obs["cell_type"]  # your grouping, indexed by cell ID
pooled = pooled_concentration(features, cell_types)
```

## File index

| File | Granularity | Key contents |
| --- | --- | --- |
| `adata1.h5ad` | MetaSpot | Annotations, `meta-domain` (`-1` = background), `X_gene_embedding`, `X_lens`, and `uns["metadomain_discovery"]`. |
| `adata2.h5ad` | MetaDomain | Pooled domain counts and geometry summaries from M6 (`-1` = background). |
| `final_data.parquet` (sharded runs: `final_data_dataset/`) | Transcript | Transcript coordinates with `metaspot_in_cell`, `metaspot`, `meta-domain`, and annotation columns. |
| `cell_structure_features.parquet` | Cell × feature | Per-side `metaspot_share`, `transcript_share`, `layer_*_share`, `concentration`, and `reference_coverage`. |
| `gene_structure_composition.parquet` | Gene × side | Per-gene transcript counts and fraction assigned to each final label on each cell side. |
| `evidence_annotation_report.json` | Structure | `resolution`, `supported_structures`, thresholds, and held-out marker tests. |
| `OUTPUT_GUIDE.md` | Run summary | Generated index of run outputs and diagnostic figures. |
| `figures/01–10_*.png` | Diagnostic plots | Per-step visual checks (spillover, MetaSpots, GE, LENS, MetaDomains, validation, depth bias, example cells, LENS RGB). |
| `effective_params.yaml` / `params_used.yaml` / `run_manifest.json` | Provenance | Resolved configuration and input, reference, and code hashes. |

### Key fields inside `adata1.h5ad`

- **`obs`**: `subcellular_annotation` (placed structure, else `Nucleus`/`Cytosol`), `subcellular_label__<structure>` (per-structure boolean layers), `subcellular_annotation_support` (`segmentation` or `validated`), `subcellular_annotation_domain` (most common final label of each MetaDomain side), per-structure `subcellular_score__*` / `subcellular_q__*`, and `meta-domain` / `meta-domain_score`.
- **`obsm`**: `X_gene_embedding` and `X_lens` (sharded runs keep only `X_lens`).
- **`uns["metadomain_discovery"]`**: cell side, nucleus share, decoder gene profile, top genes, and nucleus-boundary flag of each MetaDomain.
- **Diagnostics**: `intermediate_results/module5_lens_training.csv` holds the LENS training curve; `intermediate_results/module3_metaspots_per_cell_hist.png` shows MetaSpots per cell after segmentation. Figures without enough markers may be skipped.

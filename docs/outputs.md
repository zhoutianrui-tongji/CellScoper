# Read the results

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

Exclude background (`-1`) when counting domains. The generated run summary can include this background row. If every MetaSpot has ID `-1`, the run found no non-background domains. Domain IDs belong to a single run. Compare gene profiles and spatial patterns before linking domains across samples.

## Which labels have support?

Use `subcellular_annotation_validated` for structures supported by held-out markers in this sample. Check `evidence_annotation_report.json` for enrichment and uncertainty. The fallback labels `Nucleus` and `Cytosol` describe segmentation. A structure label indicates RNA enrichment, not a measured organelle boundary.

## How much RNA carries a label?

In `cell_structure_features.parquet`, `transcript_share` measures the fraction of a cell side’s transcripts assigned to a label. Compare cells at matched RNA depth. The pair statistic measures spatial arrangement separately. See the [feature definitions](configuration.md#cell-x-structure-table).

## File index

- `adata1.h5ad`: MetaSpot-level object. `obs`: `subcellular_annotation` (final label: a structure placed by the
  annotation step, else `Nucleus`/`Cytosol`), `subcellular_annotation_support`
  (`segmentation`, `validated` or `unvalidated`), `subcellular_annotation_validated` (only structures that passed
  held-out validation in this dataset), `subcellular_annotation_exploratory` (relaxed validation),
  `subcellular_annotation_placed` (every structure's best MetaSpot per cell, display only), the MetaDomain summary
  `subcellular_annotation_domain`, per-structure `subcellular_score__*` / `subcellular_q__*`, `meta-domain` (-1 = background) and
  `meta-domain_score`. `obsm`: `X_gene_embedding` and `X_lens` (LENS); `uns["metadomain_discovery"]`: side, nucleus
  share, decoder gene profile, top genes and nucleus-boundary flag of each MetaDomain. With
  `io.drop_embeddings: true` only `X_lens` is kept.
- `adata2.h5ad`: MetaDomain-level object from M6 (counts and geometry summaries; background is the row `-1`).
- `final_data.csv|parquet`: transcript-level results with `metaspot_in_cell`, `metaspot`, `meta-domain` and the
  annotation columns.
- `cell_structure_features.parquet`: the cell x structure table.
- `evidence_annotation_report.json`: per-structure threshold, labelled MetaSpots, held-out marker enrichment with
  confidence interval and whether the structure is supported in this dataset.
- `effective_params.yaml`, `params_used.yaml`, `run_manifest.json`: exact effective configuration and
  run/input/reference/code provenance.
- `OUTPUT_GUIDE.md`: generated index of the outputs, including what each diagnostic figure shows.
- `figures/01–09_*.png`: diagnostic figures for available steps (foreign-transcript removal, MetaSpots, gene embedding,
  LENS training, LENS against gene-shuffled cells, MetaDomains, annotation validation, label share against RNA depth,
  example cells). `intermediate_results/module5_lens_training.csv` holds the LENS training curve. A figure may be skipped if the sample lacks enough markers.
- `intermediate_results/module3_metaspots_per_cell_hist.png`: MetaSpots per cell after segmentation.

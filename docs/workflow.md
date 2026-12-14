# How CellScoper works

A **MetaSpot** is a connected patch within one cell. A **MetaDomain** groups MetaSpots with similar RNA patterns across cells. A **structure label** links a patch to a known structure using reference genes. The same patch can have a MetaDomain ID and a structure label.

![CellScoper overview](cellscoper_overview.png)

MetaSpot construction from transcripts and masks (a), label-free GE and LENS representations (b), reference-based annotation and cluster-based MetaDomains (c), and downstream analyses across cell × structure tables (d).

## Pipeline

With the packaged `config/params.yaml` the pipeline runs these steps:

1. **Preprocessing** keeps cells present in all three input tables and removes transcripts whose gene the cell's type
   barely expresses, which are mostly segmentation spillover from neighbouring cells
   (`module1.remove_foreign_transcripts`).
2. **M1** computes per-transcript geometry against the cell and nucleus polygons, including nuclear membership.
3. **M2** summarises the gene composition around each transcript (distance-weighted genes of its 12 nearest
   neighbours, TF-IDF, sparse random projection).
4. **M3** splits each side of every cell (nucleus, cytoplasm) into spatially connected MetaSpots by constrained Ward
   clustering on the M1/M2 features plus coordinates (3D when `z_location` is given), about one MetaSpot per 15
   transcript sites. **M4** collects them in `adata1`.
5. **M5** builds the MetaSpot representation and the MetaDomains. The representation has two parts: a spatial gene
   embedding (GE) learned from within-cell gene co-localisation, and LENS, a masked-transcript model that learns from
   hidden genes where each MetaSpot's RNA departs from its own cell side (`cellscoper/lens.py`; background = the cell
   side's own RNA, `module5.lens_background: own`; no absolute radial position, `module5.lens_absolute_position: false`;
   a CUDA GPU is recommended). **MetaDomains** are found from LENS without reference genes (`cellscoper/metadomain_discovery.py`):
   directions of the LENS embedding that real MetaSpots take far more often than gene-shuffled cells, found by
   density (HDBSCAN, nucleus and cytoplasm together) and kept when both halves of the cells show them. Their number
   comes from the data; other MetaSpots are background (`meta-domain = -1`). **M6** pools MetaDomains into `adata2`.
6. **Annotation** (default `annotation.evidence_label_rule: evidence_table`, `cellscoper/evidence_table.py`) labels known
   structures using a bundled 20-study RNA localization evidence table (`src/rna_localization_evidence.tsv`). Each study is
   gated on its own in the LENS decoder against expression-matched random gene sets; MetaSpots where the structure-axis
   false-label estimate is at most `evidence_axis_q` form per-structure label layers (`subcellular_label__<structure>`,
   which may overlap, as ER and Mitochondria do), and per-cell amounts follow `evidence_layer_amount` (`cell_signal` by
   default). `subcellular_annotation` keeps one label per MetaSpot (lowest `q`), and held-out reference markers validate
   every labelled structure. The v1.0.0 Otsu-threshold rule (`evidence_label_rule: lens_count`) and the earlier
   structure-axis rule (`evidence_label_rule: axis`) remain available in [configuration](configuration.md#label-rule).
7. **Cell × structure table** (`cellscoper/cell_features.py`): writes `cell_structure_features.parquet` (per cell side,
   structure label and MetaDomain: labelled share of MetaSpots and transcripts, per-layer `layer_*_share`, pair
   co-localisation `concentration`, and `reference_coverage`) and `gene_structure_composition.parquet` (per gene, side,
   and final label).

No subcellular gold label is used to train the representation or to find the MetaDomains.

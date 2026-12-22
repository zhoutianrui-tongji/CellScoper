# How CellScoper works

A **MetaSpot** is a connected patch within one cell. A **MetaDomain** groups MetaSpots with similar RNA patterns across cells. A **structure label** links a patch to a known structure using reference genes. The same patch can have a MetaDomain ID and a structure label.

![CellScoper overview](cellscoper_overview.png)

**Step 1** groups transcripts into connected MetaSpots. **Step 2** learns GE and LENS representations without labels. **Step 3** annotates known structures from the reference and discovers MetaDomains without it.

## Pipeline

With the packaged `config/params.yaml` the pipeline runs these steps:

1. **Preprocessing** keeps cells present in all three input tables and removes transcripts whose gene the cell's type
   barely expresses, which are mostly segmentation spillover from neighbouring cells
   (`module1.remove_foreign_transcripts`).
2. **M1** computes per-transcript geometry against the cell and nucleus polygons, including nuclear membership.
3. **M2** summarises the gene composition around each transcript (distance-weighted genes of its 12 nearest
   neighbours, TF-IDF, sparse random projection).
4. **M3** splits each side of every cell (nucleus, cytoplasm) into spatially connected MetaSpots by constrained Ward
   clustering on the M1/M2 features plus coordinates (3D when all `z_location` values on that side are finite), about one MetaSpot per 15
   transcript sites. **M4** collects them in `adata1`.
5. **M5** builds the MetaSpot representation and the MetaDomains. The representation has two parts: a spatial gene
   embedding (GE) learned from within-cell gene co-localisation, and LENS, a masked-transcript model that learns from
   hidden genes where each MetaSpot's RNA departs from its own cell side (`cellscoper/lens.py`; background = the cell
   side's own RNA, no absolute radial position; a CUDA GPU is recommended). **MetaDomains** are found from LENS without reference genes (`cellscoper/metadomain_discovery.py`):
   directions of the LENS embedding that real MetaSpots take far more often than gene-shuffled cells, found by
   density (HDBSCAN, nucleus and cytoplasm together) and kept when both halves of the cells show them. Their number
   comes from the data; other MetaSpots are background (`meta-domain = -1`). **M6** pools MetaDomains into `adata2`.
6. **Annotation** (`cellscoper/evidence_table.py`) labels known
   structures using a bundled 20-study RNA localization evidence table (`src/rna_localization_evidence.tsv`). Each study is
   tested in the LENS decoder against expression-matched random gene sets. A structure needs support from at least two studies and
   at least 50 measured genes specific to it.
   The threshold `evidence_axis_q` sets the initial label layers (`subcellular_label__<structure>`,
   which may overlap, as ER and Mitochondria do), and each cell's amount comes from the share of the structure's
   markers among its reference-gene transcripts. `subcellular_annotation` keeps one label per MetaSpot (lowest `q`), and held-out
   reference markers assess enrichment without changing labels. See the [label rule](annotation.md#label-rule).
7. **Cell × structure table** (`cellscoper/cell_features.py`): writes `cell_structure_features.parquet` (per cell side,
   structure label and MetaDomain: labelled share of MetaSpots and transcripts, per-layer `layer_*_share`, pair
   co-localisation `concentration`, and `reference_coverage`) and `gene_structure_composition.parquet` (per gene, side,
   and final label).

No subcellular gold label is used to train the representation or to find the MetaDomains.

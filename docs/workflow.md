# How CellScoper works

A **MetaSpot** is a connected patch within one cell. A **MetaDomain** groups MetaSpots with similar RNA patterns across cells. A **structure label** links a patch to a known structure using reference genes. The same patch can have a MetaDomain ID and a structure label.

![CellScoper overview](cellscoper_overview.png)

From transcripts and segmentation masks to MetaSpots (a), label-free MetaSpot representations (b), reference-guided
structure labels and reference-free MetaDomains (c), and the cell × structure table (d). All cells and plots are
schematic; organelle illustrations adapted from Servier Medical Art (CC BY 3.0).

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
6. **Annotation** (`annotation.evidence_label_rule: lens_count`, `cellscoper/lens_count.py`) labels known structures
   in three steps. *Gate*: a structure is labelled only if, in the LENS decoder, held-out reference markers rank above
   expression-matched random gene sets (z >= 3). *Amount*: each gene gets a weight along the structure's marker
   direction; a MetaSpot's evidence is the mean weight of its transcripts, and one Otsu threshold per structure over all
   MetaSpots of its side sets how many transcripts of each cell side count for the structure. *Place*: within each cell
   side, MetaSpots are ranked by the mean of two percentile ranks, this evidence and the structure-axis score
   (`cellscoper/structure_axes.py`: the marker direction in GE and LENS, averaged over neighbouring MetaSpots), and the
   structure takes MetaSpots from the top until its amount is filled. Held-out reference markers then test every
   labelled structure. References: RNALocate v3, APEX-seq and `src/extra_reference_markers.tsv` (CAP-seq ER,
   multi-method OMM, nuclear structures from genome position). The earlier structure-axis rule (labels above a
   threshold set on gene-shuffled cells) remains available as `evidence_label_rule: axis`.
7. **Cell × structure table** (`cellscoper/cell_features.py`): per cell side, structure label and MetaDomain, the labelled share of MetaSpots and transcripts (amount; compare at matched transcript depth) and a pair
   co-localisation ratio (arrangement; compare groups with sum(`pair_obs`) / sum(`pair_exp`)).

No subcellular gold label is used to train the representation or to find the MetaDomains.

[Inspect the results](outputs.md)

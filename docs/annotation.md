# Structure annotation

CellScoper labels a structure only when the data support it. Marker genes from published RNA localization studies are tested on your data first; structures that pass are then placed on the MetaSpots with the strongest signal. To change the settings named here, see [Configuration](configuration.md#annotation).

## Label rule { #label-rule }

1. **Is the structure detectable?** The markers of each published study are tested in your data against random genes with similar expression. A structure needs support from at least two studies and at least 50 measured genes specific to it, so panels of a few hundred genes may give only `Nucleus`/`Cytosol`.
2. **Where is it?** Each MetaSpot gets a score for how closely its RNA matches the structure. Gene-shuffled cells show which scores arise by chance.
3. **How much of it is in each cell?** The share of the structure's markers in a cell's RNA sets how much of that cell is labelled, starting from the highest scores.

You get one layer per structure (`subcellular_label__<structure>`); layers may overlap. `subcellular_annotation` keeps a single label per MetaSpot. MetaSpots without a structure are labelled `Nucleus` or `Cytosol`.

??? note "Thresholds and calculation"
    Annotation (`cellscoper/evidence_table.py`) uses the bundled 20-study RNA localization evidence table (`src/rna_localization_evidence.tsv`):

    - **Per-study LENS gate**: each study of a structure with at least 20 panel genes is tested on its own in the LENS decoder against expression-matched random gene sets (z threshold 3, Bonferroni-corrected for the number of studies). Structures passing in ≥ 2 studies are labelled. Nuclear structures drop genes with ER or mitochondrial evidence.
    - **Specific genes**: a structure also needs at least 50 measured genes without evidence for another structure of the same side. The gate counts shared genes but the structure axis does not, and with few specific genes a label can mark regions depleted of the structure's RNA. A warning names the structures left out, and `evidence_table.structures.<structure>.axis_genes` in `evidence_annotation_report.json` gives the count.
    - **Structure axes**: on each side only genes without evidence for another structure of that side are used, so the ER and Mitochondria axes stay distinct. The direction (mean marker vector minus mean gene vector, in GE and the LENS decoder) is smoothed over `evidence_axis_smooth_transcripts` (`50`) transcripts. Gene identities shuffled within cell sides give `subcellular_q__*`, the estimated share of false labels at a score.
    - **Amount and place**: each structure starts from the MetaSpots with `q <= evidence_axis_q` (`0.2`). Cell sides with ≥ 50 transcripts then get a signal — the share of the structure's markers among transcripts of reference genes, shrunk toward the dataset share for cells with few transcripts — mapped by quantile interpolation onto cells with detected markers (zero without any). Within each cell the MetaSpots with the highest structure score are labelled until the cell's share is reached.
    - **Layers & `subcellular_annotation`**: each structure has a boolean layer `subcellular_label__<structure>`; layers may overlap. `subcellular_annotation` keeps one label per MetaSpot (lowest `q`; ties go to ER), else `Nucleus`/`Cytosol`.

## Held-out validation

Marker genes are held out in turn, and the run reports whether their RNA is enriched in the regions labelled without them. This check does not change the labels. If the data cannot tell nucleus from cytoplasm, only `Nucleus` and `Cytosol` are reported. See [how to read the result](outputs.md#which-labels-have-support).

??? note "Validation settings"
    Held-out validation (`evidence_validation_folds`: `5`, `evidence_bootstrap`: `2000`, `evidence_axis_validation_cells`: `3000`, `evidence_min_gene_transcripts`: `50`) checks independent marker enrichment without altering labels. `evidence_max_cells` (`10000`) bounds the cells used to set thresholds; `evidence_seed` (`0`). `evidence_min_resolution` (`0.7`) checks symmetric cross-half nucleus vs. cytoplasm accuracy (`resolution.status`: `pass`, `fail`, or `indeterminate` when fewer than 30 genes or 30 cells have enough transcripts for the test); below it only `Nucleus`/`Cytosol` is reported.

## Reference { #reference }

The evidence table holds one row per gene, structure, study and assay (20 studies, 12,117 genes); `annotation.evidence_table_file` replaces it (tab-separated columns `gene`, `structure`, `study`, `percentile`).

| Structure | Studies (assay) |
| --- | --- |
| ER | Fazal 2019 (APEX-seq), Kaewsapsak 2017 (APEX-RIP), Li 2022 (MERR APEX-seq), Xia 2019 (MERFISH), Wang 2019 (CAP-seq), Hou 2026 (PhotoPL), Luo 2025 (LOCL-TL), Horste 2023 (rough ER sorting) |
| Mitochondria | Fazal 2019 (APEX-seq), Sharma 2026 (APEX-seq), Wang 2019 (CAP-seq), Villanueva 2024 (sLoRNA), Hou 2026 (PhotoPL), Kaewsapsak 2017 (APEX-RIP, matrix), CAT-seq 2025, Luo 2025 (LOCL-TL), Qin 2021 (SYNJ2BP RIP-seq) |
| Nuclear Speckle | Barutcu 2022 (APEX2-seq), Khyzha 2025 (RT&Tag), McIntyre 2025 (SON APEX-seq), Wu 2024 (ARTR-seq) |
| Lamina | Fazal 2019 (APEX-seq), Barutcu 2022 (APEX2-seq), Li 2022 (APEX-seq), Tran 2021 (APEX-RIP), Knutson 2025 (μMap-seq) |
| Nucleolus | Fazal 2019 (APEX-seq), Engel 2022 (Halo-seq), Knutson 2025 (μMap-seq), Barutcu 2022 (APEX2-seq), Ahola 2026 (Halo-seq) |
| Nuclear Pore | Fazal 2019 (APEX-seq) |

Nuclear Pore has a single study and cannot pass the two-study gate. When at least four `MT-*` genes are measured, they are added to the Mitochondria markers. Symbols are human; see [gene names and species](inputs.md#gene-names). Panel genes named by a previous HGNC symbol or an alias are matched through `src/hgnc_symbol_map.tsv` (`cellscoper/gene_symbols.py`). `annotation.reference_exclude_genes_file` holds genes out of the reference (plain text, one gene symbol per line).

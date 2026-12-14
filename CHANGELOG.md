# Changelog

All notable changes to this project are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and the project follows Semantic Versioning.

## [Unreleased]

### Changed
- Cytoplasmic structure axes use only structure-specific evidence genes (`evidence_axis_specific_cytoplasm: true`).
  With the shared genes, the ER and Mitochondria axes were almost the same direction.
- Cytoplasmic label layers take their per-cell amount from a cell signal and their position from the structure score
  (`evidence_layer_amount: cell_signal`, `evidence_amount_top_genes: 20`); `spatial` keeps the previous `q`-threshold
  layers. Target shares are mapped by quantile interpolation from the positive `q`-layer distribution onto cells with
  detected marker transcripts (and set to zero when no marker transcript is present), preventing zero-slot spread when a
  dominant cell population lacks within-cell spatial contrast. Structures that fill a cell are no longer read as scarce
  there when their RNA comes from reference genes.
- The cell signal is the share of the structure's markers among the transcripts of reference genes
  (`evidence_amount_signal: covered`; `top_genes` keeps the share after removing each cell's top genes), shrunk toward
  the dataset share for cells with few transcripts (`evidence_amount_shrink: true`). The MetaSpot that crosses a cell's
  share is labelled only when its midpoint lies within it (`evidence_amount_rounding: nearest`); always labelling it
  labelled cells with few, large MetaSpots 7-9 percentage points more than deep cells. `evidence_amount_protect_q`
  (default off) keeps strong `q`-layer MetaSpots labelled.
- Nuclear label layers take their amount from the cell signal as well (`evidence_amount_nuclear: true`), so nuclear
  amounts no longer rise with RNA depth; `false` keeps the `q`-threshold layers in the nucleus.
- The default label rule is `evidence_label_rule: evidence_table`; set `lens_count` to keep the v1.0.0 labels.
- The mitochondrial structure is named `Mitochondria` (formerly `OMM`): its evidence covers outer-membrane, matrix and
  whole-mitochondrion assays. Output columns follow (`subcellular_q__Mitochondria`, ...); reference and evidence tables
  that use `OMM` are read as `Mitochondria`.
- Mitochondrially encoded RNAs (`MT-*`, at least four measured) are added to the Mitochondria markers instead of replacing
  them. Data without them are unaffected.
- The resolution check gates on the symmetric cross-half within-cell nucleus vs cytoplasm classification accuracy (`evidence_min_resolution: 0.7`), avoiding dilution from unlocalized or low-count genes while keeping `nuclear_contrast` and `split_half_spearman` in the report. It reports `pass`, `fail` or `indeterminate`; a check that cannot be computed no longer counts as passed.
- Bundled references use current HGNC symbols (HGNC 2026-11-27): 1,090 evidence-table rows, 61 extra markers, 235 APEX-seq
  and 188 RNALocate human entries were renamed from previous symbols or aliases, which also joins the evidence of 201 genes
  that the evidence table listed under two names. The published names stay in `source_gene`.
- Panel genes named by a previous symbol or an alias are matched to the reference (`cellscoper/gene_symbols.py`,
  `src/hgnc_symbol_map.tsv`); mitochondrially encoded genes only by their `MT-` names.

### Fixed
- Diagnostic figures and the cell × structure table use the same structure-specific cytoplasmic markers as the labels
  (`evidence_axis_specific_cytoplasm`); before, their ER and Mitochondria marker sets shared genes.
- The evidence table no longer contains MERFISH blank probes (30 rows, `BLANK-*`).
- LENS uses bf16 only on GPUs that support it natively.
- The documented reference sources and gene counts match the bundled marker table.

### Added
- `cell_structure_features.parquet` has a `reference_coverage` column: the share of the cell side's RNA from genes of the
  localization reference. Structure amounts are underestimated in cells whose RNA lies mostly outside it.
- `evidence_label_rule: evidence_table` (`cellscoper/evidence_table.py`): structures are gated per study of a bundled
  RNA localization evidence table (`src/rna_localization_evidence.tsv`, 20 studies) and labelled where the structure-axis
  false-label estimate is at most `evidence_axis_q`; the lowest `q` wins where structures overlap, nuclear axes use structure-specific
  genes. `annotation.evidence_table_file` replaces the table. A structure needs at
  least two passing studies; nuclear structures drop genes with ER or mitochondrial evidence.
- The `evidence_table` rule also writes one label layer per structure, `subcellular_label__<structure>` (q at most
  `evidence_axis_q` on the structure's side, layers may overlap), to `final_data`; the cell x structure table reports
  each structure's layer as `layer_metaspot_share` and `layer_transcript_share`.
- `requirements-tested.txt`: pinned versions of a tested environment.

## [1.0.0] - 2026-11-18

First release under the name CellScoper. The repository was previously named CellScope; this release replaces that
code. The packaged defaults are the configuration of the v1.0.0 results.

### Changed compared with the earlier CellScope code
- The package is `cellscoper` and the command is `cellscoper` (was `cellscope`).
- Representation: the CA-DMGI graph model is replaced by a spatial gene embedding (GE) and LENS, a masked-transcript
  model that learns where each MetaSpot's RNA departs from its own cell side.
- MetaDomains are found from LENS without reference genes: modes that exceed gene-shuffled cells and recur in both
  halves of the cells and across restarts; their number comes from the data. They replace fixed-number KMeans clusters.
- Annotation (`evidence_label_rule: lens_count`): a structure is labelled only if its held-out reference markers pass a
  gate against random gene sets; LENS gene weights set the amount per cell side and evidence and structure-axis ranks
  set the placement. Every labelled structure is validated on held-out reference markers. When a dataset cannot
  resolve the nucleus from the cytoplasm, only `Nucleus`/`Cytosol` are reported.
- Transcripts foreign to the cell's expression group (mostly segmentation spillover) are removed by default
  (`module1.remove_foreign_transcripts`).

### Added
- Cell × structure table (`cell_structure_features.parquet`): per cell side, label amounts and a pair co-localisation
  ratio.
- Diagnostic figures (`figures/01–09`) and a generated `OUTPUT_GUIDE.md` in every output folder; the LENS training
  curve (`intermediate_results/module5_lens_training.csv`).
- Scale-aware execution for whole sections: streaming profile, partitioned final table and sampled LENS training.

### Removed
- CA-DMGI (Modules 7–8), consensus Leiden and hierarchical MetaDomain clustering, the count-based annotation rule,
  the benchmark helpers and the `cellscope` command alias.

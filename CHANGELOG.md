# Changelog

All notable changes to this project are documented in this file. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and the project follows Semantic Versioning.

## [Unreleased]

### Changed
- The installation page gives the install time and disk space, checks the GPU right after installation, and has the command
  that installs PyTorch 2.5.1 for computers whose NVIDIA driver is too old for the latest PyTorch.
- Examples: a new figure compares the MetaDomains, which use no reference genes, with the structure labels, in the 1,000
  cells and in the whole section. Shares of single genes are shown next to the share of all genes, and `WSB1` is an
  example of a gene whose location differs between cell types.
- Menu entries and page titles of the examples match, their figures have text descriptions, and the same cell type has
  the same color in both cell type comparisons.

- The Xenium example uses a deeper region of the same lymph node: 281 instead of 148 transcripts in the median cell, so
  that structures can be measured in about 90% of the cells instead of 64%.

### Fixed
- The Xenium example said that only the order of the top three cell types depends on the depth window. It is the top four.

## [1.3.2] - 2026-12-23

Labels and tables are the same as in 1.3.1 for the same input and configuration. Resuming an output directory of 1.3.1
starts from the first stage and redraws the figures in the new colors.

### Changed
- The page that zooms into one cell shows a cell in which all four structures are easy to see, and says that it was picked.
- `plot_cell`, the diagnostic figures, the examples and the documentation share one set of colors, the same as in the
  workflow figure: ER blue, mitochondria orange, speckles green, lamina pink, nucleolus yellow. ER and mitochondria had
  the opposite colors before. `plot_cell` shades the cell and the nucleus instead of drawing a dotted nucleus. Labels and
  tables are unchanged.

### Fixed
- The gene lookup at the end of that page uses `XBP1`. `MALAT1` is not in the example data.

## [1.3.1] - 2026-12-23

Labels and tables are the same as in 1.3.0 for the same input and configuration. Resuming an output directory of an
earlier version reruns all stages, because checkpoints are tied to the source files.

### Added
- Documentation: how to convert a CosMx export into the three input tables, a page with all command options and the
  functions for results, how gene names of mouse and other species are matched, and how to install a fixed version.
- Input checks right after the tables are read. A run stops with an explanation when the tables have no cell ID in common,
  when an outline table uses another unit or has x and y swapped, or when no gene is in the reference for structure labels.
  The log says how many cells are kept and how many lack an outline. Results of correct inputs are unchanged.

### Fixed
- The search on the Chinese documentation site finds Chinese words.
- LENS training no longer prints a PyTorch warning about converting a tensor to a scalar.
- A run no longer fails while writing the cell × structure table when no structure has marker genes in the panel.

## [1.3.0] - 2026-12-23

Labels and tables are the same as in 1.2.0 for the same input and configuration. Resuming an output directory of an
earlier version reruns all stages, because checkpoints are tied to the source files.

### Added
- `cellscoper.read_structures(out_dir)` returns the supported structures as an AnnData of cells × structures, with the
  evidence for each structure in `var`. Cells with fewer than 50 transcripts on the structure's side are missing (NaN).
- `cellscoper.plot_cell(out_dir, cell_id)` draws one cell with its outlines, in Matplotlib or as an interactive Plotly
  figure.
- Example `examples/xenium.ipynb` with a small Xenium folder: filter, run, decide which structures to use, compare cell
  types, and move on to the whole section.

### Changed
- The other example notebooks are shorter and say for each result what to look for, what it shows and what to check. The
  whole-section page is a showcase with its code folded.
- The input page covers Xenium output from before version 3.0 and cells with several nuclei. The results page explains the
  `validated` flag.

### Fixed
- Diagnostic figures draw the nucleus outline that decides which transcripts are nuclear. For cells with several nuclei
  the drawn line differed from it; the labels are unchanged.
- `--dry-run-diff` leaves `run_manifest.json` and `effective_params.yaml` of the last run unchanged and prints the stage
  the next run would start from.
- The log line of each structure names the held-out marker check instead of calling its result `supported`, the word used
  for the structures that are labelled.

## [1.2.0] - 2026-12-22

Labels differ from 1.1.1 in two cases; otherwise they are the same for the same input and configuration.

- Small targeted panels can lose structure labels, because a structure now needs at least 50 specific genes.
- Labels change for sections with more than 1 million MetaSpots that ran with the default
  `module5.lens_spots_per_epoch: 0`. To train on every MetaSpot in each epoch, set it to a number above the MetaSpot
  count.

Resuming an output directory of an earlier version reruns all stages, because checkpoints are tied to the source files.

### Changed
- A structure is labelled only when at least 50 measured reference genes are specific to it, in addition to two passing
  studies. On panels of a few hundred genes, few specific genes remain and a label could mark regions depleted of the
  structure's RNA. The report gives the count as `axis_genes`, and a warning names the structures left out.
- Whole sections need no configuration file: with `module5.lens_spots_per_epoch: 0`, LENS trains on a random 1 million
  MetaSpots per epoch when a section has more than that. Smaller samples use all MetaSpots, in sharded runs too.
- The workflow and annotation pages explain each step in plain words, with the details folded; the home page links to the
  example notebooks.
- The documentation examples are Jupyter notebooks shown with their outputs and interactive plots: from RNA to structures
  (`examples/discovery.ipynb`), adding structures to a Scanpy, Squidpy or Seurat analysis
  (`examples/single_cell.ipynb`) and a whole section (`examples/whole_section.ipynb`). `discovery.ipynb` needs `plotly` and runs all 1,000 cells unless `quick = True`.

### Fixed
- Table-of-contents links on the Chinese notebook pages jump to their headings.

## [1.1.1] - 2026-12-22

Labels and tables are the same as in 1.1.0 for the same input and configuration. Resuming a 1.1.0 output directory
reruns all stages, because checkpoints are tied to the source files.

### Added
- Unknown or misspelled options in a configuration file print a warning with the closest known option; they were ignored
  without notice.
- Documentation: a structure annotation page, definitions of every column in `cell_structure_features.parquet`, example
  result figures and run times, and installation commands in the README.
- The package is tested on Python 3.9 as well as 3.11.

### Changed
- Comments in `config/params.yaml` are in English.
- The configuration page lists common settings first. The workflow and whole-section figures are updated.

### Fixed
- Documentation: a share of 0 for a structure outside `supported_structures` means that the data did not support
  labelling it.

## [1.1.0] - 2026-12-16

Default labels differ from 1.0.0: annotation now uses the RNA localization evidence table (see Changed).

### Added
- Sections too large for memory run in shards of whole cells (`execution.sharded_min_transcripts`,
  `execution.shard_max_transcripts`). Geometry, MetaSpots, MetaSpot vectors and output files are made shard by shard; the
  foreign-transcript table, gene embedding, LENS, MetaDomains, thresholds and amount ranking use the whole section.
  Labels equal those of an in-memory run. Stopped runs continue after the last finished step.
- One label layer per structure, `subcellular_label__<structure>` (layers may overlap), in `final_data`; the cell x
  structure table reports each layer as `layer_metaspot_share` and `layer_transcript_share`.
- `cell_structure_features.parquet` has a `reference_coverage` column: the share of the cell side's RNA from genes of the
  localization reference. Structure amounts are underestimated in cells whose RNA lies mostly outside it.
- `requirements-tested.txt`: pinned versions of a tested environment.
- A user guide in English and Chinese (`docs/`, `docs_zh/`), a 1,000-cell Atera example with tutorials (`examples/`),
  `pyproject.toml` and a CPU `Dockerfile`.

### Changed
- Annotation (`cellscoper/evidence_table.py`): structures are gated per study of a bundled RNA localization evidence
  table (`src/rna_localization_evidence.tsv`, 20 studies; `annotation.evidence_table_file` replaces it). A structure
  needs at least two passing studies; nuclear structures drop genes with ER or mitochondrial evidence, and cytoplasmic
  structure axes use only structure-specific genes (with shared genes the ER and Mitochondria axes were almost the same
  direction). MetaSpots are placed by the structure score where the structure-axis false-label estimate is at most
  `evidence_axis_q`; the lowest `q` wins where structures overlap.
- The amount of each structure per cell side comes from a cell signal: the share of the structure's markers among the
  transcripts of reference genes, shrunk toward the dataset share for cells with few transcripts, mapped by quantile
  interpolation onto cells with detected marker transcripts (zero without any). The MetaSpot that crosses a cell's share
  is labelled only when its midpoint lies within it; always labelling it labelled cells with few, large MetaSpots 7-9
  percentage points more than deep cells. Nuclear amounts no longer rise with RNA depth, and structures that fill a cell
  are no longer read as scarce there.
- The mitochondrial structure is named `Mitochondria` (formerly `OMM`): its evidence covers outer-membrane, matrix and
  whole-mitochondrion assays. Output columns follow (`subcellular_q__Mitochondria`, ...); tables that use `OMM` are read
  as `Mitochondria`.
- Mitochondrially encoded RNAs (`MT-*`, at least four measured) are added to the Mitochondria markers. Data without them
  are unaffected.
- The resolution check gates on the symmetric cross-half within-cell nucleus vs cytoplasm classification accuracy
  (`evidence_min_resolution: 0.7`), keeping `nuclear_contrast` and `split_half_spearman` in the report. It reports
  `pass`, `fail` or `indeterminate`; a check that cannot be computed no longer counts as passed.
- The evidence table uses current HGNC symbols (HGNC 2026-11-27): 1,090 rows were renamed from previous symbols or
  aliases, which also joins the evidence of 201 genes listed under two names. The published names stay in `source_gene`.
- Panel genes named by a previous symbol or an alias are matched to the reference (`cellscoper/gene_symbols.py`,
  `src/hgnc_symbol_map.tsv`); mitochondrially encoded genes only by their `MT-` names.
- Diverging colour scales in the diagnostic figures use red for high and blue for low values.

### Removed
- Annotation keeps one rule, the evidence-table rule with cell-signal amounts. Removed: the `lens_count` and `axis`
  label rules (`evidence_label_rule`, `evidence_amount_threshold`, `cellscoper/lens_count.py`), the alternative amount
  options (`evidence_layer_amount`, `evidence_amount_top_genes`, `evidence_amount_signal`, `evidence_amount_shrink`,
  `evidence_amount_rounding`, `evidence_amount_protect_q`, `evidence_amount_nuclear`), `evidence_axis_source`,
  `evidence_axis_radial_bands`, `evidence_axis_specific_cytoplasm` and `annotation.method`. Configuration files that
  still set one of them stop with an error naming it.
- The RNALocate v3, APEX-seq and extra-marker reference tables (`cellscoper/reference.py`, `--gold-data`,
  `evidence_marker_margin`, `apex_omm_*`, `rnalocate_*`); the evidence table is the only reference.
- Output columns `subcellular_annotation_validated`, `subcellular_annotation_exploratory` (both equal to
  `subcellular_annotation` under the evidence-table rule) and `subcellular_annotation_placed`;
  `subcellular_annotation_support` takes the values `segmentation` and `validated`. `subcellular_annotation_domain` is
  the most common final label of each MetaDomain side.
- LENS and spatial gene embedding alternatives: `module5.lens_background` (LENS always predicts against the cell side's
  own RNA), `module5.lens_absolute_position` (transcripts never carry their radial position) and
  `module5.gene_embedding_scale` (the embedding is always multiscale). The function defaults of `lens_embedding` and
  `metaspot_gene_embedding` used the removed alternatives; they now match the pipeline.
- Geometry, local-composition and MetaSpot alternatives: `module1.include_directional` (directional features are always
  computed), `module1.use_input_nucleus_flags` (nuclear membership always comes from the nucleus polygons),
  `module1.boundary_distance` (always the nearest boundary vertex), `module2.bow_weight_mode`, `module2.use_tfidf`,
  `module2.tf_norm`, `module2.idf_mode` (always Gaussian weights, term frequencies and `log1p` IDF),
  `module2.svd_sample_cells` (the IDF sample is bounded by `max_svd_rows` / `max_rows_per_cell_for_svd`),
  `module3.segmentation_geometry`, `module3.segmentation_spatial_share`, `module3.small_backend_cells` and
  `module3.use_z_location` (z is used whenever it is complete and finite).
- Output and resume alternatives: `io.final_format` and `io.write_csv_copy` (transcript output always
  uses Parquet; a failed Parquet write stops the run instead of falling back to CSV), `io.h5ad_compression` and
  `module6.h5ad_compression_override` (always lzf), `io.lite_intermediate`, `io.write_intermediate_csv`,
  `io.write_intermediate_parquet`, `io.write_diagnostic_tables`, `io.write_diagnostic_csv`, `io.write_diagnostic_parquet`,
  `module6.save_shape_summary`, `io.drop_embeddings`, `io.final_keep_columns`, `io.provenance_hash_inputs` (inputs and
  references are always hashed), `io.write_partitioned_dataset` and `execution.partition_rows` (in-memory runs write
  one `final_data.parquet`; sharded runs keep `final_data_dataset/`), `io.resume_policy` and `--resume-policy` (resume
  always reruns from the first changed stage; `--no-resume` and `--resume-from` remain), the execution-profile aliases
  `full_batch`, `full-batch` and `large`, `runtime.scanpy_n_jobs` and `runtime.use_threadpoolctl` (threadpoolctl
  limits are always applied). `adata1.uns["execution_plan"]` no longer has `partition_rows`, `partitioned_annotation`
  and `full_diagnostics` (schema version 3).
- Reading of checkpoints no current run writes: CSV intermediate tables, full Module 1-3 and Module 5 point tables, the
  annotation checkpoint, the Module 3 audit table, shapely WKB polygon columns and precomputed composition columns.
  Output directories written by earlier versions cannot be resumed and need a new run.
- Copies of the raw inputs (`.spatial.parquet`, `.cell_boundaries.parquet`, `.nucleus_boundaries.parquet`): the inputs
  are fingerprinted by content and read again when preprocessing has to be redone. The unused Module 2 model file
  (`module2_local_composition.joblib`) is no longer written.

### Fixed
- Resume: the run state records the fingerprint of a stage only once that stage has finished. A run stopped during the
  build stage and then restarted with changed annotation settings annotated the build checkpoints of an earlier run.
- Resume: a checkpoint is removed before it is written (also when intermediates are not written), so a failed or skipped
  write no longer leaves the file of an earlier run to be read as this run's. The low-memory final write reads
  `module5_final_data` only when this run wrote or reused it.
- Resume: `--no-resume` no longer reuses the compact Module 3 membership or the late point table, and the membership is
  no longer reused after a change to the source files that produce it.
- Resuming the annotation from the final outputs drops the annotation columns of the earlier run first; a label layer the
  new annotation does not produce was kept before.
- A resumed run that reuses the Module 3 membership writes the `metaspot` column with the same type as a fresh run.
- Resuming at the annotation stage no longer reads the input and preprocessed transcript tables, and the build stage no
  longer returns a second copy of the transcript table.
- Module 2 settings that are not numbers stop the run; they were silently replaced by built-in values, which also
  differed from the packaged defaults.
- Sharded runs delete the raw input shards only after all geometry steps are recorded, so a run stopped in between can
  continue.
- Diagnostic figures draw cell outlines correctly when boundary files list boundary pixels without contour order.
- Diagnostic figures and the cell x structure table use the same structure-specific cytoplasmic markers as the labels.
- The evidence table no longer contains MERFISH blank probes (30 rows, `BLANK-*`).
- LENS uses bf16 only on GPUs that support it natively.
- The documented reference sources and gene counts match the bundled marker table.
- The MetaDomain count in the run summary and `OUTPUT_GUIDE.md` no longer includes the background.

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

"""Final outputs: the OUTPUT_GUIDE.md index."""

from typing import Any, Mapping
import os
import tempfile

from .checkpoints import _intermediate_dirname


def _write_output_guide(
    out_dir: str,
    *,
    counts: Mapping[str, Any],
    annotation_enabled: bool,
    primary_data_product: str = "final_data.parquet",
) -> str:
    """Write a concise human-readable index of production and audit outputs."""
    intermediate_name = _intermediate_dirname()
    guide_path = os.path.join(out_dir, "OUTPUT_GUIDE.md")
    count_text = (
        f"{int(counts.get('n_transcripts') or 0):,} transcripts, "
        f"{int(counts.get('n_cells') or 0):,} cells, "
        f"{int(counts.get('n_metaspots') or 0):,} MetaSpots, and "
        f"{int(counts.get('n_metadomains') or 0):,} MetaDomains"
    )
    annotation_section = ""
    if annotation_enabled:
        annotation_section = """
## Subcellular annotation

- `subcellular_annotation`: the final label. Each MetaSpot has one continuous
  score per structure, read from the spatial gene embedding and LENS along the
  direction of the structure's genes in the RNA localization evidence table and
  averaged over neighbouring MetaSpots of its cell side. A structure is labelled
  only when its genes rank high on the LENS decoder in at least two independent
  studies of the evidence table (per-study gate) and at least 50 measured genes
  are specific to it (small panels often have fewer); otherwise its MetaSpots stay
  `Nucleus` or `Cytosol`, so cells need not show every structure.
- `subcellular_score__<structure>`, `subcellular_q__<structure>`: the
  continuous structure score of each MetaSpot and the estimated share of false
  labels at that score, from gene-shuffled cells.
- `subcellular_label__<structure>`: the structure's own label layer. How many
  MetaSpots of a cell carry it follows the cell's share of the structure's
  RNA (cell signal); which MetaSpots carry it follows the score. Layers may
  overlap (ER and Mitochondria do); `subcellular_annotation` keeps one label per
  MetaSpot, the structure with the lowest `q`.
- `subcellular_annotation_support`: `segmentation` for Nucleus/Cytosol, decided
  by the nuclear boundary; `validated` for a structure that passed the
  per-study gate. Labelled regions carry more of the structure's RNA than the
  rest of the cell, typically by a few tens of percent, so read them as
  "enriched for", not "is".
- `evidence_annotation_report.json`: the per-study gate of every structure
  (`evidence_table`), and the held-out check of the score: marker genes left out
  of the score are tested for enrichment in MetaSpots with `q` at most
  `evidence_axis_q` (`structures`, with confidence intervals).
- `meta-domain`: MetaDomain found from LENS without reference genes
  (HDBSCAN against gene-shuffled cells), -1 = background; per-MetaDomain side,
  nucleus share, top genes and nucleus-boundary flag in
  `adata1.uns["metadomain_discovery"]`. A flagged MetaDomain follows the
  nucleus-cytoplasm contrast across the nucleus outline.
- `cell_structure_features.parquet` (with `io.cell_structure_features`):
  one row per cell side and structure / MetaDomain: label shares (fall with
  depth), the shares of the structure's label layer (`layer_*_share`) and the pair co-localisation ratio `concentration` (no depth bias,
  noisy per cell: compare groups by sum(`pair_obs`) / sum(`pair_exp`)), and `reference_coverage`, the share of the cell
  side's RNA from genes of the localization reference: cells whose RNA is mostly outside it (hepatocytes, plasma cells)
  have their structure amounts underestimated, so check it before comparing cell types.
- `gene_structure_composition.parquet` (with `io.cell_structure_features`):
  per gene, cell side and final label, the transcript count and the fraction
  of the gene's transcripts on that side carrying the label.

Comparing cells: use `cell_structure_features.parquet`. A cell's labelled
share of a structure is its amount, judged by the same threshold in every cell;
it rises with transcript depth, so compare cell types at matched depth. The
pair co-localisation ratio measures how concentrated the structure's RNA is
inside the cell, has no depth bias, and does not rise when a structure fills
the cell. The `subcellular_score__*` columns are
relative to the cell's own RNA mixture.
"""
    primary_name = os.path.basename(primary_data_product)
    text = f"""# CellScoper output guide

This successful run contains {count_text}.

The MetaDomain count excludes background (`meta-domain = -1`), even when
`adata2.h5ad` includes a background row. See `adata1.uns["metadomain_discovery"]`
for domain profiles, top genes and nuclear fractions.

## Primary data products

- `{primary_name}`: transcript-level production result written successfully by
  this run.
- `adata1.h5ad`: MetaSpot-level production object with the same annotation
  columns in `obs`; the validation report is also stored in
  `uns[\"evidence_annotation\"]`.
- `adata2.h5ad`: internal MetaDomain evidence and clustering object; it is not
  the final annotation grain.
- `effective_params.yaml`, `params_used.yaml`, and `run_manifest.json`:
  configuration and provenance required to reproduce the run.
{annotation_section}
## Diagnostic figures (`figures/`, with `io.write_intermediate_figures`)

What each step did, in pipeline order. They summarise this run for checking;
the numbers behind them are in the files above.

- `01_foreign_transcripts.png`: transcripts per cell before and after removing
  genes foreign to the cell's expression group, removed share per cell and per
  internal group (k-means on expression, not a cell-type annotation).
- `02_metaspots.png`: MetaSpots per cell, transcripts per MetaSpot, and
  MetaSpots against cell depth.
- `03_gene_embedding.png`: mean similarity of the spatial gene embedding
  between reference marker sets (diagonal = within one set) and within each set
  against random gene sets of equal size; a high diagonal means the embedding
  captured the markers' co-localisation.
- `04_lens_training.png` (table: `{intermediate_name}/module5_lens_training.csv`):
  on held-out cells, how much more likely LENS makes the true hidden gene than
  a guess from the cell's average RNA (%), per epoch, and the training loss;
  the kept epoch is marked.
- `05_lens_signal.png`: share of MetaSpots with a strong LENS signal in real
  cells against the same cells with genes shuffled inside each cell side; along
  each structure's direction (what the labels use), how much more real scores
  vary than shuffled ones and how little they share with them (MetaSpot size
  and position); and real minus shuffled signal in one example cell.
- `06_metadomains.png`: size, nucleus share and top genes of each MetaDomain;
  share above threshold in real against gene-shuffled cells.
- `07_annotation_validation.png`: held-out marker enrichment with 95% CI and
  pass/fail per structure, share of MetaSpots per final label, held-out marker
  AUROC against random gene sets.
- `08_structure_share_vs_depth.png`: labelled share against RNA depth per cell
  side; the rise with depth is why cells are compared at matched depth.
- `09_example_cells.png`: six cells chosen by RNA depth only (10–97%
  quantiles): transcripts with cell and nucleus outlines, MetaSpots, final
  labels and MetaDomains.
- `10_embedding_rgb.png`: the same cells coloured by the first three
  principal components of the MetaSpots' LENS representation (red, green,
  blue); regions of one colour show structure before any label is applied.

## Checkpoints and compact QC

Other files under `{intermediate_name}/` are restart checkpoints or compact
diagnostic tables. They should not be presented as final biological results
unless their observation unit and decision stage are stated explicitly.
"""
    fd, temporary = tempfile.mkstemp(
        prefix=".OUTPUT_GUIDE.",
        suffix=".tmp.md",
        dir=out_dir,
    )
    os.close(fd)
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write(text.strip() + "\n")
        os.replace(temporary, guide_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return guide_path

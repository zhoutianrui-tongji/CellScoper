"""Checks of the input tables right after they are read: mistakes that would otherwise fail late, or in unclear words.

They only stop a run or write a log line; the data are never changed.
"""
from __future__ import annotations

import logging
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

COORDINATE_CHECK_CELLS = 2000
MIN_OVERLAPPING_CELLS = 0.25  # 正确的输入接近 1，单位不符或 x/y 互换时接近 0


def _examples(ids: Iterable[str]) -> str:
    return ", ".join(repr(str(i)) for i in list(ids)[:3]) or "none"


def check_shared_cells(transcript_cells: Sequence[str], outline_cells: Sequence[str], nucleus_cells: Sequence[str]) -> None:
    """Stop when no cell is in all three tables; otherwise log how many cells are kept and why others are left out.
    The arguments hold every cell ID once."""
    cells = pd.Index(transcript_cells)
    outlined, nucleated = cells.isin(outline_cells), cells.isin(nucleus_cells)
    kept = int((outlined & nucleated).sum())
    if not kept:
        raise ValueError(
            "No cell_id is present in all three tables, so no cell can be used. Examples: "
            f"transcripts {_examples(cells)}; cell boundaries {_examples(outline_cells)}; "
            f"nucleus boundaries {_examples(nucleus_cells)}. Check prefixes, suffixes, leading zeros and number formats."
        )
    logging.getLogger("cellscoper").log(
        logging.INFO if kept >= len(cells) / 2 else logging.WARNING,
        "Cells kept: %d of %d cell IDs in the transcript table | without a cell outline: %d | without a nucleus outline: %d",
        kept, len(cells), int((~outlined).sum()), int((outlined & ~nucleated).sum()),
    )


def _boxes(table: pd.DataFrame, x: str, y: str) -> pd.DataFrame:
    return table.groupby("cell_id", observed=True).agg(x0=(x, "min"), x1=(x, "max"), y0=(y, "min"), y1=(y, "max"))


def _overlap(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
    b = b.reindex(a.index)
    return ((a.x0 <= b.x1) & (b.x0 <= a.x1) & (a.y0 <= b.y1) & (b.y0 <= a.y1)).to_numpy()


def check_coordinates(transcripts: pd.DataFrame, cell_boundaries: pd.DataFrame, nucleus_boundaries: pd.DataFrame) -> None:
    """Stop when an outline table does not share the coordinate system of the transcripts: in most cells, the outline and
    the transcripts of the same cell cover areas that do not touch. ``transcripts`` holds the rows of a sample of cells."""
    placed = _boxes(transcripts, "x_location", "y_location")
    apart, example = {}, ""
    for name, table in (("cell boundaries", cell_boundaries), ("nucleus boundaries", nucleus_boundaries)):
        outlines = _boxes(table[table["cell_id"].isin(placed.index)], "vertex_x", "vertex_y")
        overlap = _overlap(outlines, placed)
        if overlap.mean() >= MIN_OVERLAPPING_CELLS:
            continue
        apart[name] = 1 - overlap.mean()
        cell = outlines.index[int(np.argmin(overlap))]
        a, b = placed.loc[cell], outlines.loc[cell]
        example = example or (
            f"In cell {str(cell)!r}, the transcripts span x {a.x0:.1f} to {a.x1:.1f}, y {a.y0:.1f} to {a.y1:.1f}, "
            f"and the {name} span x {b.x0:.1f} to {b.x1:.1f}, y {b.y0:.1f} to {b.y1:.1f}.")
    if apart:
        raise ValueError(
            f"The {' and '.join(apart)} do not share the coordinate system of the transcripts: they lie elsewhere in "
            f"{max(apart.values()):.0%} of the cells checked. {example} "
            "Check that all tables use the same unit (µm or pixels) and that x and y are not swapped."
        )


def check_reference_genes(gene_names: Iterable[str], annotation_config: Mapping[str, Any]) -> None:
    """Stop when no measured gene is in the localization reference, since no structure could be labelled."""
    from .evidence_annotation import _excluded_genes
    from .evidence_table import load_evidence_table
    from .gene_symbols import evidence_on_panel

    names = [str(g) for g in gene_names]
    panel = {g.upper() for g in names}
    excluded = _excluded_genes(annotation_config)
    reference = evidence_on_panel(load_evidence_table(annotation_config.get("evidence_table_file"), excluded), panel, excluded)
    if panel.isdisjoint(reference.gene):
        raise ValueError(
            f"None of the {len(panel):,} measured genes is in the reference for structure labels. Examples of feature_name: "
            f"{_examples(names)}. The reference uses human gene symbols such as 'ACTB'; convert Ensembl IDs to symbols. "
            "To find MetaDomains without structure labels, set annotation.enable to false in the --config file."
        )


__all__ = ["COORDINATE_CHECK_CELLS", "check_coordinates", "check_reference_genes", "check_shared_cells"]

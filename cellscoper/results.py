"""读取和查看一次已完成的运行：``read_structures`` 得到细胞 × 结构的 AnnData，``plot_cell`` 画出一个细胞。

两个函数只读输出目录，不改动其中任何文件。
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Optional, Tuple, Union

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from .evidence_annotation import AMOUNT_MIN_TRANSCRIPTS
from .io import _is_parquet, read_boundaries
from .run_figures import (
    BACKGROUND_COLOUR,
    CELL_FILL,
    DOMAIN_COLOURS,
    INK,
    METASPOT_COLOURS,
    MUTED,
    NUCLEUS_FILL,
    STRUCTURE_COLOURS,
    _colour,
    _outline_xy,
)

PathLike = Union[str, Path]
_BACKGROUND = "Background"
_VIEWS = {"rna": "RNA", "metaspot": "MetaSpots", "metadomain": "MetaDomains", "structure": "Structures"}


def read_structures(out_dir: PathLike, min_transcripts: int = AMOUNT_MIN_TRANSCRIPTS) -> ad.AnnData:
    """Share of each cell's RNA in every supported structure, as a cells x structures AnnData.

    ``X`` holds ``layer_transcript_share``: the share of the RNA on the structure's own cell side (nucleus or cytoplasm)
    that lies in the structure. It is NaN where that side has fewer than ``min_transcripts`` transcripts, which is too
    few to measure an amount.

    ``obs``: ``n_transcripts``, ``n_nucleus`` and ``n_cytoplasm`` of each cell.
    ``var``: ``side``; ``studies_passed`` (reference studies that support the structure); ``held_out_enrichment`` with
    ``ci_low`` and ``ci_high`` (held-out marker RNA in labelled regions relative to the rest; 1 = no enrichment) and
    ``held_out_passed``.
    ``layers``: ``n_transcripts`` and ``reference_coverage`` on the structure's side.
    ``uns["not_supported"]``: structures that the data did not support; they have no column.
    """
    out_dir = Path(out_dir)
    report_path = out_dir / "evidence_annotation_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"{report_path} not found: the run is unfinished or ran without annotation (annotation.enable: false)")
    report = json.loads(report_path.read_text())
    supported = list(report["supported_structures"])
    columns = ["cell_id", "in_nucleus", "feature", "n_transcripts", "layer_transcript_share", "reference_coverage"]
    table = pd.read_parquet(out_dir / "cell_structure_features.parquet", columns=columns)
    table["cell_id"] = table["cell_id"].astype(str)

    depth = table.drop_duplicates(["cell_id", "in_nucleus"]).pivot(index="cell_id", columns="in_nucleus", values="n_transcripts")
    depth = depth.reindex(columns=[True, False]).fillna(0).astype(int)
    obs = pd.DataFrame({"n_transcripts": depth.sum(axis=1), "n_nucleus": depth[True], "n_cytoplasm": depth[False]})
    obs.index.name = None

    rows = table[table["feature"].isin(supported)]

    def matrix(column: str) -> np.ndarray:
        wide = rows.pivot(index="cell_id", columns="feature", values=column)
        return wide.reindex(index=obs.index, columns=supported).to_numpy(float)

    share, side_depth = matrix("layer_transcript_share"), matrix("n_transcripts")
    share[~(side_depth >= min_transcripts)] = np.nan

    in_nucleus = rows.groupby("feature", observed=True)["in_nucleus"].first()
    var = []
    for name in supported:
        studies = report["evidence_table"]["structures"][name]["studies"].values()
        check = report["structures"].get(name, {}).get("levels", {}).get("axis", {})
        var.append({
            "side": "nucleus" if in_nucleus[name] else "cytoplasm",
            "studies_passed": sum(bool(study["pass"]) for study in studies),
            "held_out_enrichment": check.get("marker_enrichment"),
            "ci_low": check.get("ci_low"),
            "ci_high": check.get("ci_high"),
            "held_out_passed": bool(check.get("supported", False)),
        })
    var = pd.DataFrame(var, index=pd.Index(supported, dtype=object), columns=[
        "side", "studies_passed", "held_out_enrichment", "ci_low", "ci_high", "held_out_passed"])
    var = var.astype({"held_out_enrichment": float, "ci_low": float, "ci_high": float})
    return ad.AnnData(share, obs=obs, var=var, layers={"n_transcripts": side_depth, "reference_coverage": matrix("reference_coverage")},
                      uns={"not_supported": list(report["unsupported_structures"])})


def _read_cell(path: Path, cell_id: str, columns) -> pd.DataFrame:
    dataset = ds.dataset(path, format="parquet")
    columns = [c for c in columns if c in dataset.schema.names]
    return dataset.to_table(columns=columns, filter=pc.field("cell_id").cast("string") == cell_id).to_pandas()


def _outline(path: Optional[PathLike], recorded: str, cell_id: str, nucleus: bool) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Closed outline of one cell; ``recorded`` is the input path in the run manifest, used when ``path`` is None."""
    source = Path(path if path is not None else recorded)
    if path is None and not source.exists():
        warnings.warn(f"{source} has moved, so its outline is not drawn; pass the new path to plot_cell", stacklevel=3)
        return None
    if _is_parquet(str(source)):
        vertices = _read_cell(source, cell_id, ["cell_id", "vertex_x", "vertex_y"])
    else:
        vertices = read_boundaries(str(source))
        vertices = vertices[vertices["cell_id"] == cell_id]
    return _outline_xy(vertices, nucleus) if len(vertices) else None


def _view(points: pd.DataFrame, color: str) -> Tuple[pd.Series, dict]:
    """Label of every transcript in one view, and the colour of each label in drawing order."""
    if color == "rna":
        return pd.Series("RNA", index=points.index), {"RNA": INK}
    if color == "metaspot":
        codes = pd.factorize(points["metaspot"])[0] % len(METASPOT_COLOURS)
        return pd.Series(codes, index=points.index).astype(str), {str(k): shade for k, shade in enumerate(METASPOT_COLOURS)}
    if color == "metadomain":
        number = points["meta-domain"].astype(int)
        labels = ("MD" + number.astype(str)).where(number >= 0, _BACKGROUND)
        colors = {_BACKGROUND: BACKGROUND_COLOUR}
        colors.update({f"MD{k}": DOMAIN_COLOURS[k % len(DOMAIN_COLOURS)] for k in sorted(number[number >= 0].unique())})
        return labels, colors
    if "subcellular_annotation" not in points:
        raise ValueError("This run has no structure labels (annotation.enable: false); use color='metadomain'")
    labels = points["subcellular_annotation"].astype(str)
    order = ["Cytosol", "Nucleus"] + [k for k in STRUCTURE_COLOURS if k not in ("Cytosol", "Nucleus")]
    names = [k for k in order if k in set(labels)] + sorted(set(labels) - set(order))
    return labels, {name: _colour(name, i) for i, name in enumerate(names)}


def plot_cell(out_dir: PathLike, cell_id: str, color: str = "structure", *, gene: Optional[str] = None, ax=None,
              size: float = 3, interactive: bool = False, cell_boundaries: Optional[PathLike] = None,
              nucleus_boundaries: Optional[PathLike] = None):
    """Draw every transcript of one cell inside the outlines of its cell and nucleus (shaded).

    ``color``: ``"structure"``, ``"metadomain"``, ``"metaspot"`` or ``"rna"``. ``gene`` rings the molecules of one gene.
    The outlines are read from the input files recorded in the run; pass ``cell_boundaries`` and ``nucleus_boundaries``
    if those files have moved.

    Returns the Matplotlib axes. ``interactive=True`` returns a Plotly figure instead, with a button for each view and
    the gene name of every molecule (needs ``plotly``; ``ax`` and ``size`` do not apply).
    """
    if color not in _VIEWS:
        raise ValueError(f"color must be one of {', '.join(_VIEWS)}; got {color!r}")
    out_dir, cell_id = Path(out_dir), str(cell_id)
    manifest = json.loads((out_dir / "run_manifest.json").read_text())
    final = out_dir / "final_data.parquet"
    points = _read_cell(final if final.exists() else out_dir / "final_data_dataset", cell_id, [
        "cell_id", "feature_name", "x_location", "y_location", "metaspot", "meta-domain", "subcellular_annotation"])
    if points.empty:
        raise ValueError(f"No transcripts of cell {cell_id!r} in {out_dir}")
    ringed = points[points["feature_name"].astype(str) == gene] if gene else points.iloc[:0]
    if gene and ringed.empty:
        raise ValueError(f"Cell {cell_id!r} has no {gene} transcripts")
    outlines = [
        (_outline(cell_boundaries, manifest["inputs"]["cell_boundaries"]["path"], cell_id, nucleus=False), CELL_FILL, INK, 1.0),
        (_outline(nucleus_boundaries, manifest["inputs"]["nucleus_boundaries"]["path"], cell_id, nucleus=True), NUCLEUS_FILL, MUTED, 0.8),
    ]
    if interactive:
        return _interactive_cell(points, ringed, gene, outlines, color)

    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4.5))
    outlines = [entry for entry in outlines if entry[0] is not None]
    for outline, fill, _, _ in outlines:
        ax.fill(*outline, facecolor=fill, lw=0)
    labels, colors = _view(points, color)
    for name, shade in colors.items():
        group = points[labels == name]
        if len(group):
            ax.scatter(group["x_location"], group["y_location"], s=size, color=shade, linewidths=0,
                       label=name if color in ("structure", "metadomain") else None)
    for outline, _, edge, width in outlines:
        ax.plot(*outline, color=edge, lw=width)
    if gene:
        ax.scatter(ringed["x_location"], ringed["y_location"], s=max(30, 8 * size), facecolors="none", edgecolors=INK,
                   linewidths=1.2, label=gene)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_axis_off()
    return ax


def _interactive_cell(points: pd.DataFrame, ringed: pd.DataFrame, gene: Optional[str], outlines, color: str):
    import plotly.graph_objects as go

    fig, owner = go.Figure(), []
    outlines = [entry for entry in outlines if entry[0] is not None]
    for outline, fill, _, _ in outlines:
        fig.add_scatter(x=outline[0], y=outline[1], mode="lines", fill="toself", fillcolor=fill, hoverinfo="skip",
                        showlegend=False, line=dict(width=0))
    views = [v for v in _VIEWS if v != "structure" or "subcellular_annotation" in points]
    for view in views:
        labels, colors = _view(points, view)
        for name, shade in colors.items():
            group = points[labels == name]
            if group.empty:
                continue
            fig.add_scatter(x=group["x_location"], y=group["y_location"], mode="markers", name=name,
                            marker=dict(size=5, color=shade), text=group["feature_name"].astype(str),
                            hovertemplate="%{text}<extra>%{fullData.name}</extra>" if view in ("structure", "metadomain")
                            else "%{text}<extra></extra>",
                            visible=view == color, showlegend=view in ("structure", "metadomain"))
            owner.append(view)
    for outline, _, edge, width in outlines:
        fig.add_scatter(x=outline[0], y=outline[1], mode="lines", hoverinfo="skip", showlegend=False,
                        line=dict(color=edge, width=1.5 * width))
    if gene:
        fig.add_scatter(x=ringed["x_location"], y=ringed["y_location"], mode="markers", name=gene, hoverinfo="skip",
                        marker=dict(size=12, color="rgba(0,0,0,0)", line=dict(color=INK, width=1.5)))
    below, above = [True] * len(outlines), [True] * (len(outlines) + bool(gene))
    buttons = [dict(label=_VIEWS[view], method="update", args=[{"visible": below + [o == view for o in owner] + above}])
               for view in views]
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="right", buttons=buttons, active=views.index(color), x=0, y=1.12, xanchor="left")],
        height=520, margin=dict(l=10, r=10, t=70, b=10), plot_bgcolor="white", dragmode="pan", legend=dict(itemsizing="constant"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x")
    return fig

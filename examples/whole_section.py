import argparse
import json
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import pyarrow.dataset as ds


def section_map(run: Path, vertices: pd.DataFrame) -> pd.DataFrame:
    features = pd.read_parquet(
        run / "cell_structure_features.parquet",
        columns=["cell_id", "in_nucleus", "n_metaspots", "metaspot_share", "n_transcripts"],
        filters=[("kind", "=", "metadomain")],
    )
    side = features.groupby(["cell_id", "in_nucleus"], observed=True)
    totals = side.n_metaspots.first()
    assigned = (side.metaspot_share.sum() * totals).round()
    counts = json.loads((run / "run_manifest.json").read_text())["outputs"]["counts"]
    depth = side.n_transcripts.first().groupby(level=0).sum()
    if depth.sum() != counts["n_transcripts"] or totals.sum() != counts["n_metaspots"]:
        raise ValueError("Domain features do not cover all MetaSpots in the run")
    share = assigned.groupby(level=0).sum() / totals.groupby(level=0).sum()
    centers = vertices.groupby("cell_id")[["vertex_x", "vertex_y"]].mean()
    cells = centers.loc[share.index].assign(share=share, depth=depth)
    if len(cells) != counts["n_cells"]:
        raise ValueError("Cell count differs from the run manifest")
    print(f"{len(cells):,} cells, {assigned.sum():,.0f} assigned / {totals.sum():,} MetaSpots")
    return cells


def render(run: Path, boundaries: Path, output: Path) -> None:
    vertices = pd.read_csv(boundaries) if boundaries.suffix == ".csv" else pd.read_parquet(boundaries)
    cells = section_map(run, vertices)
    xy = cells[["vertex_x", "vertex_y"]]
    radius = 22
    grid = xy // (2 * radius)
    tiles = cells.depth.groupby([grid.vertex_x, grid.vertex_y]).agg(["sum", "size"]).reset_index()
    centers = (tiles[xy.columns] + 0.5) * (2 * radius)
    distance = (centers - xy.median()).pow(2).sum(axis=1)
    typical = tiles["size"] == tiles["size"].median()
    depth_delta = (tiles["sum"] - tiles["sum"].median()).abs()
    eligible = typical & (depth_delta <= tiles["sum"].median() * 0.05)
    if not eligible.any():
        raise ValueError("No occupied tile matches the Atera field selection criteria")
    selected = distance[eligible].idxmin()
    x, y = centers.loc[selected]
    px, py = ds.field("x_location"), ds.field("y_location")
    window = (px >= x - radius) & (px < x + radius) & (py >= y - radius) & (py < y + radius)
    points = (
        ds.dataset(run / "final_data.parquet")
        .to_table(
            columns=["cell_id", "x_location", "y_location", "meta-domain", "subcellular_annotation"],
            filter=window,
        )
        .to_pandas()
    )
    print(
        f"Tile with {tiles['size'].iloc[selected]} cell centers ({x:.3f}, {y:.3f}), {points.cell_id.nunique()} cells, {len(points):,} transcripts"
    )

    ink = "#14213D"
    fig = Figure(figsize=(15, 5.4), facecolor="white")
    fig.subplots_adjust(left=0.025, right=0.975, bottom=0.22, top=0.86, wspace=0.08)
    whole, domains, labels = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1.65, 1, 1]})
    for ax, title in zip((whole, domains, labels), ("Whole section", "MetaDomains", "Structure labels")):
        ax.set_title(title, fontsize=16, fontweight="bold", color=ink, pad=13)
        ax.set_aspect("equal")
        ax.set_axis_off()
    cmap = LinearSegmentedColormap.from_list(
        "share", ["#e4eef6", "#75d8cf", "#008d8b", "#20438c", "#361451"]
    )
    layer = whole.scatter(
        xy.vertex_x, xy.vertex_y, c=cells.share, s=1.7, linewidths=0, cmap=cmap, vmin=0, vmax=0.6
    )
    whole.invert_yaxis()
    whole.margins(0.01)
    whole.scatter(x, y, marker="o", s=190, edgecolors="white", facecolors="none", linewidths=4)
    whole.scatter(x, y, marker="o", s=190, edgecolors="#e94b2c", facecolors="none", linewidths=2)
    bar = fig.colorbar(layer, cax=fig.add_axes([0.084, 0.141, 0.288, 0.022]), orientation="horizontal")
    bar.outline.set_visible(False)
    bar.set_ticks([0, 0.2, 0.4, 0.6], labels=["0", "20%", "40%", "≥60%"])
    bar.set_label("Share of MetaSpots assigned to a domain per cell", color=ink, fontsize=10)
    points["meta-domain"] = points["meta-domain"].astype(int)
    domain_colors = {-1: "#d3dee8", 0: "#1354d8", 1: "#ef5739", 2: "#008e80"}
    label_colors = {
        "Nucleus": "#7c90a6",
        "Cytosol": "#d7dfe9",
        "ER": "#008399",
        "OMM": "#d6466d",
        "Mitochondria": "#d6466d",
        "Lamina": "#d48a00",
        "Nuclear Speckle": "#84429f",
        "Nucleolus": "#34236e",
    }
    outlines = vertices[vertices.cell_id.isin(points.cell_id.unique())]
    for ax, field, colors in [
        (domains, "meta-domain", domain_colors),
        (labels, "subcellular_annotation", label_colors),
    ]:
        handles = []
        for key, color in colors.items():
            group = points[points[field] == key]
            if group.empty:
                continue
            ax.scatter(group.x_location, group.y_location, s=1.7, color=color, linewidths=0)
            name = ("Background" if key == -1 else f"MD {key}") if field == "meta-domain" else key
            handles.append(
                Line2D([], [], marker="o", markersize=6, linestyle="none", color=color, label=name)
            )
        if not points[field].isin(colors).all():
            raise ValueError(f"Update the {field} palette for this dataset")
        for _, polygon in outlines.groupby("cell_id"):
            line = polygon[["vertex_x", "vertex_y"]].to_numpy()
            ax.plot(*np.vstack((line, line[0])).T, color=ink, lw=0.55, alpha=0.58)
        ax.plot([x - 20, x - 10], [y + 20, y + 20], color=ink, lw=2.5)
        ax.text(x - 15, y + 18.5, "10 µm", color=ink, ha="center", fontsize=10)
        ax.set(xlim=(x - radius, x + radius), ylim=(y + radius, y - radius))
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.05),
            ncol=3,
            fontsize=9,
            handletextpad=0.2,
            columnspacing=0.6,
            frameon=False,
        )
    fig.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replot the Atera whole-section gallery")
    parser.add_argument("run", type=Path)
    parser.add_argument("boundaries", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.run, args.boundaries, args.output)

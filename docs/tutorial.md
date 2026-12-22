# End-to-end tutorial

This walkthrough takes you from raw spatial coordinates on the bundled **1,000-cell Atera breast cancer dataset** (`examples/atera/`) to quality checks, single-cell visualization, and downstream integration with existing cell-type annotations or Scanpy `AnnData` objects.

!!! tip "Interactive notebook version"
    A runnable notebook covering steps 1–4 is included in the repository at [`examples/discovery.ipynb`](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/examples/discovery.ipynb) (supports a 32-cell `quick = True` CPU check or full 1,000-cell discovery).

## Step 1 — Inspect the three input tables

Verify that all three Parquet tables exist, share the same `cell_id` values, and have matching coordinate units before running the pipeline:

```python
from pathlib import Path
import pandas as pd

data_dir = Path("examples/atera")
rna = pd.read_parquet(data_dir / "spatial_transcripts.parquet")
cells = pd.read_parquet(data_dir / "cell_boundaries.parquet")
nuclei = pd.read_parquet(data_dir / "nucleus_boundaries.parquet")

print(f"Transcripts: {len(rna):,}, unique cells: {rna['cell_id'].nunique():,}")
print("Common cell IDs across all 3 tables:",
      len(set(rna.cell_id) & set(cells.cell_id) & set(nuclei.cell_id)))
rna.head()
```

## Step 2 — Run CellScoper

Run CellScoper from the repository root after [installation](start.md). It takes about 5 minutes on a 24 GB GPU:

```bash
cellscoper \
  --spatial examples/atera/spatial_transcripts.parquet \
  --cell-boundaries examples/atera/cell_boundaries.parquet \
  --nucleus-boundaries examples/atera/nucleus_boundaries.parquet \
  --out-dir sample_out
```

## Step 3 — Check QC & annotation validation

Before interpreting biological differences, confirm the run completed, review `resolution.status` and supported structures, and inspect `sample_out/figures/01–10_*.png` (summarized in `sample_out/OUTPUT_GUIDE.md`).

```python
import json
from pathlib import Path

out = Path("sample_out")
manifest = json.loads((out / "run_manifest.json").read_text())
report = json.loads((out / "evidence_annotation_report.json").read_text())

print("Run status:", manifest["status"])
print("Counts:", manifest["outputs"]["counts"])
print("Resolution:", report["resolution"])
print("Supported structures:", report["supported_structures"])
```

!!! note "What to look for in the diagnostic figures"
    - `02_metaspots.png` and `04_lens_training.png`: inspect MetaSpot sizes and held-out gain over training.
    - `06_metadomains.png`: compare domain sizes, nuclear fractions and top genes.
    - `07_annotation_validation.png`: inspect held-out enrichment and confidence intervals when available. These checks do not change the labels.

## Step 4 — Inspect MetaDomains & plot a single cell

Read `adata1.h5ad` to inspect discovered MetaDomains and their top enriched genes, then plot four matched views (RNA coordinates, MetaSpots, MetaDomains, and structure labels) for a cell selected to show domain diversity:

```python
import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd

# 1. Inspect discovered MetaDomains
spots = ad.read_h5ad(out / "adata1.h5ad", backed="r")
disc = spots.uns["metadomain_discovery"]
if len(disc.get("metadomain", [])):
    print(pd.DataFrame({
        "metadomain": disc["metadomain"],
        "side": disc["side"],
        "top_genes": [g[:60] for g in disc["top_genes"]],
    }))
spots.file.close()

# 2. Pick a cell with rich non-background MetaDomains near the 75th depth percentile
cols = ["cell_id", "x_location", "y_location", "metaspot", "meta-domain", "subcellular_annotation"]
df = pd.read_parquet(out / "final_data.parquet", columns=cols)
df["meta-domain"] = df["meta-domain"].astype(int)

depth = df.groupby("cell_id", observed=True).size()
div = df.loc[df["meta-domain"] >= 0].groupby("cell_id", observed=True)["meta-domain"].nunique()
rank = pd.DataFrame({"domains": div.reindex(depth.index, fill_value=0),
                     "dist": (depth - depth.quantile(0.75)).abs()})
cid = rank.reset_index().sort_values(["domains", "dist", "cell_id"], ascending=[False, True, True]).iloc[0].cell_id
pts = df.loc[df.cell_id == cid]

# 3. Plot the 4 views
ink = "#14213D"
md_colors = ["#1BAF7A", "#E34948", "#EDA100", "#6250D6", "#008300", "#E87BA4"]
dom_colors = {f"MD{k}": md_colors[k % len(md_colors)] for k in sorted(set(pts["meta-domain"]) - {-1})}
dom_colors["Background"] = "#DCDBD6"
domains = pts["meta-domain"].map(lambda k: f"MD{k}" if k >= 0 else "Background")
# Add a color here for each structure of a custom reference
lab_colors = {"ER": "#EB6834", "Mitochondria": "#2A78D6", "Nuclear Speckle": "#6250D6", "Lamina": "#008300",
              "Nucleolus": "#E87BA4", "Nucleus": "#A19F99", "Cytosol": "#DCDBD6"}

fig, axes = plt.subplots(1, 4, figsize=(13, 4), facecolor="white")
views = [
    ("RNA positions", ink),
    ("MetaSpots", plt.get_cmap("tab20")(pd.factorize(pts.metaspot)[0] % 20)),
    ("MetaDomains", domains.map(dom_colors)),
    ("Structure labels", pts.subcellular_annotation.astype(str).map(lab_colors)),
]
for ax, (title, c) in zip(axes, views):
    ax.scatter(pts.x_location, pts.y_location, color=c, s=3, linewidths=0)
    for bnd, ls in [(cells, "-"), (nuclei, ":")]:
        v = bnd.loc[bnd.cell_id == cid, ["vertex_x", "vertex_y"]]
        ax.plot(*pd.concat([v, v.iloc[:1]]).to_numpy().T, ls=ls, color=ink, lw=1.2)
    ax.set(title=title, aspect="equal")
    ax.invert_yaxis()
    ax.set_axis_off()
for ax, colors, shown in [(axes[2], dom_colors, domains), (axes[3], lab_colors, pts.subcellular_annotation)]:
    for name in [k for k in colors if k in set(shown)]:
        ax.scatter([], [], color=colors[name], s=24, label=name)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2, frameon=False, fontsize=9)
plt.tight_layout()
plt.show()
```

![One cell shown as RNA positions, MetaSpots, MetaDomains and structure labels](example-cell.png)

The plot for the bundled example. Solid lines trace the cell and dotted lines the nucleus. Gray transcripts in the third panel belong to no MetaDomain. In the fourth panel, `Nucleus` and `Cytosol` mark transcripts without a structure label. Training on different hardware can change individual labels slightly.

## Step 5 — Combine with existing cell types & downstream analyses

Once you have cell-type labels or spatial niches from Scanpy / Seurat (indexed by the same `cell_id`), combine them with CellScoper outputs in three ways:

### 5a. Add per-cell structure features to a Scanpy `AnnData`

Keep the [supported structures](outputs.md#which-labels-have-support), pivot `cell_structure_features.parquet` into a `cell × structure` table and attach it directly to `adata_cells.obs` for UMAP coloring or statistical testing:

```python
features = pd.read_parquet(out / "cell_structure_features.parquet")
struct_tbl = features.loc[features["feature"].isin(report["supported_structures"])]
share_matrix = struct_tbl.pivot_table(
    index="cell_id", columns="feature", values="layer_transcript_share", aggfunc="mean"
).add_prefix("share__")

# Merge into your existing cell-level AnnData (cell_id matches adata_cells.obs_names)
adata_cells.obs = adata_cells.obs.join(share_matrix, how="left")
```

For MetaDomains, select `kind == "metadomain"` and use `transcript_share`. Pivot on both `feature` and `in_nucleus` to keep the two cell sides separate.

### 5b. Compare spatial arrangement across cell types { #pooled-concentration }

Both `transcript_share` and `layer_transcript_share` can vary with transcript depth and `reference_coverage`. When comparing cell types or conditions:

1. Check `reference_coverage` per cell type before comparing amounts, and compare shares at matched transcript depth.
2. Use `pooled_concentration` (`sum(pair_obs) / sum(pair_exp)`) to compare spatial clustering of a structure; the ratio has no depth bias in expectation:

```python
from cellscoper.cell_features import pooled_concentration

# cell_types: pandas Series mapping cell_id -> cell type label
group_conc = pooled_concentration(features, cell_types, min_cells=20)
print(group_conc.loc[group_conc["feature"].isin(report["supported_structures"]),
                     ["group", "feature", "cells", "transcript_share", "concentration"]])
```

### 5c. Track single-gene relocalization across conditions

Check how an individual gene shifts between compartments (e.g., ER vs. Cytosol or Nucleus) across cell types or treatment conditions using `gene_structure_composition`:

```python
from cellscoper.cell_features import gene_structure_composition

# Group-resolved subcellular localization per gene and cell side
comp = gene_structure_composition(
    pd.read_parquet(out / "final_data.parquet"),
    groups=cell_types,
)
print(comp.loc[comp["feature_name"] == "MY_GENE"].sort_values(["group", "in_nucleus", "fraction"], ascending=False))
```

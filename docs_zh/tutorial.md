# 端到端分析实战

本教程以仓库自带的 **1,000 细胞 Atera 乳腺癌示例数据**（`examples/atera/`）为例，从原始空间坐标一路走到质控检验、单细胞四视图展示，并演示如何把结果整合回你已有的细胞类型注释或 Scanpy `AnnData` 分析中。

!!! tip "交互式 Notebook 版本"
    仓库自带可运行 Notebook [`examples/discovery.ipynb`](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/examples/discovery.ipynb)（覆盖第 1–4 步，支持设置 `quick = True` 在 32 个细胞上用 CPU 验证安装）。

## 第 1 步：检查三张输入表

运行流水线前，先核对三张 Parquet 文件的细胞数以及 `cell_id` 交集是否一致：

```python
from pathlib import Path
import pandas as pd

data_dir = Path("examples/atera")
rna = pd.read_parquet(data_dir / "spatial_transcripts.parquet")
cells = pd.read_parquet(data_dir / "cell_boundaries.parquet")
nuclei = pd.read_parquet(data_dir / "nucleus_boundaries.parquet")

print(f"转录本总数: {len(rna):,}, 转录本表细胞数: {rna['cell_id'].nunique():,}")
print("三张表共同包含的细胞数:",
      len(set(rna.cell_id) & set(cells.cell_id) & set(nuclei.cell_id)))
rna.head()
```

## 第 2 步：运行 CellScoper

[安装完成](start.md)后，在仓库根目录执行以下命令，使用 24 GB 显存的 GPU 约需 5 分钟：

```bash
cellscoper \
  --spatial examples/atera/spatial_transcripts.parquet \
  --cell-boundaries examples/atera/cell_boundaries.parquet \
  --nucleus-boundaries examples/atera/nucleus_boundaries.parquet \
  --out-dir sample_out
```

## 第 3 步：核对质控与参考验证报告

在解释生物学差异之前，先确认运行状态为 `completed`，检查 `resolution.status` 与证据表支持的结构列表，并查看 `sample_out/figures/01–10_*.png`（详见 `sample_out/OUTPUT_GUIDE.md`）：

```python
import json
from pathlib import Path

out = Path("sample_out")
manifest = json.loads((out / "run_manifest.json").read_text())
report = json.loads((out / "evidence_annotation_report.json").read_text())

print("运行状态:", manifest["status"])
print("统计汇总:", manifest["outputs"]["counts"])
print("核质分辨率检验:", report["resolution"])
print("证据表支持的结构:", report["supported_structures"])
```

!!! note "诊断图重点看这几张"
    - `02_metaspots.png` 和 `04_lens_training.png` 展示 MetaSpot 大小和训练期间的留出预测收益。
    - `06_metadomains.png` 展示各域的大小、核内占比和排名靠前的基因。
    - `07_annotation_validation.png` 提供留出验证结果时，请查看富集倍数和置信区间。验证结果不会改变标签。

## 第 4 步：查看 MetaDomains 并绘制单细胞四联图

读取 `adata1.h5ad` 查看无监督发现的 MetaDomains 及其富集 Top 基因，并用 `final_data.parquet` 画出所选细胞的四视图（RNA 坐标 → MetaSpots → MetaDomains → 结构注释）：

```python
import anndata as ad
import matplotlib.pyplot as plt
import pandas as pd

# 1. 查看发现的 MetaDomains 与 Top 基因
spots = ad.read_h5ad(out / "adata1.h5ad", backed="r")
disc = spots.uns["metadomain_discovery"]
if len(disc.get("metadomain", [])):
    print(pd.DataFrame({
        "metadomain": disc["metadomain"],
        "side": disc["side"],
        "top_genes": [g[:60] for g in disc["top_genes"]],
    }))
spots.file.close()

# 2. 挑一个深度在 75 分位附近、且包含多个非背景 MetaDomain 的细胞
cols = ["cell_id", "x_location", "y_location", "metaspot", "meta-domain", "subcellular_annotation"]
df = pd.read_parquet(out / "final_data.parquet", columns=cols)
df["meta-domain"] = df["meta-domain"].astype(int)

depth = df.groupby("cell_id", observed=True).size()
div = df.loc[df["meta-domain"] >= 0].groupby("cell_id", observed=True)["meta-domain"].nunique()
rank = pd.DataFrame({"domains": div.reindex(depth.index, fill_value=0),
                     "dist": (depth - depth.quantile(0.75)).abs()})
cid = rank.reset_index().sort_values(["domains", "dist", "cell_id"], ascending=[False, True, True]).iloc[0].cell_id
pts = df.loc[df.cell_id == cid]

# 3. 绘制四联视图
ink = "#14213D"
md_colors = ["#1BAF7A", "#E34948", "#EDA100", "#6250D6", "#008300", "#E87BA4"]
dom_colors = {f"MD{k}": md_colors[k % len(md_colors)] for k in sorted(set(pts["meta-domain"]) - {-1})}
dom_colors["Background"] = "#DCDBD6"
domains = pts["meta-domain"].map(lambda k: f"MD{k}" if k >= 0 else "Background")
# 使用自定义参考时，请为新增结构补上颜色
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

![同一个细胞的 RNA 坐标、MetaSpot、MetaDomain 和结构标签](example-cell.png)

内置示例的绘图结果。实线为细胞边界，虚线为细胞核边界。第三幅图中的灰色转录本不属于任何 MetaDomain；第四幅图中的 `Nucleus` 和 `Cytosol` 表示没有结构标签的转录本。训练硬件不同时，个别标签可能略有差异。

## 第 5 步：与你已有的细胞类型 / Scanpy 分析结合

拿到前面基于表达谱聚出来的细胞类型、肿瘤/微环境生态位或处理分组（以相同的 `cell_id` 为索引）后，可以通过以下三种方式与 CellScoper 结果结合做下游分析：

### 5a. 将单细胞结构份额合并进 Scanpy `AnnData`

只保留[通过检验的结构](outputs.md#which-labels-have-support)，把 `cell_structure_features.parquet` 透视成 `细胞 × 结构` 矩阵，直接拼接到你现有的单细胞 `adata_cells.obs` 上，用来在 UMAP 上着色或做群间差异检验：

```python
features = pd.read_parquet(out / "cell_structure_features.parquet")
struct_tbl = features.loc[features["feature"].isin(report["supported_structures"])]
share_matrix = struct_tbl.pivot_table(
    index="cell_id", columns="feature", values="layer_transcript_share", aggfunc="mean"
).add_prefix("share__")

# 合并到你已有的细胞级 AnnData（要求 cell_id 与 adata_cells.obs_names 一致）
adata_cells.obs = adata_cells.obs.join(share_matrix, how="left")
```

若要分析 MetaDomain，请筛选 `kind == "metadomain"`，使用 `transcript_share`，并按 `feature` 和 `in_nucleus` 两列展开，分别保留核内和核外的份额。

### 5b. 跨细胞类型 / 条件比较空间聚集度 { #pooled-concentration }

`transcript_share` / `layer_transcript_share` 会随转录本深度和 `reference_coverage` 变化。做跨细胞类型或处理组比较时：

1. 先核对各细胞类型的 `reference_coverage`，并在匹配转录本深度下对比份额；
2. 用 `pooled_concentration`（按组汇总 `sum(pair_obs) / sum(pair_exp)`）比较结构在细胞内的空间聚集程度（该比值期望上不受深度影响）：

```python
from cellscoper.cell_features import pooled_concentration

# cell_types: 以 cell_id 为索引、细胞类型为值的 pandas Series
group_conc = pooled_concentration(features, cell_types, min_cells=20)
print(group_conc.loc[group_conc["feature"].isin(report["supported_structures"]),
                     ["group", "feature", "cells", "transcript_share", "concentration"]])
```

### 5c. 追踪单个基因在不同细胞类型中的亚细胞定位迁移

用 `gene_structure_composition` 按细胞分组统计某个基因落在 ER、Mitochondria、Cytosol 或核内各结构中的比例变化：

```python
from cellscoper.cell_features import gene_structure_composition

comp = gene_structure_composition(
    pd.read_parquet(out / "final_data.parquet"),
    groups=cell_types,
)
print(comp.loc[comp["feature_name"] == "MY_GENE"]
          .sort_values(["group", "in_nucleus", "fraction"], ascending=False))
```

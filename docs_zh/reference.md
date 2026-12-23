# 命令与函数

## `cellscoper` 命令 { #command }

```bash
cellscoper \
  --spatial transcripts.parquet \
  --cell-boundaries cell_boundaries.parquet \
  --nucleus-boundaries nucleus_boundaries.parquet \
  --out-dir sample_out
```

| 选项 | 含义 |
| --- | --- |
| `--spatial` | 转录本表，CSV 或 Parquet。必填，见[输入表格式](inputs.md)。 |
| `--cell-boundaries` | 细胞轮廓。必填。 |
| `--nucleus-boundaries` | 细胞核轮廓。必填。 |
| `--out-dir` | 结果文件夹，每个样本用一个。必填。 |
| `--config` | YAML 文件，只写需要改动的[参数](configuration.md)。 |
| `--no-resume` | 从头开始，不接着同一文件夹里的上次运行。 |
| `--resume-from` | 从指定阶段重跑：`load_inputs`、`preprocess`、`build_anndata`、`annotate` 或 `write_outputs`。 |
| `--dry-run-diff` | 只显示下次运行会从哪个阶段开始，不实际运行。 |
| `--no-save-intermediate` | 不保存续跑用的检查点。 |
| `--no-show-sample` | 不打印每张输入表的前几行。 |
| `--internal-progress` | 打印各阶段内部的步骤和耗时。 |
| `--version`、`--help` | 显示版本号或选项列表。 |

在 notebook 里运行时，在命令前加 `!`。阶段相关选项的说明见[断点续跑](running.md#resume-a-run)。

## `read_structures` { #read-structures }

```python
from cellscoper import read_structures

structures = read_structures("sample_out", min_transcripts=50)
```

返回一个 AnnData：细胞 × 得到支持的结构。每个数值表示在该结构所在的一侧（核内或核外），细胞的 RNA 有多大比例位于这个结构。

| 参数 | 含义 |
| --- | --- |
| `out_dir` | 已完成且开启了注释的运行结果文件夹。 |
| `min_transcripts` | 细胞在该侧的转录本少于这个数时，结果为缺失值（`NaN`）。默认 `50`。 |

| 返回内容 | 说明 |
| --- | --- |
| `obs` | 每个细胞的 `n_transcripts`、`n_nucleus` 和 `n_cytoplasm`。 |
| `var` | `side`、`studies_passed`、`held_out_enrichment` 及其区间 `ci_low` 和 `ci_high`，以及 `held_out_passed`。 |
| `layers` | 该结构所在一侧的 `n_transcripts` 和 `reference_coverage`。 |
| `uns["not_supported"]` | 数据不支持的结构，它们没有对应的列。 |

用法示例见[从 Xenium 文件夹到结果](xenium.ipynb)。

## `plot_cell` { #plot-cell }

```python
from cellscoper import plot_cell

cell = structures.obs_names[0]
plot_cell("sample_out", cell)  # 按结构着色
plot_cell("sample_out", cell, gene="FOXA1")  # 圈出该细胞中的一个基因
plot_cell("sample_out", cell, interactive=True)  # Plotly
```

画出一个细胞的全部转录本，以及细胞轮廓（实线）和细胞核轮廓（虚线）。返回 Matplotlib 坐标轴；`interactive=True` 时返回 Plotly 图。

| 参数 | 含义 |
| --- | --- |
| `out_dir`、`cell_id` | 已完成的运行结果文件夹，以及要画的细胞。 |
| `color` | `"structure"`（默认）、`"metadomain"`、`"metaspot"` 或 `"rna"`。 |
| `gene` | 要圈出其分子的基因，该细胞中必须有它。 |
| `ax`、`size` | 画在哪个 Matplotlib 坐标轴上，以及点的大小（默认 `3`）。 |
| `interactive` | 设为 `True` 得到可缩放的图，每种着色方式一个按钮。需要安装 `plotly`。 |
| `cell_boundaries`、`nucleus_boundaries` | 运行后移动过轮廓文件时，在这里给出新路径。 |

用法示例见[看看一个细胞的内部](tutorial.ipynb)。

## 按细胞分组的函数 { #groups }

两个函数都在 `cellscoper.cell_features` 中。`groups` 是一个 pandas Series，给出每个细胞编号所属的组，例如 `adata.obs["cell_type"]`。

| 函数 | 输入 | 结果 |
| --- | --- | --- |
| `pooled_concentration(table, groups, min_cells=20)` | `cell_structure_features.parquet` | 每组细胞中，各结构的基因彼此靠近的程度。细胞数少于 `min_cells` 的组不输出。[示例](outputs.md#pooled-concentration) |
| `gene_structure_composition(points, groups=...)` | `final_data.parquet` | 每个基因在每组细胞中、核内外两侧，带有各标签的转录本比例。[示例](single-cell.ipynb) |

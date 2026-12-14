# 结果解读

运行完成后，先打开输出目录下的 `sample_out/OUTPUT_GUIDE.md` 查看本次运行的汇总数字与诊断图索引。

## 发现了哪些 MetaDomains？

统计各 MetaDomain 包含的 MetaSpot 数量并检查标注支持状态（在 `sample_out` 所在上一级目录运行）：

```python
import anndata as ad

spots = ad.read_h5ad("sample_out/adata1.h5ad", backed="r")
print(spots.obs["meta-domain"].value_counts())
print(spots.obs["subcellular_annotation_support"].value_counts())
spots.file.close()
```

计数时请排除背景 `-1`（部分汇总对象会保留 `-1` 这一行）。如果所有 MetaSpot 都是 `-1`，说明该样本中没有检测到通过双半重复性检验的非背景结构域。MetaDomain 编号仅在单次运行内有效，跨样本比对时请对比其解码器基因谱与空间分布模式。

## 哪些结构注释得到了参考支持？ { #which-labels-have-support }

打开 `evidence_annotation_report.json`，在解读 `resolution.passed` 之前请先检查 `resolution.determinable` 与 `resolution.status`（`pass`、`fail` 或 `indeterminate`），并查看 `label_rule` 和 `supported_structures`。

!!! note "如何理解结构注释标签"
    在默认的 `evidence_table`（以及 `lens_count`）规则下，`subcellular_annotation`、`subcellular_annotation_validated` 与 `subcellular_annotation_exploratory` 三列结果一致；同时每个结构还会输出可重叠的独立布尔图层 `subcellular_label__<structure>`。只有 `axis` 规则会给出不同的严格/宽松过滤列。未归入已知结构的区域标注为分割兜底标签 `Nucleus` 或 `Cytosol`——结构标签表示该局部区域富集相应结构的参考 RNA，并非物理测量得到的细胞器膜边界。

## 每个细胞里各结构占多少 RNA？

在 `cell_structure_features.parquet` 中，`transcript_share` 表示该细胞侧被分配给某结构的转录本比例（用于跨细胞对比时请控制 RNA 测序深度一致）；`concentration` 则衡量空间成对共定位紧密度，无深度偏差。详见 [特征定义说明](configuration.md#cell-x-structure-table)。

```python
import pandas as pd

features = pd.read_parquet("sample_out/cell_structure_features.parquet")
print(
    features.groupby(["kind", "feature", "in_nucleus"])["transcript_share"]
    .mean()
    .round(3)
)
```

## 输出文件索引

| 文件 | 粒度 | 主要内容 |
| --- | --- | --- |
| `adata1.h5ad` | MetaSpot | 结构注释、`meta-domain`（`-1` 为背景）、`X_gene_embedding`、`X_lens` 及 `uns["metadomain_discovery"]`。 |
| `adata2.h5ad` | MetaDomain | M6 汇聚的各结构域计数与几何特征汇总（`-1` 为背景行）。 |
| `final_data.csv` / `.parquet` | 转录本 | 每条转录本坐标对应的 `metaspot_in_cell`、`metaspot`、`meta-domain` 与全部注释列。 |
| `cell_structure_features.parquet` | 细胞 × 特征 | 按细胞侧统计 `metaspot_share`、`transcript_share`、`layer_*_share`、`concentration` 与 `reference_coverage`。 |
| `gene_structure_composition.parquet` | 基因 × 细胞侧 | 每个基因在核内外落入各个最终结构标签的转录本数和占比。 |
| `evidence_annotation_report.json` | 结构 | `resolution`、`label_rule`、`supported_structures`、各结构阈值与留出基因检验结果。 |
| `OUTPUT_GUIDE.md` | 运行索引 | 自动生成的运行摘要、统计数字与诊断图说明。 |
| `figures/01–10_*.png` | 诊断图 | 分步质控图（溢出过滤、MetaSpots、GE、LENS 训练与信号、MetaDomains、验证、深度偏差、示例细胞、LENS RGB）。 |
| `effective_params.yaml` / `params_used.yaml` / `run_manifest.json` | 溯源记录 | 实际生效配置以及输入数据、参考基因表和代码的哈希记录。 |

### `adata1.h5ad` 关键字段

- **`obs`**：`subcellular_annotation`（单标签结果，未命中结构则为 `Nucleus`/`Cytosol`）、`subcellular_label__<structure>`（`evidence_table` 下的结构独立布尔层）、`subcellular_annotation_support`（`segmentation` / `validated` / `unvalidated`）、`subcellular_annotation_validated`、`subcellular_annotation_exploratory`、`subcellular_annotation_placed`（每结构在单细胞内得分最高的一块，仅作展示）、`subcellular_annotation_domain`、各结构连续分数与 q 值 `subcellular_score__*` / `subcellular_q__*`，以及 `meta-domain` / `meta-domain_score`。
- **`obsm`**：`X_gene_embedding` 与 `X_lens`（若设置 `io.drop_embeddings: true` 则仅保留 `X_lens`）。
- **`uns["metadomain_discovery"]`**：各 MetaDomain 所在细胞侧、核内占比、解码器基因谱、Top 基因及跨核边界标记。
- **中间诊断文件**：`intermediate_results/module5_lens_training.csv` 记录 LENS 训练曲线；`intermediate_results/module3_metaspots_per_cell_hist.png` 展示分割后每细胞 MetaSpot 数量分布。若样本中缺乏足够参考基因，部分诊断图会跳过生成。

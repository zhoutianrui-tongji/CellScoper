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

计数时请排除背景 `-1`。v1.0.0 的汇总数字包含背景行，读取旧结果时请直接核对编号。如果所有 MetaSpot 都是 `-1`，说明该样本中没有检测到通过双半重复性检验的非背景结构域。MetaDomain 编号仅在单次运行内有效，跨样本比对时请对比其解码器基因谱与空间分布模式。

![各 MetaDomain 的大小与富集基因，以及真实细胞和基因打乱细胞中超过阈值的 MetaSpot 比例](example-metadomains.png)

[1,000 细胞示例](tutorial.ipynb)输出的 `figures/06_metadomains.png`。(a) 三个 MetaDomain 的大小、核内占比和富集最强的基因；(b) 每个 MetaDomain 在真实细胞中的比例都远高于基因打乱后的细胞。

## 哪些结构注释得到了参考支持？ { #which-labels-have-support }

打开 `evidence_annotation_report.json`，在解读 `resolution.passed` 之前请先检查 `resolution.determinable` 与 `resolution.status`（`pass`、`fail` 或 `indeterminate`）。`fail` 时只保留分割标签。`indeterminate` 表示无法判断分辨率，程序仍会继续注释。请结合独立的留出验证结果解读 `supported_structures`。

![各结构的留出标志基因富集、最终标签比例与逐项研究检验](example-validation.png)

同一次运行输出的 `figures/07_annotation_validation.png`。(a) 留出标志基因的 RNA 在标注区域相对其余区域的倍数，大于 1 表示富集；(b) 带有各最终标签的 MetaSpot 比例；(c) 每个点代表一项研究，至少两项研究落在竖线右侧的结构才会被标注。Lamina、Nuclear Speckle、ER 和 Mitochondria 通过检验；Nucleolus 和 Nuclear Pore 未通过，因此没有标注。

!!! note "如何理解结构注释标签"
    `subcellular_annotation` 每个 MetaSpot 只保留一个标签；每个结构还会输出独立布尔图层 `subcellular_label__<structure>`，图层之间可以重叠（见 [注释规则](annotation.md#label-rule)）。未归入已知结构的区域标注为分割兜底标签 `Nucleus` 或 `Cytosol`——结构标签表示该局部区域富集相应结构的参考 RNA，并非物理测量得到的细胞器膜边界。

    所有结构标签的 `subcellular_annotation_support` 都是 `validated`，表示该结构通过了图 (c) 的逐项研究检验。图 (a) 的留出基因检验是另一项检查，不会去掉标签。如果某个已标注结构在图 (a) 中的区间触及或低于 1，请把它的标签当作初步结果。

## 每个细胞里各结构占多少 RNA？

在 `cell_structure_features.parquet` 中，`transcript_share` 表示该细胞侧被分配给某结构的转录本比例。比较某个结构的含量时，请使用按该结构独立图层统计的 `layer_transcript_share`，并在转录本深度相近的细胞之间比较。

!!! warning "比例为 0 可能表示“未通过检验”"
    不在 `supported_structures` 中的结构仍会出现在表里，且所有细胞的比例都是 0。这表示数据不足以支持标注该结构，不能说明细胞里没有它。1,000 细胞示例中的 Nucleolus 和 Nuclear Pore 就是这种情况。`read_structures` 会自动去掉它们。

```python
from cellscoper import read_structures  # CellScoper 1.3.0 或更高版本

structures = read_structures("sample_out")  # AnnData：细胞 × 得到支持的结构
print(structures.var)                        # 每个结构的证据
print(structures.to_df().median().round(3))  # 每个细胞的典型占比
```

如果细胞在该结构所在的一侧少于 50 条转录本，数量不足以测量，值会记为缺失。[在真实数据上的用法](xenium.ipynb)。

### 细胞 × 结构表的各列含义 { #cell-structure-columns }

`cell_structure_features.parquet` 的每一行对应一个细胞的一侧和一个特征。

| 列名 | 含义 | 何时使用 |
| --- | --- | --- |
| `cell_id`、`in_nucleus` | 细胞及其所在侧（`True` 为核内，`False` 为胞质）。 | 与你的细胞信息表合并。 |
| `kind`、`feature` | `structure` 或 `metadomain`，以及名称（`ER`、`MD0` 等）。 | 筛选行。 |
| `n_transcripts`、`n_metaspots` | 该细胞侧的转录本数和 MetaSpot 数。 | 按 RNA 深度匹配细胞。 |
| `layer_transcript_share`、`layer_metaspot_share` | 该细胞侧落在该结构独立图层中的转录本或 MetaSpot 比例。图层可以重叠，各结构相加可能超过 1。MetaDomain 行为空。 | 比较某个结构的含量。 |
| `transcript_share`、`metaspot_share` | 按唯一的最终标签或 MetaDomain 统计的同类比例。 | 比较 MetaDomain 的含量，或查看每个 MetaSpot 只计一次的组成。 |
| `concentration` | 该特征的基因彼此靠近的程度，即 `pair_obs / pair_exp`。1 表示与细胞侧内打乱基因后相同，大于 1 表示聚集。转录本少于 20 条的细胞侧为空。 | 用 [`pooled_concentration`](#pooled-concentration) 比较细胞群体的空间聚集程度；单个细胞的值噪声较大。 |
| `pairs`、`pair_obs`、`pair_exp` | 相邻转录本对的数量、不同基因配对的加权和，以及打乱基因后的期望值。 | 合并多个细胞：`sum(pair_obs) / sum(pair_exp)`。 |
| `reference_coverage` | 该细胞侧转录本中来自[参考证据表](annotation.md#reference)基因的比例。 | 比较细胞类型前先查看；覆盖率低时结构含量会被低估。 |

`concentration` 由基因权重计算，未通过检验的结构也有数值，请同样先行排除。

单个细胞的 `concentration` 噪声较大，请按分组合并计算：
{: #pooled-concentration }

```python
import pandas as pd
from cellscoper.cell_features import pooled_concentration

features = pd.read_parquet("sample_out/cell_structure_features.parquet")
cell_types = adata.obs["cell_type"]  # 你的分组，索引为细胞 ID
pooled = pooled_concentration(features, cell_types)
```

## 输出文件索引

| 文件 | 粒度 | 主要内容 |
| --- | --- | --- |
| `adata1.h5ad` | MetaSpot | 结构注释、`meta-domain`（`-1` 为背景）、`X_gene_embedding`、`X_lens` 及 `uns["metadomain_discovery"]`。 |
| `adata2.h5ad` | MetaDomain | M6 汇聚的各结构域计数与几何特征汇总（`-1` 为背景行）。 |
| `final_data.parquet`（分片运行为 `final_data_dataset/`） | 转录本 | 每条转录本坐标对应的 `metaspot_in_cell`、`metaspot`、`meta-domain` 与全部注释列。 |
| `cell_structure_features.parquet` | 细胞 × 特征 | 按细胞侧统计 `metaspot_share`、`transcript_share`、`layer_*_share`、`concentration` 与 `reference_coverage`。 |
| `gene_structure_composition.parquet` | 基因 × 细胞侧 | 每个基因在核内外落入各个最终结构标签的转录本数和占比。 |
| `evidence_annotation_report.json` | 结构 | `resolution`、`supported_structures`、各结构阈值与留出基因检验结果。 |
| `OUTPUT_GUIDE.md` | 运行索引 | 自动生成的运行摘要、统计数字与诊断图说明。 |
| `figures/01–10_*.png` | 诊断图 | 分步质控图（溢出过滤、MetaSpots、GE、LENS 训练与信号、MetaDomains、验证、深度偏差、示例细胞、LENS RGB）。 |
| `effective_params.yaml` / `params_used.yaml` / `run_manifest.json` | 溯源记录 | 实际生效配置以及输入数据、参考基因表和代码的哈希记录。 |

### `adata1.h5ad` 关键字段

- **`obs`**：`subcellular_annotation`（单标签结果，未命中结构则为 `Nucleus`/`Cytosol`）、`subcellular_label__<structure>`（各结构独立布尔层）、`subcellular_annotation_support`（`segmentation` / `validated`）、`subcellular_annotation_domain`（每个 MetaDomain 细胞侧最常见的最终标签）、各结构连续分数与 q 值 `subcellular_score__*` / `subcellular_q__*`，以及 `meta-domain` / `meta-domain_score`。
- **`obsm`**：`X_gene_embedding` 与 `X_lens`（分片运行仅保留 `X_lens`）。
- **`uns["metadomain_discovery"]`**：各 MetaDomain 所在细胞侧、核内占比、解码器基因谱、Top 基因及跨核边界标记。
- **中间诊断文件**：`intermediate_results/module5_lens_training.csv` 记录 LENS 训练曲线；`intermediate_results/module3_metaspots_per_cell_hist.png` 展示分割后每细胞 MetaSpot 数量分布。若样本中缺乏足够参考基因，部分诊断图会跳过生成。

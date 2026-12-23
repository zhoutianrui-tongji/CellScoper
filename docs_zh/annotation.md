# 结构注释

CellScoper 只在数据支持时才标注某个结构：先用已发表 RNA 定位研究的标志基因在你的数据上检验，通过检验的结构再标到信号最强的 MetaSpot 上。文中提到的设置见[参数配置](configuration.md#annotation)。

## 注释规则 { #label-rule }

1. **数据里能检测到这个结构吗？** 把每项已发表研究的标志基因放到你的数据中，与表达量相近的随机基因比较。至少两项研究支持，且测到至少 50 个该结构的独有基因，才会标注该结构；因此几百个基因的面板可能只输出 `Nucleus`/`Cytosol`。
2. **它在哪里？** 按 RNA 与该结构的吻合程度给每个 MetaSpot 打分，并用基因打乱的细胞判断哪些分数可能只是偶然。
3. **每个细胞里有多少？** 该结构标志基因在细胞 RNA 中的占比决定标注多少区域，从得分最高的 MetaSpot 开始标。

每个结构都有一个独立图层 `subcellular_label__<structure>`，图层之间可以重叠。`subcellular_annotation` 为每个 MetaSpot 只保留一个标签；没有归入任何结构的 MetaSpot 标为 `Nucleus` 或 `Cytosol`。

??? note "阈值与计算方法"
    注释（`cellscoper/evidence_table.py`）基于内置的 20 项实验 RNA 定位证据表（`src/rna_localization_evidence.tsv`）：

    - **逐项研究 LENS 门控**：结构的每项研究若在面板上有至少 20 个基因，就在 LENS 解码器中单独与表达量匹配的随机基因集比较（z 阈值 3，按研究数做 Bonferroni 校正）；至少两项研究通过的结构才予以标注。核内结构剔除带有 ER 或线粒体证据的基因。
    - **独有基因数**：一个结构还需要测到至少 50 个独有基因，即不带同侧其他结构证据的基因。门控会计入共有基因，结构轴则不会；独有基因太少时，标签可能落在该结构 RNA 反而偏少的区域。程序会用警告列出未标注的结构，基因数见 `evidence_annotation_report.json` 中的 `evidence_table.structures.<structure>.axis_genes`。
    - **结构轴**：每侧只用不带该侧其他结构证据的基因，使 ER 与线粒体轴保持区分。方向为标志基因平均向量减去全体基因平均向量（GE 与 LENS 解码器中各算一次），在 `evidence_axis_smooth_transcripts`（`50`）个转录本尺度平滑。侧内打乱基因身份得到 `subcellular_q__*`，即该得分处假标签的估计比例。
    - **定量与定位**：每个结构先取 `q <= evidence_axis_q`（`0.2`）的 MetaSpot。转录本 ≥ 50 的细胞侧再计算结构信号——该结构标志基因在参考基因转录本中的占比，转录本少的细胞向全数据集占比收缩——并按分位数插值映射到检出标志基因的细胞上（无标志基因则为零）。细胞内按结构得分从高到低标注 MetaSpot，直到达到该细胞的份额。
    - **图层与 `subcellular_annotation`**：每个结构有一个布尔图层 `subcellular_label__<structure>`，图层之间可以重叠。`subcellular_annotation` 每个 MetaSpot 只保留一个标签（取最小 `q`，平手优先 ER），否则为 `Nucleus`/`Cytosol`。

## 留出验证 { #held-out-validation }

程序轮流留出一部分标志基因，在不使用它们的情况下标注，再检查它们的 RNA 是否富集在标注区域。这项检查不改变标签。如果数据分不清细胞核与细胞质，则只报告 `Nucleus` 和 `Cytosol`。结果的读法见[结果解读](outputs.md#which-labels-have-support)。

??? note "验证参数"
    五折留出验证（`evidence_validation_folds`: `5`，`evidence_bootstrap`: `2000`，`evidence_axis_validation_cells`: `3000`，`evidence_min_gene_transcripts`: `50`）评估独立标志基因的富集度，不改动标签。`evidence_max_cells`（`10000`）限制用于设定阈值的细胞数；`evidence_seed`（`0`）。`evidence_min_resolution`（`0.7`）检验核质跨半分类准确率（`resolution.status`：`pass`、`fail`，转录本足够参与检验的基因或细胞少于 30 个时为 `indeterminate`），低于阈值时只报告 `Nucleus`/`Cytosol`（详见 [结果解读中的验证说明](outputs.md#which-labels-have-support)）。

## 参考证据库 { #reference }

证据表每行对应一个基因、结构、研究和实验（20 项研究、12,117 个基因）；`annotation.evidence_table_file` 可替换该表（使用制表符分隔，需含 `gene`、`structure`、`study`、`percentile` 列）。

| 结构 | 研究（实验方法） |
| --- | --- |
| ER | Fazal 2019 (APEX-seq), Kaewsapsak 2017 (APEX-RIP), Li 2022 (MERR APEX-seq), Xia 2019 (MERFISH), Wang 2019 (CAP-seq), Hou 2026 (PhotoPL), Luo 2025 (LOCL-TL), Horste 2023 (rough ER sorting) |
| Mitochondria | Fazal 2019 (APEX-seq), Sharma 2026 (APEX-seq), Wang 2019 (CAP-seq), Villanueva 2024 (sLoRNA), Hou 2026 (PhotoPL), Kaewsapsak 2017 (APEX-RIP, matrix), CAT-seq 2025, Luo 2025 (LOCL-TL), Qin 2021 (SYNJ2BP RIP-seq) |
| Nuclear Speckle | Barutcu 2022 (APEX2-seq), Khyzha 2025 (RT&Tag), McIntyre 2025 (SON APEX-seq), Wu 2024 (ARTR-seq) |
| Lamina | Fazal 2019 (APEX-seq), Barutcu 2022 (APEX2-seq), Li 2022 (APEX-seq), Tran 2021 (APEX-RIP), Knutson 2025 (μMap-seq) |
| Nucleolus | Fazal 2019 (APEX-seq), Engel 2022 (Halo-seq), Knutson 2025 (μMap-seq), Barutcu 2022 (APEX2-seq), Ahola 2026 (Halo-seq) |
| Nuclear Pore | Fazal 2019 (APEX-seq) |

Nuclear Pore 只有一项研究，无法通过两项研究门控。测到至少 4 个 `MT-*` 基因时，它们会加入 Mitochondria 标志基因。参考使用人类基因符号，见[基因名与物种](inputs.md#gene-names)。面板中以 HGNC 旧称或别名命名的基因通过 `src/hgnc_symbol_map.tsv`（`cellscoper/gene_symbols.py`）匹配。`annotation.reference_exclude_genes_file` 用于从参考中排除特定基因（纯文本，每行一个基因名）。

# 工作原理

**MetaSpot** 是单个细胞内部空间连通的局部区域；**MetaDomain** 把跨细胞具有相似 RNA 空间模式的 MetaSpot 聚成结构域；**结构标签（structure label）** 则借助参考证据基因把局部区域对应到已知的亚细胞结构。同一个 MetaSpot 可以同时拥有一个 MetaDomain 编号和一个已知结构标签。

![CellScoper 整体流程示意图](cellscoper_overview.png)

**Step 1** 把邻近转录本聚成空间连通的 MetaSpot；**Step 2** 无监督学习 GE 与 LENS 表征；**Step 3** 借助参考证据注释已知结构，并在不使用参考的情况下发现 MetaDomain。

## 流水线步骤

1. **清理输入**：只保留三张表中都有的细胞，并去掉很可能从邻近细胞溢出的转录本。
2. **把转录本聚成 MetaSpot**：根据位置和局部基因组成，把每个细胞的细胞核和细胞质分别划分成空间连通的小块，每块约 15 个转录位点。
3. **学习每个小块的特点**：GE 记录哪些基因在细胞内彼此靠近；LENS 遮住一部分基因再预测它们，从而找出小块与自身细胞侧其余部分的差别。
4. **发现 MetaDomain**：保留在真实细胞中远比基因打乱细胞常见、并且在两半细胞中都能重复出现的模式。数目由数据决定，其余小块记为背景（`meta-domain = -1`）。
5. **注释已知结构**：至少两项已发表研究的标志基因在你的数据中得到支持，且测到至少 50 个该结构的独有基因，才标注该结构。见[结构注释](annotation.md)。
6. **汇总每个细胞**：给出每个细胞的 RNA 有多少落在各结构和 MetaDomain 中。见[结果解读](outputs.md)。

整个表征学习与 MetaDomains 发现过程不使用任何亚细胞人工金标准标签。

??? note "各步骤的实现细节"
    1. **预处理（Preprocessing）**：仅保留三张输入表中共同存在的细胞，并滤除目标细胞类型几乎不表达、大概率来自邻近细胞边界溢出的外来转录本（`module1.remove_foreign_transcripts`）。
    2. **M1（几何特征）**：计算每条转录本相对细胞边界与核边界的几何特征，并重新判定核内外归属。
    3. **M2（局部基因组成）**：基于每条转录本同细胞内距离最近的 12 个邻近分子，计算距离加权 TF-IDF 并做稀疏随机投影，刻画局部基因组成。
    4. **M3 & M4（构建 MetaSpots）**：在细胞质和细胞核两侧分别进行空间连通约束的 Ward 聚类（融合 M1/M2 特征与坐标，该侧所有 `z_location` 值均为有限数时在三维空间建图），平均约每 15 个转录位点形成一个 MetaSpot。M4 将结果汇总为 `adata1.h5ad`。
    5. **M5 & M6（表征学习与 MetaDomains 发现）**：构建两部分 MetaSpot 表征——由细胞内基因共定位学习得到的空间基因嵌入（GE），以及通过遮掩基因预测学习各 MetaSpot 偏离自身细胞侧背景 RNA 的模型 **LENS**（`cellscoper/lens.py`；背景为自身细胞侧 RNA，不输入绝对径向位置，建议使用 CUDA GPU）。
       **MetaDomains** 直接从 LENS 表征无监督发现（`cellscoper/metadomain_discovery.py`）：在核内外联合空间里，通过 HDBSCAN 寻找真实细胞相对“基因身份打乱对照”显著富集的嵌入方向，并只保留在两半随机拆分细胞中均可稳定重复的模式；结构域数目完全由数据决定，其余区域记为背景（`meta-domain = -1`）。M6 将其聚合成 `adata2.h5ad`。
    6. **亚细胞结构注释（Annotation）**：`cellscoper/evidence_table.py` 基于内置的 20 项实验 RNA 定位证据整合表（`src/rna_localization_evidence.tsv`）命名已知结构：先在 LENS 解码器中逐项检验各研究的标志基因，至少两项研究通过检验，且测到至少 50 个该结构的独有基因，才支持该结构。再取结构轴假阳性估计不超过 `evidence_axis_q` 的 MetaSpot 生成各结构的初始布尔层 `subcellular_label__<structure>`（如 ER 与 Mitochondria 层可重叠），各细胞的标注量由该结构标志基因在该侧参考基因转录本中的占比决定；单标签列 `subcellular_annotation` 取最小 `q` 所属结构，并用留出参考基因对所有已标结构做富集验证。详见 [注释规则](annotation.md#label-rule)。
    7. **细胞 × 结构特征表（Cell × structure table）**：`cellscoper/cell_features.py` 输出 `cell_structure_features.parquet`（按细胞侧、结构及 MetaDomain 统计 `metaspot_share`、`transcript_share`、独立图层份额 `layer_*_share`、无深度偏差的成对共定位浓度比 `concentration` 及参考覆盖率 `reference_coverage`）与 `gene_structure_composition.parquet`（统计每个基因在细胞两侧落入各标签的比例）。

# 参数配置参考（params.yaml）

本页列出从 `config/params.yaml` 读取的全部模块参数。所有配置项均为可选，未显式覆盖的字段采用下方默认值；CLI 参数控制输入输出路径与断点续跑行为，算法与流水线参数通过 YAML 设定。

## 加载与优先级 { #loading-and-precedence }

- `--config` 传入的 YAML 会递归合并覆盖默认配置，只需填写需要修改的字段。
- 合并后的完整配置与 CLI 覆盖项会原子写出为 `effective_params.yaml`（供所有阶段及 `CELLSCOPER_CONFIG` 读取），运行完成后保存为 `params_used.yaml`。
- 显式传入的命令行或 Python 参数优先级高于 YAML。

## `io`（输入与输出） { #io }

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `final_format` | `parquet` | 最终转录本表输出格式（`csv` 或 `parquet`）。 |
| `h5ad_compression` | `lzf` | `.h5ad` 压缩方式（`lzf`、`gzip` 或 `None`）。 |
| `write_csv_copy` | `false` | 是否额外输出一份 CSV 副本。 |
| `cell_structure_features` | `true` | 是否输出 `cell_structure_features.parquet` 与 `gene_structure_composition.parquet`（需启用注释）。 |
| `write_intermediate` | `true` | 在 `intermediate_dirname`（`intermediate_results`）下保存检查点。 |
| `lite_intermediate` | `true` | 仅保留断点续跑所需的检查点文件。 |
| `write_intermediate_figures` | `true` | 生成各模块诊断图（`figures/`）。 |
| `write_diagnostic_tables` | `false` | 是否保存紧缩诊断审计表（如 Module 3 分割审计）。 |
| `write_partitioned_dataset` | `false` | `streaming` 模式下额外输出按细胞对齐的分片目录 `final_data_dataset/`（含 `manifest.json` 与 `_SUCCESS`）。 |
| `drop_embeddings` | `false` | 写出紧凑版 `adata1.h5ad`，仅保留 `X_lens`。 |
| `provenance_hash_inputs` | `true` | 在 `run_manifest.json` 中记录输入文件与参考表 SHA256 哈希。 |
| `resume_policy` | `auto` | 断点续跑策略（`auto`、`minimal` 或 `force`）。 |
| `resume_from` | `null` | 指定从某阶段重跑（`load_inputs`、`preprocess`、`build_anndata`、`annotate`、`write_outputs`）。 |
| `show_sample` | `true` | 顶层开关，运行时打印各输入文件前 5 行样本预览。 |

## `execution`（规模自适应执行） { #execution }

`profile: auto` 根据实际切分出的 MetaSpot 数量自动路由：

| 档位 | MetaSpot 规模 | 行为 |
| --- | --- | --- |
| `exact` | ≤ 200,000 | 全量内存诊断与完整输出表。 |
| `sampled` | ≤ 2,000,000 | 抽样诊断；保留完整结果输出。 |
| `streaming` | > 2,000,000 | 跳过全量诊断表；支持开启 `io.write_partitioned_dataset`（`partition_rows`: `1000000`）。 |

对于转录本总数超过 `sharded_min_transcripts`（`600000000`）的 Parquet 输入，流水线通过 `cellscoper/sharded_pipeline.py` 将互不依赖的单细胞计算按整细胞分片（每片至多 `shard_max_transcripts` = `400000000` 条）执行，同时保持表征学习、阈值标定与定量排序基于全切片进行。执行计划写入 `intermediate_results/execution_plan.json` 与 `adata1.uns["execution_plan"]`。

## `module1`（几何特征与溢出去除） { #module1-geometry }

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `include_directional` | `true` | 加入绕核角度的 `sin`/`cos` 方向特征。 |
| `use_input_nucleus_flags` | `false` | `true` 直接沿用输入表的 `overlaps_nucleus`；`false` 根据细胞核多边形重新计算核归属。 |
| `boundary_distance` | `vertex` | 计算到最近多边形顶点距离（`vertex`）或精确多边形边距离（`edge`）。 |
| `remove_foreign_transcripts` | `true` | 滤除来自邻近细胞的边界溢出转录本（实测约占总转录本 5–6%）。 |
| `foreign_max_relative_expression` | `0.2` | 若某基因在当前细胞粗表达类群中的水平 ≤ 最高表达类群的 `0.2` 倍，则判定为外来转录本并过滤。 |
| `winsor_perc_low` / `winsor_perc_high` | `1` / `99` | 几何特征极值缩尾百分位。 |

## `module2`（局部基因组成） { #module2-local-composition }

统计每条转录本同细胞内 `bow_knn_k`（`12`）个最近邻转录本的距离加权词袋（`top_g` = `1024` 个高频基因，`bow_weight_mode`: `gaussian|inv|uniform`），经 TF 归一化与 IDF 加权后通过稀疏随机投影降维至 `svd_n_components`（`24`）维。IDF 在至多 `svd_sample_cells`（`5000`）个细胞、`max_rows_per_cell_for_svd`（`256`）行及 `max_svd_rows`（`100000`）行上估计，在 Module 3 内逐细胞实时计算（`parallel_chunk_cells`: `8`）。

## `module3`（MetaSpots 划分） { #module3-metaspots }

在细胞质和细胞核两侧分别对标准化几何与 Module 2 特征做空间连通约束的 Ward 聚类，MetaSpot 绝不跨越核边界。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `target_sites_per_metaspot` | `15` | 目标约每 15 个独立 x-y 转录位点划成一个 MetaSpot。 |
| `min_metaspots_per_cell` / `max_metaspots_per_cell` | `20` / `1000` | 单细胞 MetaSpot 数上下限。 |
| `use_z_location` | `true` | 提供 `z_location` 时在三维空间建立邻接图与距离特征（数量仍按二维位点估计）。 |
| `n_segmentation_features` | `24` | 参与 Ward 聚类的最大方差特征数。 |
| `min_segment_points` | `30` | 转录本数少于该值的细胞侧直接作为单个 MetaSpot。 |
| `spatial_connectivity_k` / `_quantile` / `_factor` | `8` / `0.9` / `1.5` | 空间邻接图上限控制（k 近邻且不超过最邻近间距分位数的指定倍数）。 |
| `spatial_min_component_size` | `5` | 小于该阈值的孤立碎片并入相邻区块。 |
| `spatial_compactness` | `1.0` | Ward 聚类中空间坐标的权重。 |

## `module5`（表征学习与 MetaDomains） { #module5-metaspot-representation-and-metadomains }

### MetaSpot 表征

两部分均存入 `adata1.obsm`：空间基因嵌入 `X_gene_embedding`（`cellscoper/spatial_gene_embedding.py`）与 **LENS**（`X_lens`，`cellscoper/lens.py`）。LENS 是一个两层 Transformer，读取 MetaSpot 冻结的 GE 基因向量及同侧至多 32 条邻近转录本，遮掩 25% 基因并预测其相对自身细胞侧背景的局部偏离（输出 32 维 `z`，留 10% 细胞早停，自动选用剩余显存最多的 CUDA GPU）。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `gene_embedding_scale` | `multiscale` | `multiscale` 拼接 3×、7×、14× 中位最近邻距离下的共定位基因嵌入；`density` 用单尺度。 |
| `gene_embedding_dim` / `max_cells` | `32` / `20000` | 每尺度嵌入维度与拟合基因向量的细胞上限（`min_gene_count`: `100`，`pseudo_count`: `5.0`）。 |
| `lens_max_epochs` | `200` | 最大训练轮数（早停通常远早于该上限结束）。 |
| `lens_spots_per_epoch` | `0` | 若 `> 0`，每轮随机抽取指定数量 MetaSpot 训练（全切片推荐设为 `1000000`）。 |
| `lens_null_cells` | `10000` | 侧内打乱基因身份后编码的零对照细胞数。 |
| `lens_background` | `own` | `own`（v1.0.0 起默认）以各自细胞侧自身 RNA 为基线；`learned` 混合全片分布。 |
| `lens_absolute_position` | `false` | 是否将绝对径向距离输入 LENS。 |

### MetaDomains 发现

基于核内外联合空间中的 `X_lens` 无监督发现（`cellscoper/metadomain_discovery.py`，`random_seed`: `42`）：

1. 在同侧相邻约 50 条转录本尺度上平滑 `z`，并用 `lens_null_cells` 协方差矩阵白化。
2. 在各细胞侧 × 深度四分位内筛选超越对照范数（`metadomain_q`: `0.2`）的 MetaSpot。
3. 在单位方向向量上运行 HDBSCAN（10 维 PCA，最多均衡抽样 20,000 个 MetaSpot），并在 5 次随机重抽样中要求至少 3 次在双半细胞中互为最优匹配（cosine ≥ 0.8）。
4. 每个 MetaSpot 归入超越各自零阈值最多的 MetaDomain，其余记为 `-1`（背景）；跨核边界检查会标记追踪原始核质对比的域（`|r| >= 0.5` 且跨界比例 ≥ 20%）。

## `module6`（MetaDomain AnnData） { #module6-metadomain-anndata }

- `h5ad_compression_override`（`true`）：对 `adata2.h5ad` 应用 `io.h5ad_compression`。
- `save_shape_summary`（`true`）：保存 `module6_adata2_shape.*`。

## `annotation`（结构注释） { #annotation }

- `enable`（`true`）：启用亚细胞结构注释（`method: none` 可跳过注释）。

### 注释规则 { #label-rule }

`evidence_label_rule`（`evidence_table|lens_count|axis`，默认 `evidence_table`；v1.0.0 默认为 `lens_count`）。

=== "`evidence_table`（默认）"

    基于 `cellscoper/evidence_table.py` 与内置 20 项实验 RNA 定位证据整合表（`src/rna_localization_evidence.tsv`）：

    - **逐项研究 LENS 门控**：在 LENS 解码器中对每项研究的留出基因逐一过 Bonferroni 校正门控检验；至少两项研究通过的结构才予以标注（核内结构剔除带有 ER 或线粒体证据的基因）。
    - **侧内结构特有坐标轴**：`evidence_axis_specific_cytoplasm: true`（默认）保证在计算结构轴时仅用该结构特有的证据基因，避免 ER 与线粒体轴混叠。
    - **可重叠图层与单标签结果**：满足 `subcellular_q__* <= evidence_axis_q` 的 MetaSpot 构成各自布尔图层 `subcellular_label__<structure>`；`subcellular_annotation` 取最小 `q` 所属结构（平手优先 ER）。
    - **单细胞定量（`evidence_layer_amount`）**：`cell_signal`（默认，胞质转录本 ≥ 50 时启用）计算该结构标志基因在参考覆盖基因中的占比（`evidence_amount_signal: covered`，或去掉前 `evidence_amount_top_genes: 20` 个高表达基因后的 `top_genes`），经经验贝叶斯收缩（`evidence_amount_shrink: true`）后通过分位数映射赋给含标志基因的合格细胞（`evidence_amount_rounding: nearest`，`evidence_amount_protect_q: null`）。核内结构同样启用 `evidence_amount_nuclear: true` 消除深度依赖；`spatial` 直接使用原始 `q` 阈值层。

=== "`lens_count`（v1.0.0）"

    `cellscoper/lens_count.py`：在 LENS 解码器中用留出基因相对随机基因集过门控（`z >= 3`），通过 `evidence_amount_threshold`（`otsu|random|permuted`，默认 `otsu`）定出每细胞侧标注量，再按证据排名与结构轴排名均值确定位置。

=== "`axis`"

    直接取超越基因打乱阈值（`evidence_axis_q`）的 MetaSpot。

### 结构轴与留出验证 { #structure-axes }

参考标志基因在 GE 与 LENS 空间中定义结构方向（`evidence_axis_source`: `auto|ge|lens|ge+lens`），在 `evidence_axis_smooth_transcripts`（`50`）个转录本尺度平滑（`evidence_axis_q`: `0.2`，`evidence_marker_margin`: `0.2`，`evidence_max_cells`: `10000`，`evidence_seed`: `0`）。

五折留出验证（`evidence_validation_folds`: `5`，`evidence_bootstrap`: `2000`，`evidence_axis_validation_cells`: `3000`，`evidence_min_gene_transcripts`: `50`）评估独立富集度但不改动标签；`evidence_min_resolution`（`0.7`）检验核质跨半分类准确率（详见 [结果解读中的验证说明](outputs.md#which-labels-have-support)）。

### 参考证据库 { #reference }

未指定 `--gold-data` 时使用随包发布的 HGNC 最新统一符号参考（通过 `src/hgnc_symbol_map.tsv` 与 `cellscoper/gene_symbols.py` 自动兼容旧称与别名；若测到至少 4 个 `MT-*` 基因则自动加入 Mitochondria 标志基因）：

| 结构 | 来源（`extra_reference_markers.tsv` + APEX-seq / RNALocate v3） | 基因数 |
|---|---|---:|
| ER | CAP-seq ER-membrane RNAs (Wang et al. 2019) + APEX-seq ER | 329 |
| Mitochondria | 至少两项外膜定位实验（APEX-seq、CAP-seq、LOCL-TL、SYNJ2BP RIP-seq）检出且无信号肽的 mRNA | 248 |
| Lamina | 组成型 LMNB1 pA-DamID 结构域（80 kb；4DN） | 2,602 |
| Nuclear Speckle | 四株细胞系中 SON TSA-seq TSS 前 10%（4DN） | 980 |
| Nucleolus | 四株细胞系中核仁蛋白 TSA-seq TSS 前 10%（4DN） | 276 |

`evidence_table` 使用 `src/rna_localization_evidence.tsv`（20 项研究、12,117 个基因，覆盖 ER、Mitochondria、Nuclear Speckle、Lamina、Nucleolus 与 Nuclear Pore）。可通过 `reference_exclude_genes_file` 排除特定基因；`--gold-data` 直接替换默认参考表。

## 细胞 × 结构特征表 { #cell-x-structure-table }

`io.cell_structure_features: true` 输出：
- `cell_structure_features.parquet`：按细胞侧和特征统计 `metaspot_share`、`transcript_share`、独立图层份额 `layer_metaspot_share` / `layer_transcript_share`、共定位浓度比 `concentration`（群体比较用 `pooled_concentration`）及 `reference_coverage`。
- `gene_structure_composition.parquet`：按基因、`in_nucleus` 与最终标签汇总 `n_transcripts` 与 `fraction`。

## `runtime` 与环境变量 { #runtime-parallelism }

- **Runtime**：`n_jobs`、`joblib_backend`（`threading|loky`）、`blas_threads`、`numba_threads`、`scanpy_n_jobs`、`use_threadpoolctl`。
- **环境变量**：`CELLSCOPER_CONFIG`、`CELLSCOPER_N_JOBS`、`CELLSCOPER_JOBLIB_BACKEND`、`CELLSCOPER_CLUSTER_CHUNK`、`CELLSCOPER_FORCE_THREADS`。

## 变更检测与断点续跑 { #change-impact-and-resume }

流水线会对每一步的配置键值与输入/参考文件做指纹校验（`cellscoper/config.py`）。`resume_policy: minimal` 仅从受变更影响的最早阶段开始重算，`auto` 接着已完成阶段继续执行，`force` 强制重跑全流程；加 `--dry-run-diff` 可先预览将重跑哪些阶段。每次运行都会写出 `run_manifest.json` 完整记录配置、输入与代码状态。

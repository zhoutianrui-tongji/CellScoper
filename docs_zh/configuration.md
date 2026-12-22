# 参数配置参考（params.yaml）

多数运行使用默认值即可。请先看[常用参数](#common-settings)，`config/params.yaml` 中的其余选项见[高级参数](#advanced-settings)。所有配置项均为可选；CLI 参数控制输入输出路径与断点续跑行为，算法与流水线参数通过 YAML 设定。

## 常用参数 { #common-settings }

| 参数 | 默认值 | 何时修改 |
| --- | --- | --- |
| `module5.lens_spots_per_epoch` | `0`（全部） | 全切片设为 `1000000`，每轮训练随机抽取这么多 MetaSpot。 |
| `module1.remove_foreign_transcripts` | `true` | 稀疏铺开、互不接触的培养细胞设为 `false`。该选项滤除来自邻近细胞的边界溢出转录本。 |
| `module3.target_sites_per_metaspot` | `15` | 调小得到更小的 MetaSpot，调大得到更大的 MetaSpot。数值为每个 MetaSpot 的目标独立 x-y 转录位点数。 |
| `module5.metadomain_q` | `0.2` | 调小可使 MetaDomain 归属更严格。数值为相对基因打乱对照允许的假阳性比例。 |
| `annotation.evidence_axis_q` | `0.2` | 调小可使结构标签更严格。数值为允许的假标签估计比例。 |
| `annotation.enable` | `true` | 只需要 MetaDomain 时设为 `false`，不输出结构标签和细胞 × 结构特征表。 |
| `runtime.n_jobs` | `12` | 按本次运行可用的 CPU 核数设置。 |

只保存需要修改的参数，并用 `--config` 传入：

```yaml
# settings.yaml
module5:
  lens_spots_per_epoch: 1000000
runtime:
  n_jobs: 24
```

## 加载与优先级 { #loading-and-precedence }

- `--config` 传入的 YAML 会递归合并覆盖默认配置，只需填写需要修改的字段。
- 合并后的完整配置与 CLI 覆盖项会原子写出为 `effective_params.yaml`（供所有阶段及 `CELLSCOPER_CONFIG` 读取），运行完成后保存为 `params_used.yaml`。
- 显式传入的命令行或 Python 参数优先级高于 YAML。
- v1.1.0 删除的配置项会让运行报错并给出其名称；从配置文件中删掉即可。
- 未知或拼错的参数不起作用。运行会继续，启动时逐个给出警告，并提示最接近的已知参数。

## 高级参数 { #advanced-settings }

以下参数按流水线步骤分组，顺序与 `config/params.yaml` 一致。

### `io`（输入与输出） { #io }

转录本表写为 `final_data.parquet`（分片运行写入 `final_data_dataset/`），AnnData 以 lzf 压缩写为 `.h5ad`；输入文件与内置参考表的 SHA-256 记录在 `run_manifest.json` 中。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `cell_structure_features` | `true` | 是否输出 `cell_structure_features.parquet` 与 `gene_structure_composition.parquet`（需启用注释）。 |
| `write_intermediate` | `true` | 在 `intermediate_dirname`（`intermediate_results`）下保存断点续跑检查点。 |
| `write_intermediate_figures` | `true` | 生成各模块诊断图（`figures/`）。 |
| `resume_from` | `null` | 指定从某阶段重跑（`load_inputs`、`preprocess`、`build_anndata`、`annotate`、`write_outputs`）。 |
| `show_sample` | `true` | 顶层开关，运行时打印各输入文件前 5 行样本预览。 |

### `execution`（规模自适应执行） { #execution }

`profile: auto` 根据实际切分出的 MetaSpot 数量记录档位：不超过 `exact_max_metaspots`（200,000）为 `exact`，不超过 `sampled_max_metaspots`（2,000,000）为 `sampled`，更多为 `streaming`。结果与档位无关；显式指定 `exact` 而规模超限时运行会报错停止。

转录本总数超过 `sharded_min_transcripts`（`600000000`）的 Parquet 输入按整细胞分片运行，每片至多 `shard_max_transcripts`（`400000000`）条（`cellscoper/sharded_pipeline.py`）。分片只拆分各细胞独立的计算；外来转录本表、基因嵌入、LENS、MetaDomains、标签阈值和定量排序都基于全切片，因此标签与内存内运行一致。分片运行把转录本写到 `final_data_dataset/part-*.parquet`（每片一个文件，附 `_manifest.json` 与 `_SUCCESS`），把 `module5.lens_spots_per_epoch: 0` 按 1,000,000 处理，`adata1.h5ad` 保留 `X_lens`、不含 `X_gene_embedding`。执行计划写入 `intermediate_results/execution_plan.json` 与 `adata1.uns["execution_plan"]`。

### `module1`（几何特征与溢出去除） { #module1-geometry }

核归属由细胞核多边形计算；距离取到最近边界顶点；绕核角度以 sin/cos 表示。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `foreign_max_relative_expression` | `0.2` | 若某基因在当前细胞粗表达类群中的水平 ≤ 最高表达类群的 `0.2` 倍，则判定为外来转录本并过滤。 |
| `winsor_perc_low` / `winsor_perc_high` | `1` / `99` | 几何特征极值缩尾百分位。 |

### `module2`（局部基因组成） { #module2-local-composition }

统计每条转录本同细胞内 `bow_knn_k`（`12`）个最近邻转录本的高斯距离加权词袋（`top_g` = `1024` 个高频基因），经词频归一化与 IDF `log1p(N / (1 + df))` 加权后，通过稀疏随机投影降维至 `svd_n_components`（`24`）维。IDF 在整细胞上估计，每细胞至多 `max_rows_per_cell_for_svd`（`256`）行、总计至多 `max_svd_rows`（`100000`）行，在 Module 3 内逐细胞计算（`parallel_chunk_cells`: `8`）。

### `module3`（MetaSpots 划分） { #module3-metaspots }

在细胞质和细胞核两侧分别对标准化几何与 Module 2 特征做空间连通约束的 Ward 聚类，MetaSpot 绝不跨越核边界。细胞侧所有转录本都有有限的 `z_location` 时，邻接图与聚类在三维空间进行（数量仍按 x-y 位点估计）。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `min_metaspots_per_cell` / `max_metaspots_per_cell` | `20` / `1000` | 单细胞 MetaSpot 数上下限。 |
| `n_segmentation_features` | `24` | 参与 Ward 聚类的最大方差特征数。 |
| `min_segment_points` | `30` | 转录本数少于该值的细胞侧直接作为单个 MetaSpot。 |
| `spatial_connectivity_k` / `spatial_radius_quantile` / `spatial_radius_factor` | `8` / `0.9` / `1.5` | 空间邻接图上限控制（k 近邻且不超过最邻近间距分位数的指定倍数）。 |
| `spatial_smoothing_iterations` / `spatial_smoothing_min_fraction` | `1` / `0.6` | 未使用约束聚类时的平滑轮数和更改标签所需的最低加权票数占比。 |
| `spatial_min_component_size` | `5` | 小于该阈值的孤立碎片并入相邻区块。 |
| `spatial_compactness` | `1.0` | Ward 聚类中空间坐标的权重。 |
| `parallel_chunk_cells` / `parallel_n_jobs` / `sequential_cells` | `256` / `12` / `32` | 仅影响调度，不改变结果。 |

### `module5`（表征学习与 MetaDomains） { #module5-metaspot-representation-and-metadomains }

#### MetaSpot 表征

非分片运行时，两部分均存入 `adata1.obsm`：空间基因嵌入 `X_gene_embedding`（`cellscoper/spatial_gene_embedding.py`，拼接 3×、7×、14× 中位最近邻距离三个尺度）与 **LENS**（`X_lens`，`cellscoper/lens.py`）。LENS 是一个两层 Transformer，读取 MetaSpot 冻结的 GE 基因向量及同侧至多 32 条邻近转录本，遮掩 25% 基因并以细胞侧自身 RNA 为背景预测它们，从而学习局部相对自身细胞侧组成的偏离（输出 32 维 `z`，留 10% 细胞早停，自动选用剩余显存最多的 CUDA GPU）。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `gene_embedding_pair_radius` / `gene_embedding_neighbour_radius` | `auto` | 坐标单位下的半径，或 `auto`。 |
| `gene_embedding_dim` / `gene_embedding_max_cells` | `32` / `20000` | 每尺度嵌入维度与拟合基因向量的细胞上限（`gene_embedding_min_gene_count`: `100`，`gene_embedding_pseudo_count`: `5.0`）。 |
| `lens_max_epochs` | `200` | 最大训练轮数（早停通常远早于该上限结束）。 |
| `lens_null_cells` | `10000` | 侧内打乱基因身份后编码的零对照细胞数。 |

#### MetaDomains 发现

基于核内外联合空间中的 `X_lens` 无监督发现（`cellscoper/metadomain_discovery.py`，`random_seed`: `42`）：

1. 在同侧相邻约 50 条转录本尺度上平滑 `z`，并用 `lens_null_cells` 协方差矩阵白化。
2. 在各细胞侧 × 深度四分位内筛选超越对照范数（`metadomain_q`: `0.2`）的 MetaSpot。
3. 在单位方向向量上运行 HDBSCAN（10 维 PCA，最多均衡抽样 20,000 个 MetaSpot），并在 5 次随机重抽样中要求至少 3 次在双半细胞中互为最优匹配（cosine ≥ 0.8）。
4. 每个 MetaSpot 归入超越各自零阈值最多的 MetaDomain，其余记为 `-1`（背景）；跨核边界检查会标记追踪原始核质对比的域（`|r| >= 0.5` 且跨界比例 ≥ 20%）。

### `annotation`（结构注释） { #annotation }

- `enable`（`true`）：启用亚细胞结构注释。

#### 注释规则 { #label-rule }

注释（`cellscoper/evidence_table.py`）基于内置的 20 项实验 RNA 定位证据表（`src/rna_localization_evidence.tsv`）：

- **逐项研究 LENS 门控**：结构的每项研究若在面板上有至少 20 个基因，就在 LENS 解码器中单独与表达量匹配的随机基因集比较（z 阈值 3，按研究数做 Bonferroni 校正）；至少两项研究通过的结构才予以标注。核内结构剔除带有 ER 或线粒体证据的基因。
- **结构轴**：每侧只用不带该侧其他结构证据的基因，使 ER 与线粒体轴保持区分。方向为标志基因平均向量减去全体基因平均向量（GE 与 LENS 解码器中各算一次），在 `evidence_axis_smooth_transcripts`（`50`）个转录本尺度平滑。侧内打乱基因身份得到 `subcellular_q__*`，即该得分处假标签的估计比例。
- **定量与定位**：每个结构先取 `q <= evidence_axis_q`（`0.2`）的 MetaSpot。转录本 ≥ 50 的细胞侧再计算结构信号——该结构标志基因在参考基因转录本中的占比，转录本少的细胞向全数据集占比收缩——并按分位数插值映射到检出标志基因的细胞上（无标志基因则为零）。细胞内按结构得分从高到低标注 MetaSpot，直到达到该细胞的份额。
- **图层与 `subcellular_annotation`**：每个结构有一个布尔图层 `subcellular_label__<structure>`，图层之间可以重叠。`subcellular_annotation` 每个 MetaSpot 只保留一个标签（取最小 `q`，平手优先 ER），否则为 `Nucleus`/`Cytosol`。

#### 留出验证 { #held-out-validation }

五折留出验证（`evidence_validation_folds`: `5`，`evidence_bootstrap`: `2000`，`evidence_axis_validation_cells`: `3000`，`evidence_min_gene_transcripts`: `50`）评估独立标志基因的富集度，不改动标签。`evidence_max_cells`（`10000`）限制用于设定阈值的细胞数；`evidence_seed`（`0`）。`evidence_min_resolution`（`0.7`）检验核质跨半分类准确率（`resolution.status`：`pass`、`fail`，转录本足够参与检验的基因或细胞少于 30 个时为 `indeterminate`），低于阈值时只报告 `Nucleus`/`Cytosol`（详见 [结果解读中的验证说明](outputs.md#which-labels-have-support)）。

#### 参考证据库 { #reference }

证据表每行对应一个基因、结构、研究和实验（20 项研究、12,117 个基因）；`annotation.evidence_table_file` 可替换该表（使用制表符分隔，需含 `gene`、`structure`、`study`、`percentile` 列）。

| 结构 | 研究（实验方法） |
| --- | --- |
| ER | Fazal 2019 (APEX-seq), Kaewsapsak 2017 (APEX-RIP), Li 2022 (MERR APEX-seq), Xia 2019 (MERFISH), Wang 2019 (CAP-seq), Hou 2026 (PhotoPL), Luo 2025 (LOCL-TL), Horste 2023 (rough ER sorting) |
| Mitochondria | Fazal 2019 (APEX-seq), Sharma 2026 (APEX-seq), Wang 2019 (CAP-seq), Villanueva 2024 (sLoRNA), Hou 2026 (PhotoPL), Kaewsapsak 2017 (APEX-RIP, matrix), CAT-seq 2025, Luo 2025 (LOCL-TL), Qin 2021 (SYNJ2BP RIP-seq) |
| Nuclear Speckle | Barutcu 2022 (APEX2-seq), Khyzha 2025 (RT&Tag), McIntyre 2025 (SON APEX-seq), Wu 2024 (ARTR-seq) |
| Lamina | Fazal 2019 (APEX-seq), Barutcu 2022 (APEX2-seq), Li 2022 (APEX-seq), Tran 2021 (APEX-RIP), Knutson 2025 (μMap-seq) |
| Nucleolus | Fazal 2019 (APEX-seq), Engel 2022 (Halo-seq), Knutson 2025 (μMap-seq), Barutcu 2022 (APEX2-seq), Ahola 2026 (Halo-seq) |
| Nuclear Pore | Fazal 2019 (APEX-seq) |

Nuclear Pore 只有一项研究，无法通过两项研究门控。测到至少 4 个 `MT-*` 基因时，它们会加入 Mitochondria 标志基因。面板中以 HGNC 旧称或别名命名的基因通过 `src/hgnc_symbol_map.tsv`（`cellscoper/gene_symbols.py`）匹配。`annotation.reference_exclude_genes_file` 用于从参考中排除特定基因（纯文本，每行一个基因名）。

### `runtime` 与环境变量 { #runtime-parallelism }

- **Runtime**：`joblib_backend`（`loky`，可选 `threading`）、`blas_threads`（`1`）、`numba_threads`（`4`）。
- **环境变量**：`CELLSCOPER_CONFIG`、`CELLSCOPER_N_JOBS`、`CELLSCOPER_JOBLIB_BACKEND`、`CELLSCOPER_CLUSTER_CHUNK`、`CELLSCOPER_FORCE_THREADS`。

## 细胞 × 结构特征表 { #cell-x-structure-table }

`io.cell_structure_features: true` 输出：

- `cell_structure_features.parquet`：按细胞侧和特征统计 `metaspot_share`、`transcript_share`、独立图层份额 `layer_metaspot_share` / `layer_transcript_share`、共定位浓度比 `concentration`（群体比较用 `pooled_concentration`）及 `reference_coverage`。
- `gene_structure_composition.parquet`：按基因、`in_nucleus` 与最终标签汇总 `n_transcripts` 与 `fraction`。

## 变更检测与断点续跑 { #change-impact-and-resume }

非分片运行时，流水线对每个阶段和模块的配置键值、输入与数据结构做指纹校验（`cellscoper/config.py`）：从最早发生变化的阶段开始重算，没有变化时接着最后完成的阶段继续。`resume_from` 从指定阶段开始，`--no-resume` 不读任何检查点、全部重算；使用 `--dry-run-diff` 前请阅读[续跑说明](running.md#resume-a-run)。每次运行都会写出 `run_manifest.json`。v1.0.0 写出的输出目录无法续跑。

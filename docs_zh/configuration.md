# 参数配置参考（params.yaml）

本页列出从 `config/params.yaml` 读取的全部模块参数。所有配置项均为可选，未显式覆盖的字段采用下方默认值；CLI 参数控制输入输出路径与断点续跑行为，算法与流水线参数通过 YAML 设定。

- 配置文件：`config/params.yaml`（UTF-8）
- 配置段落：`io`、`execution`、`module1`–`module3`、`module5`、`module6`、`annotation`、`runtime`

## 加载与优先级 { #loading-and-precedence }

- `--config` 传入的 YAML 会递归合并覆盖默认配置，只需填写需要修改的字段。
- 合并后的完整配置与 CLI 覆盖项会原子写出为 `effective_params.yaml`（供所有阶段及 `CELLSCOPER_CONFIG` 读取），运行完成后保存为 `params_used.yaml`。
- 显式传入的命令行或 Python 参数优先级高于 YAML。

## io（输入与输出） { #io }

- `final_format`（`csv|parquet`，默认 `parquet`）：最终转录本表输出格式。
- `h5ad_compression`（`lzf|gzip|None`，默认 `lzf`）：`.h5ad` 压缩方式。
- `write_csv_copy`（bool，默认 `false`）：是否额外输出一份 CSV 副本。
- `cell_structure_features`（bool，默认 `true`）：是否输出 `cell_structure_features.parquet` 与 `gene_structure_composition.parquet`（需启用注释）。
- `write_intermediate` / `lite_intermediate`（bool，默认 `true`）：是否在 `intermediate_dirname`（默认 `intermediate_results`）下保存断点续跑所需的中间检查点。
- `write_intermediate_figures`（bool，默认 `true`）：生成各模块诊断图（`figures/`）。
- `write_diagnostic_tables` / `write_diagnostic_csv` / `write_diagnostic_parquet`（bool，默认 `false`）：是否保存紧缩诊断审计表（如 Module 3 分割审计）。
- `write_partitioned_dataset`（bool，默认 `false`）：`streaming` 模式下额外输出按细胞对齐的分片目录 `final_data_dataset/`（含 `manifest.json` 与 `_SUCCESS`）。
- `drop_embeddings`（bool，默认 `false`）：写出紧凑版 `adata1.h5ad`，仅保留 `X_lens`。
- `provenance_hash_inputs`（bool，默认 `true`）：在 `run_manifest.json` 中记录输入文件与参考表 SHA256 哈希。
- `resume_policy`（`auto|minimal|force`）与 `resume_from`（`load_inputs|preprocess|build_anndata|annotate|write_outputs|null`）：详见 [断点续跑](#change-impact-and-resume)。
- `show_sample`（bool，默认 `true`）：运行时打印各输入文件前 5 行样本预览。

## execution（规模自适应执行） { #execution }

`profile: auto` 根据实际切分出的 MetaSpot 数自动路由：`exact`（≤ 200,000）、`sampled`（≤ 2,000,000）以及 `streaming`（> 2,000,000；跳过全量诊断表并支持开启 `io.write_partitioned_dataset`，每片 `partition_rows` 默认 1,000,000 行）。执行计划写入 `intermediate_results/execution_plan.json` 与 `adata1.uns["execution_plan"]`。

对于转录本总数超过 `sharded_min_transcripts`（默认 600,000,000）的 Parquet 输入，流水线通过 `cellscoper/sharded_pipeline.py` 将互不依赖的单细胞计算按整细胞分片（每片至多 `shard_max_transcripts` = 400,000,000 条）执行，同时保持表征学习、阈值标定与定量排序基于全切片进行。

## module1（几何特征与溢出去除） { #module1-geometry }

- `include_directional`（bool，默认 `true`）：加入绕核角度的 `sin`/`cos` 方向特征。
- `use_input_nucleus_flags`（bool，默认 `false`）：`true` 直接沿用输入表的 `overlaps_nucleus`；`false` 根据细胞核多边形重新计算核归属。
- `boundary_distance`（`vertex|edge`，默认 `vertex`）：到最近多边形顶点距离或精确多边形边距离。
- `remove_foreign_transcripts`（bool，默认 `true`）与 `foreign_max_relative_expression`（float，默认 `0.2`）：先将细胞聚成粗略表达类群，若某基因在当前类群的表达不超过最高表达类群的 `0.2` 倍，则判定为邻近细胞分割溢出并过滤。
- `winsor_perc_low` / `winsor_perc_high`（int，默认 `1` / `99`）：几何特征极值缩尾百分位。

## module2（局部基因组成） { #module2-local-composition }

统计每条转录本同细胞内 `bow_knn_k`（12）个最近邻转录本的距离加权词袋（`top_g` = 1024 个高频基因，`bow_weight_mode`: `gaussian|inv|uniform`），经 TF 归一化与 IDF 加权后通过稀疏随机投影降维至 `svd_n_components`（24）维。IDF 在至多 `svd_sample_cells`（5000）个细胞、`max_rows_per_cell_for_svd`（256）行及 `max_svd_rows`（100,000）行上估计，逐细胞实时计算而不额外落盘转录本级矩阵。

## module3（MetaSpots 划分） { #module3-metaspots }

在细胞质和细胞核两侧分别对标准化几何与 Module 2 特征做空间连通约束的 Ward 聚类，MetaSpot 绝不跨越核边界。

- `target_sites_per_metaspot`（int，默认 `15`）：目标约每 15 个独立 x-y 转录位点划成一个 MetaSpot。
- `min_metaspots_per_cell` / `max_metaspots_per_cell`（int，默认 `20` / `1000`）：单细胞 MetaSpot 数上下限。
- `use_z_location`（bool，默认 `true`）：提供 `z_location` 时在三维空间建立邻接图与距离特征（数量仍按二维位点估计）。
- `n_segmentation_features`（int，默认 `24`）：参与 Ward 聚类的最大方差特征数。
- `min_segment_points`（int，默认 `30`）：转录本数少于该值的细胞侧直接作为单个 MetaSpot。
- `spatial_connectivity_k`（8）、`spatial_radius_quantile`（0.9）、`spatial_radius_factor`（1.5）、`spatial_min_component_size`（5）、`spatial_compactness`（1.0）：空间邻接图与紧凑度参数。

## module5（表征学习与 MetaDomains） { #module5-metaspot-representation-and-metadomains }

### MetaSpot 表征

包含两部分（均存入 `adata1.obsm`）：空间基因嵌入 `X_gene_embedding`（GE）与遮掩基因预测表征 `X_lens`（LENS）。

- `gene_embedding_scale`（`multiscale|density`，默认 `multiscale`）：多尺度拼接 3×、7×、14× 中位最近邻距离下的共定位基因嵌入。
- `lens_background`（`own|learned`，默认 `own`）：LENS 预测遮掩基因时所使用的背景组成；`own` 以每个细胞各自核内外侧的 RNA 混杂为基线，确保潜空间只反映局部相对富集而非细胞类型总体表达差异。
- `lens_absolute_position`（bool，默认 `false`）：不向 LENS 提供绝对径向距离。
- `lens_spots_per_epoch`（int，默认 `null`）：大样本下每轮训练随机采样的 MetaSpot 上限（全切片推荐设为 `1000000`）。
- `lens_max_epochs`（int，默认 `30`）：最大训练轮数（带早停，至少 `lens_min_epochs` = 5 轮）。

### MetaDomains 发现

基于核内外联合空间中的 `X_lens`，对比“保持位置不变、细胞侧内打乱基因身份”的对照细胞，使用 HDBSCAN 寻找真实细胞显著富集的密度模式，并经双半细胞拆分（`metadomain_split_halves` = 2）与重复重启验证可复现性。`metadomain_q`（0.2）控制允许的假发现比例；其余未归入结构域的 MetaSpot 记为 `-1`。

## annotation（结构注释） { #annotation }

- `enable`（bool，默认 `true`）：启用亚细胞结构注释。

### 注释规则 { #label-rule }

- `evidence_label_rule`（`evidence_table|lens_count|axis`，默认 `evidence_table`；v1.0.0 默认为 `lens_count`）：
  - **`evidence_table`（默认，`cellscoper/evidence_table.py`）**：使用内置 20 项实验 RNA 定位证据整合表，在 LENS 解码器中逐项研究做留出基因门控检验（经 Bonferroni 校正，至少两项研究通过才予以标注）；在每侧仅采用该结构特有的证据基因（`evidence_axis_specific_cytoplasm: true`），满足 `subcellular_q__* <= evidence_axis_q` 的 MetaSpot 构成各结构独立可重叠布尔层 `subcellular_label__<structure>`。
    各细胞内的标注数量默认由 `evidence_layer_amount: cell_signal`（胞质转录本 ≥ 50 时启用）决定：以该结构证据基因在参考覆盖基因中的占比（`evidence_amount_signal: covered`，或去掉前 `evidence_amount_top_genes: 20` 个高表达基因后的 `top_genes`）经经验贝叶斯收缩（`evidence_amount_shrink: true`）后，通过分位数映射赋给含标志基因的细胞（低频点按 `evidence_amount_rounding: nearest` 判定，避免浅细胞偏高）。核内结构同样启用 `evidence_amount_nuclear: true` 以消除深度偏差。`subcellular_annotation` 在重叠区域取最小 `q`（平手优先 ER）。
  - **`lens_count`（v1.0.0 默认，`cellscoper/lens_count.py`）**：基于 LENS 解码器中的标志基因权重结合 `evidence_amount_threshold`（`otsu|random|permuted`，默认 `otsu`）确定跨细胞可比的转录本总量，再按证据排名与结构轴排名的均值放置位置。
  - **`axis`**：直接取结构轴超越打乱对照分布（`evidence_axis_q` = 0.2）的 MetaSpot。

### 结构轴与留出验证 { #structure-axes }

- `evidence_axis_smooth_transcripts`（50）：邻域平滑转录本尺度；`evidence_axis_source`（`auto|ge|lens|ge+lens`）。
- `evidence_validation_folds`（5）、`evidence_bootstrap`（2000）、`evidence_min_resolution`（0.7）：五折留出参考基因检验标注区域的独立富集度与置信区间；若细胞核/胞质跨半分类准确率低于阈值（`resolution.status: fail`），仅输出 `Nucleus`/`Cytosol`。
- 详情见 [结果解读中的验证说明](outputs.md#which-labels-have-support)。

### 参考证据库 { #reference }

未指定 `--gold-data` 时，默认使用随包发布的实验定位参考（全部统一至 HGNC 最新符号，并通过 `src/hgnc_symbol_map.tsv` 与 `cellscoper/gene_symbols.py` 自动匹配旧称与别名；若测到至少 4 个 `MT-*` 线粒体编码基因则自动加入 Mitochondria 标志基因）：

- **结构特异参考集**（`src/extra_reference_markers.tsv` 与 APEX-seq / RNALocate v3 整合）：ER（329）、Mitochondria（248）、Lamina（2602）、Nuclear Speckle（980）、Nucleolus（276）。
- **RNA 定位证据整合表**（`src/rna_localization_evidence.tsv`）：汇集 20 项独立定位实验研究、12,117 个基因在各亚细胞区室（ER、Mitochondria、Nuclear Speckle、Lamina、Nucleolus、Nuclear Pore）的富集百分位。
- `reference_exclude_genes_file`：可指定需从参考集中排除的基因列表（方便留作独立外部验证）。

## 细胞 × 结构特征表 { #cell-x-structure-table }

开启 `io.cell_structure_features: true` 时写出：
- `cell_structure_features.parquet`：按细胞侧、结构及 MetaDomain 汇总 `metaspot_share`、`transcript_share`、独立图层份额 `layer_metaspot_share` / `layer_transcript_share`、成对共定位浓度比 `concentration`（群体对比推荐使用 `pooled_concentration` 即 `sum(pair_obs) / sum(pair_exp)`，无测序深度偏差）及 `reference_coverage`。
- `gene_structure_composition.parquet`：按基因、细胞侧（`in_nucleus`）和最终标签汇总转录本数与占比 `fraction`。

## runtime 与环境变量 { #runtime-parallelism }

- `n_jobs` / `joblib_backend`（`threading|loky`）、`blas_threads`、`numba_threads`、`use_threadpoolctl`：并行与线程上限控制。
- 环境变量：`CELLSCOPER_CONFIG`、`CELLSCOPER_N_JOBS`、`CELLSCOPER_JOBLIB_BACKEND`、`CELLSCOPER_CLUSTER_CHUNK`、`CELLSCOPER_FORCE_THREADS`。

## 常见配置示例 { #examples }

更细粒度的 MetaSpots（约每 6 个转录位点划为一块）：
```yaml
module3:
  target_sites_per_metaspot: 6
```

全量组织切片运行配置：
```yaml
module5:
  lens_spots_per_epoch: 1000000
io:
  write_partitioned_dataset: true
```

## 变更检测与断点续跑 { #change-impact-and-resume }

流水线会对每一步的配置键值与输入/参考文件做指纹校验（`cellscoper/config.py`）。`resume_policy: minimal` 仅从受变更影响的最早阶段开始重算，`auto` 接着已完成阶段继续执行，`force` 强制重跑全流程；加 `--dry-run-diff` 可先预览将重跑哪些阶段。每次运行都会写出 `run_manifest.json` 完整记录配置、输入与代码状态。

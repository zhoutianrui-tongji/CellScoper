# 大规模运行

## 准备整张切片运行

建议先跑通 [自带 1,000 细胞示例](gallery.md#try-the-smaller-tutorial) 确认环境无误。运行整张组织切片时，将三张 [输入表](inputs.md) 导出到 `section/` 目录，并确保所有视野间的 `cell_id` 全局唯一、转录本与边界多边形使用同一套坐标系。

[运行档位（execution profile）](configuration.md#execution) 会根据实际切分出的 MetaSpot 数量自动选择。超大切片下，可以通过 `module5.lens_spots_per_epoch` 限定 LENS 每个训练轮次随机采样的 MetaSpot 上限，开启 `io.write_partitioned_dataset` 则按细胞对齐写出分片 Parquet 数据集。保存配置为 `section.yaml` 后执行：

=== "`section.yaml`"

    ```yaml
    module5:
      lens_spots_per_epoch: 1000000
    io:
      write_partitioned_dataset: true
    ```

=== "运行命令"

    ```bash
    cellscoper --config section.yaml \
      --spatial section/spatial_transcripts.parquet \
      --cell-boundaries section/cell_boundaries.parquet \
      --nucleus-boundaries section/nucleus_boundaries.parquet \
      --out-dir section_out --no-show-sample
    ```

!!! info "全切片实测资源参考"
    在 [10x Genomics Atera](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-breast-cancer) 全切片（**168,236 个细胞**、**479,345,287 条转录本**，共 23,713,544 个 MetaSpot，`streaming` 档位）上，使用单张 24 GB CUDA 显卡运行耗时约 7 小时 13 分钟，宿主内存峰值约 256 GiB。正式全量运行前建议先用代表性子集估算内存与磁盘空间。

## 验证输出完整性

1. 检查 `section_out/run_manifest.json` 中 `status` 是否为 `completed`，核对保留的转录本数和细胞数是否符合预期。
2. 查看输出目录下的 `intermediate_results/execution_plan.json`（`exact`、`sampled` 或 `streaming`；超过 `execution.sharded_min_transcripts` 会自动启用全细胞分片流水线）。
3. 启用 `streaming` 分片输出时，确认 `final_data_dataset/` 目录下同时存在 `manifest.json` 和 `_SUCCESS` 标记文件；每个细胞的所有转录本严格落在同一分片内，读取时只读分片目录或单表之一，避免重复计数。

[查看全切片展示图与复现脚本 →](gallery.md#replot-the-whole-section)

## 断点续跑（Resume）

保持输入文件路径与 `--out-dir` 不变，先在原命令后加上 `--dry-run-diff` 预览哪些阶段需要重算，确认无误后去掉该参数即可继续运行。默认策略会自动检测配置与输入变更影响范围：

| 任务 | 命令行参数 |
| --- | --- |
| 复用上游结果仅重跑注释 | `--resume-from annotate` |
| 忽略检查点从头重跑 | `--no-resume` |
| 不保存中间检查点文件 | `--no-save-intermediate` |
| 打印内部各步骤实时耗时 | `--internal-progress` |
| 关闭输入文件前 5 行预览 | `--no-show-sample` |
| 使用自定义参考注释表 | `--gold-data reference.csv` |

各参数与变更指纹机制详见 [断点续跑策略](configuration.md#change-impact-and-resume) 与 [参考基因设置](configuration.md#reference)。

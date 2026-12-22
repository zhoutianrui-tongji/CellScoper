# 大规模运行

## 准备整张切片运行

建议先跑通 [自带 1,000 细胞示例](gallery.md#try-the-smaller-tutorial) 确认环境无误。运行整张组织切片时，将三张 [输入表](inputs.md) 导出到 `section/` 目录，并确保所有视野间的 `cell_id` 全局唯一、转录本与边界多边形使用同一套坐标系。

[运行档位（execution profile）](configuration.md#execution) 会根据实际切分出的 MetaSpot 数量自动选择。超大切片下，可以通过 `module5.lens_spots_per_epoch` 限定 LENS 每个训练轮次随机采样的 MetaSpot 上限。转录本超过 `execution.sharded_min_transcripts` 的 Parquet 输入会自动按整细胞分片运行。保存配置为 `section.yaml` 后执行：

=== "`section.yaml`"

    ```yaml
    module5:
      lens_spots_per_epoch: 1000000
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
    在 [10x Genomics Atera](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-breast-cancer) 全切片的历史运行中（**168,236 个细胞**、**479,345,287 条转录本**，共 23,713,544 个 MetaSpot，`streaming` 档位），使用单张 24 GB CUDA 显卡运行耗时约 7 小时 13 分钟，宿主内存峰值约 256 GiB。正式全量运行前建议先用代表性子集估算内存与磁盘空间。

## 验证输出完整性

1. 检查 `section_out/run_manifest.json` 中 `status` 是否为 `completed`，核对保留的转录本数和细胞数是否符合预期。
2. 查看输出目录下的 `intermediate_results/execution_plan.json`（`exact`、`sampled` 或 `streaming`；超过 `execution.sharded_min_transcripts` 的 Parquet 输入会自动启用全细胞分片流水线）。
3. 分片运行把转录本写到 `final_data_dataset/`（不写 `final_data.parquet`），确认该目录下同时存在 `_manifest.json` 和 `_SUCCESS`；每个细胞的转录本落在同一个文件内，`pandas.read_parquet` 可直接读取整个目录。

[查看全切片展示图与复现脚本 →](gallery.md#replot-the-whole-section)

## 断点续跑 { #resume-a-run }

保持输入文件和输出目录不变，重新执行原命令即可续跑。分片运行单独记录已完成的步骤。指定起始阶段的 `--resume-from` 和下方的阶段预览只适用于非分片运行。

!!! warning "预览会改写运行记录"
    `--dry-run-diff` 会预览重跑阶段，同时覆盖 `run_manifest.json` 和 `effective_params.yaml`。如需保留原记录，请先备份这两个文件。正式运行时去掉该参数。

| 任务 | 命令行参数 |
| --- | --- |
| 复用上游结果仅重跑注释 | `--resume-from annotate` |
| 忽略检查点从头重跑 | `--no-resume` |
| 不保存中间检查点文件 | `--no-save-intermediate` |
| 打印内部各步骤实时耗时 | `--internal-progress` |
| 关闭输入文件前 5 行预览 | `--no-show-sample` |

变更指纹机制详见 [断点续跑](configuration.md#change-impact-and-resume)；自定义 [参考证据表](configuration.md#reference) 用 `annotation.evidence_table_file`。

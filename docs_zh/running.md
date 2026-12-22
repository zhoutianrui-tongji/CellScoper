# 大规模运行

## 运行整张切片

整张切片和小样本使用同一条命令。CellScoper 会根据数据大小自动调整训练方式和内存用量。

```bash
cellscoper \
  --spatial section/spatial_transcripts.parquet \
  --cell-boundaries section/cell_boundaries.parquet \
  --nucleus-boundaries section/nucleus_boundaries.parquet \
  --out-dir section_out
```

运行前先核对 [输入表](inputs.md)：

- 不同视野（FOV）之间的 `cell_id` 没有重复。
- 转录本与两组多边形使用同一套坐标系。
- 转录本表使用 Parquet 格式。超过 6 亿条转录本的切片会自动分批处理，不必一次装进内存。

!!! info "耗时与内存"
    一张完整的 [Atera 乳腺癌切片](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-breast-cancer)（168,236 个细胞、4.79 亿条转录本）在单张 24 GB 显卡上运行约 7 小时 13 分钟，内存峰值约 256 GiB。该数据由较早版本测得。

## 检查结果

打开 `section_out/run_manifest.json`，`status` 为 `completed` 表示运行完成。再看 `OUTPUT_GUIDE.md` 中保留的细胞数和转录本数。

如果切片是分批处理的，转录本会写在 `final_data_dataset/` 文件夹里，不再写 `final_data.parquet`。`pandas.read_parquet` 可以直接读取整个文件夹。

[看一张完整切片：从组织到单个分子 →](gallery.ipynb)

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

变更指纹机制详见 [断点续跑](configuration.md#change-impact-and-resume)；自定义 [参考证据表](annotation.md#reference) 用 `annotation.evidence_table_file`。

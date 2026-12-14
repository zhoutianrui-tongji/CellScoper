# 快速开始

CellScoper 建议在 Linux、Conda 与 Python 3.9 及以上环境中运行。LENS 表示学习推荐配备 NVIDIA CUDA GPU（尤其是大样本运行）；已发表尺度验证在 Rocky Linux 9.4 与 24 GB 显存 GPU 上完成。

## 安装 CellScoper

```bash
git clone https://github.com/zhoutianrui-tongji/CellScoper.git
cd CellScoper
conda create -n cellscoper-env python=3.11
conda activate cellscoper-env
python -m pip install -e .
cellscoper --version
cellscoper --help
```

`pip install -e .` 会根据 [requirements.txt](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/requirements.txt) 安装依赖。安装后可以用 `python -c "import torch; print(torch.cuda.is_available())"` 确认 PyTorch 是否已正常识别 GPU。

## 体验自带示例数据

克隆仓库后无需额外下载数据，直接参考 [Atera 示例教程](gallery.md#try-the-smaller-tutorial)，即可用内置数据完成 32 细胞快速检查或 1,000 细胞完整发现分析。

## 运行一个样本

下面命令直接运行仓库内置的 1,000 细胞 Atera 子集，也可以把路径替换成你自己的 [CSV 或 Parquet 输入文件](inputs.md)。

```bash
cellscoper \
  --spatial examples/atera/spatial_transcripts.parquet \
  --cell-boundaries examples/atera/cell_boundaries.parquet \
  --nucleus-boundaries examples/atera/nucleus_boundaries.parquet \
  --out-dir sample_out
```

不同样本请使用独立的输出目录。如需调整默认设置，可通过 `--config settings.yaml` 传入需要覆盖的 [配置项](configuration.md)。

## 检查运行结果

运行结束后打开 `sample_out/OUTPUT_GUIDE.md` 核对保留的细胞和转录本总数，再查看 `sample_out/figures/` 里的诊断图以及验证报告 `evidence_annotation_report.json`。

## CPU 容器运行

仓库自带 `Dockerfile`，可在无 GPU 环境中构建容器并在挂载目录下读写文件（每个任务请指定独立输出目录）：

```bash
docker build -t cellscoper:cpu .
docker run --rm cellscoper:cpu --version
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/work" cellscoper:cpu \
  --spatial examples/atera/spatial_transcripts.parquet \
  --cell-boundaries examples/atera/cell_boundaries.parquet \
  --nucleus-boundaries examples/atera/nucleus_boundaries.parquet \
  --out-dir container_out
```

容器内默认为 CPU 版 PyTorch，适合快速功能测试；正式大样本发现分析请使用上方原生 GPU 环境。

## 常见问题排查

- **PyTorch 仅使用 CPU（`torch.cuda.is_available()` 返回 `False`）**：请在 `cellscoper-env` 中按本机驱动版本重新安装对应 CUDA 版本的 [PyTorch](https://pytorch.org/get-started/locally/)。
- **预处理后剩余细胞数为 0**：检查三张表的 `cell_id` 是否完全一致（留意字符串与整数类型差异、前导零和样本后缀）。
- **所有 MetaSpot 的 `meta-domain` 均为 `-1`**：样本过小或转录本过浅时可能无法通过双半细胞重复性检验，建议改用更大的组织区域或深度更高的细胞集合。

[查看结果解读指南 →](outputs.md){ .md-button .md-button--primary }

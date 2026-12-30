# 安装与快速开始

CellScoper 建议在 Linux、Conda 与 Python 3.9 至 3.14 环境中运行。LENS 表示学习推荐配备 NVIDIA CUDA GPU（尤其是大样本运行）；参考全切片基准测试在 Rocky Linux 9.4 与 24 GB 显存 GPU 上完成。

## 安装与运行 { #install-cellscoper }

在终端下载仓库，进入根目录后选择一种安装方式。

```bash
git clone https://github.com/zhoutianrui-tongji/CellScoper.git
cd CellScoper
```

=== "Conda（GPU，推荐）"

    ```bash
    conda create -n cellscoper-env python=3.11
    conda activate cellscoper-env
    python -m pip install -e .
    cellscoper --version
    ```

    检查 PyTorch 能否使用 GPU：

    ```bash
    python -c "import torch; print(torch.cuda.is_available())"
    ```

    如果电脑有 GPU 却显示 `False`，请[安装与驱动匹配的 PyTorch](#pytorch-cpu-only)。否则程序会改用 CPU 继续运行，训练时间会长很多。

    在仓库根目录直接运行自带的 1,000 细胞 Atera 子集（也可替换为自己的 [CSV 或 Parquet 输入文件](inputs.md)）：

    ```bash
    cellscoper \
      --spatial examples/atera/spatial_transcripts.parquet \
      --cell-boundaries examples/atera/cell_boundaries.parquet \
      --nucleus-boundaries examples/atera/nucleus_boundaries.parquet \
      --out-dir sample_out
    ```

=== "Docker（CPU）"

    从仓库根目录构建镜像。容器默认挂载当前工作目录并使用 CPU 版 PyTorch（适合快速功能校验；正式大样本发现分析请使用上方原生 GPU 环境）：

    ```bash
    docker build -t cellscoper:cpu .
    docker run --rm cellscoper:cpu --version
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/work" cellscoper:cpu \
      --spatial examples/atera/spatial_transcripts.parquet \
      --cell-boundaries examples/atera/cell_boundaries.parquet \
      --nucleus-boundaries examples/atera/nucleus_boundaries.parquet \
      --out-dir sample_out
    ```

??? note "安装固定版本"
    如需用同一版本重复分析，可以按标签安装某个[发布版本](https://github.com/zhoutianrui-tongji/CellScoper/releases)。这种方式只安装程序，不含示例数据：

    ```bash
    python -m pip install "git+https://github.com/zhoutianrui-tongji/CellScoper.git@v1.3.2"
    ```

    `cellscoper --version` 显示已安装的版本，`run_manifest.json` 记录每次运行所用的版本。

!!! info "预计安装和运行时间"
    全新 Conda 安装在下载速度 7 MB/s 时约需 11 分钟，大部分时间用于下载 PyTorch 及其 CUDA 库，占用 6.4 GB 磁盘空间。

    1,000 细胞示例（280 万条转录本）在 NVIDIA RTX 3090（24 GB）上约需 5 分钟；32 细胞的 Notebook 校验用 CPU 约需 1 分钟。

!!! tip "内置示例与测试版本"
    仓库 `examples/atera/` 已自带 1,000 细胞 Atera 示例数据。若只想用 CPU 验证安装，可打开 [看看一个细胞的内部](tutorial.ipynb) 这个 notebook，把 `quick` 设为 `True`（32 细胞模式）。最低依赖版本见 [requirements.txt](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/requirements.txt)，测试环境的版本见 [requirements-tested.txt](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/requirements-tested.txt)。

## 检查运行结果

不同样本请使用独立的输出目录。如需覆盖默认参数，可通过 `--config settings.yaml` 传入需要改动的 [配置项](configuration.md)。

运行完成后打开 `sample_out/OUTPUT_GUIDE.md` 核对保留的细胞和转录本总数，再检查 `sample_out/figures/` 下的诊断图以及 `evidence_annotation_report.json` 验证报告。

## 常见问题排查

<a id="pytorch-cpu-only"></a>

??? question "PyTorch 仅使用 CPU（`torch.cuda.is_available()` 返回 `False`）"
    pip 会安装最新版 PyTorch，它需要的 NVIDIA 驱动可能比本机的新。请在 `cellscoper-env` 中安装测试过的版本（基于 CUDA 12.4）：

    ```bash
    python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
    ```

    该版本在驱动 560.28（CUDA 12.6）和 Python 3.11 上可用。`nvidia-smi` 会显示本机驱动版本及其支持的最高 CUDA 版本；其他驱动请从 [PyTorch](https://pytorch.org/get-started/previous-versions/) 选择对应版本。装好后重新检查 GPU，应显示 `True`。

??? question "报错 `No cell_id is present in all three tables`"
    三张表没有共同的细胞编号。报错会列出每张表的编号示例，请改成完全一致：留意样本前缀或后缀、前导零，以及被存成小数的编号（`12.0` 与 `12`）。

??? question "报错 `... do not share the coordinate system of the transcripts`"
    轮廓与转录本的坐标对不上。报错会列出同一个细胞的转录本和轮廓各自的位置。如果数值相差固定倍数，说明有的表用像素、有的表用 µm，请统一换算成 [µm](inputs.md)；如果 x 和 y 正好互换，请交换那张表的两列。

??? question "报错 `None of the ... measured genes is in the reference for structure labels`"
    没有一个基因能在参考证据库中找到，通常是因为 `feature_name` 填的是 Ensembl 编号，请[换成基因符号](inputs.md#gene-names)。如果只需要 MetaDomain、不需要结构标签，可在 `--config` 文件中设置 `annotation.enable: false`。

??? question "结果中的细胞比预期少"
    每个细胞都需要有转录本、细胞轮廓和细胞核轮廓。日志中的 `Cells kept` 一行会写明保留了多少细胞，以及多少细胞缺少轮廓。

??? question "所有 MetaSpot 的 `meta-domain` 均为 `-1`"
    样本过小或转录本过浅时可能无法通过双半细胞重复性检验，建议改用更大的组织区域或深度更高的细胞集合。

[运行自己的 Xenium 数据 →](xenium.ipynb){ .md-button .md-button--primary } [查看结果解读指南 →](outputs.md){ .md-button }

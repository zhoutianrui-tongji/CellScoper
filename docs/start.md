# Installation & quickstart

Use Linux with Conda and Python 3.9 to 3.14. A CUDA GPU is recommended for LENS, especially for large samples. Reference whole-section benchmarks ran on Rocky Linux 9.4 with a 24 GB GPU.

## Install and run { #install-cellscoper }

Clone the repository, then choose one installation method from its root directory.

```bash
git clone https://github.com/zhoutianrui-tongji/CellScoper.git
cd CellScoper
```

=== "Conda (GPU, recommended)"

    ```bash
    conda create -n cellscoper-env python=3.11
    conda activate cellscoper-env
    python -m pip install -e .
    cellscoper --version
    ```

    Check that PyTorch can use the GPU:

    ```bash
    python -c "import torch; print(torch.cuda.is_available())"
    ```

    If a GPU computer prints `False`, [install a PyTorch build that matches its driver](#pytorch-cpu-only). Otherwise the run continues on the CPU and training takes much longer.

    Run the bundled 1,000-cell Atera subset from the repository root (or replace the paths with your own [CSV or Parquet files](inputs.md)):

    ```bash
    cellscoper \
      --spatial examples/atera/spatial_transcripts.parquet \
      --cell-boundaries examples/atera/cell_boundaries.parquet \
      --nucleus-boundaries examples/atera/nucleus_boundaries.parquet \
      --out-dir sample_out
    ```

=== "Docker (CPU)"

    Build from the checkout. The container mounts your current directory and uses CPU-only PyTorch (best for installation checks and small tests; use a native GPU environment for full discovery runs):

    ```bash
    docker build -t cellscoper:cpu .
    docker run --rm cellscoper:cpu --version
    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/work" cellscoper:cpu \
      --spatial examples/atera/spatial_transcripts.parquet \
      --cell-boundaries examples/atera/cell_boundaries.parquet \
      --nucleus-boundaries examples/atera/nucleus_boundaries.parquet \
      --out-dir sample_out
    ```

??? note "Install a fixed version"
    To repeat an analysis with the same version, install a [release](https://github.com/zhoutianrui-tongji/CellScoper/releases) by its tag. This installs the program without the example data:

    ```bash
    python -m pip install "git+https://github.com/zhoutianrui-tongji/CellScoper.git@v1.3.2"
    ```

    `cellscoper --version` prints the installed version, and `run_manifest.json` records the version of each run.

!!! info "Expected install and run time"
    A new Conda installation takes about 11 minutes at a download speed of 7 MB/s, most of it for PyTorch and its CUDA libraries, and uses 6.4 GB of disk space.

    The 1,000-cell example (2.8 million transcripts) takes about 5 minutes on an NVIDIA RTX 3090 (24 GB). The 32-cell notebook check takes about 1 minute on CPU.

!!! tip "Example data and tested versions"
    The repository includes the 1,000-cell Atera dataset in `examples/atera/`. For a quick 32-cell CPU check, set `quick = True` in the notebook [Inside a cell](tutorial.ipynb). Minimum versions are listed in [requirements.txt](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/requirements.txt). See [requirements-tested.txt](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/requirements-tested.txt) for a tested environment.

## Check the run

Use a separate output directory for each sample. To override defaults, pass `--config settings.yaml` with only the [parameters](configuration.md) you want to change.

Once finished, open `sample_out/OUTPUT_GUIDE.md` to review cell and transcript totals, inspect diagnostic plots in `sample_out/figures/`, and check `evidence_annotation_report.json` before comparing structures.

## Troubleshooting

<a id="pytorch-cpu-only"></a>

??? question "PyTorch uses CPU only (`torch.cuda.is_available()` is `False`)"
    pip installs the latest PyTorch, which may need a newer NVIDIA driver than yours. Inside `cellscoper-env`, install the tested version, built for CUDA 12.4:

    ```bash
    python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
    ```

    This version works with driver 560.28 (CUDA 12.6) and Python 3.11. `nvidia-smi` shows your driver and the highest CUDA version it supports. For other drivers, choose a build from [PyTorch](https://pytorch.org/get-started/previous-versions/). Then repeat the GPU check; it should print `True`.

??? question "`No cell_id is present in all three tables`"
    The message shows example IDs from each table. Make them identical: look for sample prefixes or suffixes, leading zeros, and IDs saved as decimals (`12.0` instead of `12`).

??? question "`... do not share the coordinate system of the transcripts`"
    The message shows where the transcripts and the outline of one cell lie. If the numbers differ by a constant factor, one table is in pixels and another in µm: convert them all to [µm](inputs.md). If x and y are exchanged, swap the two columns of that table.

??? question "`None of the ... measured genes is in the reference for structure labels`"
    `feature_name` usually holds Ensembl IDs in this case. [Convert them to gene symbols](inputs.md#gene-names). To find MetaDomains without structure labels, set `annotation.enable: false` in the `--config` file.

??? question "Fewer cells than expected in the results"
    A cell needs transcripts, a cell outline and a nucleus outline. The `Cells kept` line in the log says how many cells were kept and how many lack an outline.

??? question "All MetaSpots have `meta-domain = -1`"
    Very small or shallow subsets may not pass split-half reproducibility. Try a larger tissue region or cells with higher transcript depth.

[Run your own Xenium data →](xenium.ipynb){ .md-button .md-button--primary } [Read the results →](outputs.md){ .md-button }

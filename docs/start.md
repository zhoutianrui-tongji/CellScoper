# Get started

Use Linux with Conda and Python 3.9 or newer. A CUDA GPU is recommended for LENS, especially for large samples. The original runs used Rocky Linux 9.4 and a 24 GB GPU.

## Install CellScoper

```bash
git clone https://github.com/zhoutianrui-tongji/CellScoper.git
cd CellScoper
conda create -n cellscoper-env python=3.11
conda activate cellscoper-env
python -m pip install -e .
cellscoper --version
cellscoper --help
```

The editable install reads the dependencies from [requirements.txt](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/requirements.txt). Check that PyTorch can see your GPU with `python -c "import torch; print(torch.cuda.is_available())"`.

## Try the included data

[Open the Atera tutorial](gallery.md#try-the-smaller-tutorial) for a short CPU check and a 1,000-cell discovery run. No additional data download is required after cloning.

## Run a sample

Use the three included tables for the 1,000-cell teaching subset or substitute your own [CSV or Parquet files](inputs.md).

```bash
cellscoper \
  --spatial examples/atera/spatial_transcripts.parquet \
  --cell-boundaries examples/atera/cell_boundaries.parquet \
  --nucleus-boundaries examples/atera/nucleus_boundaries.parquet \
  --out-dir sample_out
```

Use a separate output directory for each sample. To change defaults, add `--config settings.yaml` with just the [parameters](configuration.md) you want to change.

## Check the run

Open `sample_out/OUTPUT_GUIDE.md` and check the cell and transcript totals. Inspect the figures in `sample_out/figures/` and the validation report before comparing structures.

[Read the results →](outputs.md){ .md-button .md-button--primary }

## CPU container

Build from the checkout. The container reads and writes files under the mounted working directory. Use a separate output directory to keep each run independent.

```bash
docker build -t cellscoper:cpu .
docker run --rm cellscoper:cpu --version
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/work" cellscoper:cpu \
  --spatial examples/atera/spatial_transcripts.parquet \
  --cell-boundaries examples/atera/cell_boundaries.parquet \
  --nucleus-boundaries examples/atera/nucleus_boundaries.parquet \
  --out-dir container_out
```

The image uses CPU-only PyTorch. For a full discovery run on a GPU, use the native installation above.

## Troubleshooting

- **PyTorch uses CPU only (`torch.cuda.is_available()` is `False`)**: reinstall the CUDA build matching your driver from [PyTorch](https://pytorch.org/get-started/locally/) inside `cellscoper-env`.
- **Zero cells remain after preprocessing**: verify that `cell_id` values match identically across all three tables (check string vs. integer types, leading zeros, and sample suffixes).
- **All MetaSpots have `meta-domain = -1`**: very small or shallow subsets may not pass split-half reproducibility; try a larger tissue region or more transcripts per cell.

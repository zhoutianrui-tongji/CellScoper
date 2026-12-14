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

## Run a sample

Supply your own [three input tables](inputs.md). The example uses CSV files in a local `sample/` directory. Replace each path with the corresponding CSV or Parquet file.

```bash
cellscoper \
  --spatial sample/spatial_transcripts.csv \
  --cell-boundaries sample/cell_boundaries.csv \
  --nucleus-boundaries sample/nucleus_boundaries.csv \
  --out-dir sample_out
```

Use a separate output directory for each sample. To change defaults, add `--config settings.yaml` with just the [parameters](configuration.md) you want to change.

## Check the run

Open `sample_out/OUTPUT_GUIDE.md` and check the cell and transcript totals. Inspect the figures in `sample_out/figures/` and the validation report before comparing structures.

[Read the results →](outputs.md){ .md-button .md-button--primary }

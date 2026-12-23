<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/CellScoper-logo-dark.svg">
    <img src="docs/brand/CellScoper-logo-light.svg" alt="CellScoper" width="400">
  </picture>
</h1>

[![Release](https://img.shields.io/github/v/release/zhoutianrui-tongji/CellScoper)](https://github.com/zhoutianrui-tongji/CellScoper/releases) [![License](https://img.shields.io/badge/license-MIT-0D9488)](LICENSE) [![Python](https://img.shields.io/badge/python-3.9%E2%80%933.14-1D4ED8)](pyproject.toml)

[Documentation](https://zhoutianrui-tongji.github.io/CellScoper/) · [中文文档](https://zhoutianrui-tongji.github.io/CellScoper/zh/) · [Installation](https://zhoutianrui-tongji.github.io/CellScoper/start/) · [Gallery](https://zhoutianrui-tongji.github.io/CellScoper/gallery/) · [Results](https://zhoutianrui-tongji.github.io/CellScoper/outputs/) · [Citation](CITATION.cff)

CellScoper discovers subcellular domains from RNA positions in segmented cells. It learns recurring spatial patterns without reference labels, then uses marker genes to annotate known structures and checks those labels against held-out markers.

The pipeline takes transcript coordinates, cell boundaries and nuclear boundaries. It has been used with 10x Xenium, Atera and CosMx data.

## Workflow

![CellScoper workflow from individual transcripts to structure labels and MetaDomains](docs/cellscoper_overview.png)

*CellScoper groups nearby transcripts into connected MetaSpots (Step 1), learns GE and LENS representations without labels (Step 2), then annotates known structures and discovers MetaDomains (Step 3).*

## Documentation

For installation instructions, whole-section examples and a complete usage guide, see the [CellScoper documentation](https://zhoutianrui-tongji.github.io/CellScoper/) ([中文版](https://zhoutianrui-tongji.github.io/CellScoper/zh/)).

- [Get started](https://zhoutianrui-tongji.github.io/CellScoper/start/) with a Linux environment and your first sample.
- [Explore the workflow](https://zhoutianrui-tongji.github.io/CellScoper/workflow/) from MetaSpots to validated structure labels.
- **Have your own data? Start with [From a Xenium folder to a result](https://zhoutianrui-tongji.github.io/CellScoper/xenium/)**: filter, run, check what you can trust, and compare cell types.
- More examples: [look inside a cell](https://zhoutianrui-tongji.github.io/CellScoper/tutorial/), [add structures to a Scanpy, Squidpy or Seurat analysis](https://zhoutianrui-tongji.github.io/CellScoper/single-cell/) and [zoom from a whole section of 168,236 cells to single molecules](https://zhoutianrui-tongji.github.io/CellScoper/gallery/).
- [Prepare Xenium or CosMx files](https://zhoutianrui-tongji.github.io/CellScoper/inputs/), and look up [commands and functions](https://zhoutianrui-tongji.github.io/CellScoper/reference/).
- [Configure a run](https://zhoutianrui-tongji.github.io/CellScoper/configuration/) or [resume a large analysis](https://zhoutianrui-tongji.github.io/CellScoper/running/).

## Quick start

Install CellScoper on Linux with Conda:

```bash
git clone https://github.com/zhoutianrui-tongji/CellScoper.git
cd CellScoper
conda create -n cellscoper-env python=3.11
conda activate cellscoper-env
python -m pip install -e .
```

The [installation guide](https://zhoutianrui-tongji.github.io/CellScoper/start/) covers Docker and GPU setup.

Run the included 1,000-cell example from the repository root (about 5 minutes on a 24 GB GPU), or try the [32-cell notebook](examples/README.md) on CPU:

```bash
cellscoper \
  --spatial examples/atera/spatial_transcripts.parquet \
  --cell-boundaries examples/atera/cell_boundaries.parquet \
  --nucleus-boundaries examples/atera/nucleus_boundaries.parquet \
  --out-dir sample_out
```

Open `sample_out/OUTPUT_GUIDE.md` for a summary of your run. The [results guide](https://zhoutianrui-tongji.github.io/CellScoper/outputs/) explains how to inspect domains, check marker support and compare RNA shares across cells.

## Support

[Open an issue](https://github.com/zhoutianrui-tongji/CellScoper/issues/new/choose) with your version, platform and a minimal example.

## Citation and license

If you use CellScoper in your research, please cite the [software release](CITATION.cff). CellScoper is available under the [MIT License](LICENSE).

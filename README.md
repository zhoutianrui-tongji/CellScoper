<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/CellScoper-logo-dark.svg">
    <img src="docs/brand/CellScoper-logo-light.svg" alt="CellScoper" width="400">
  </picture>
</h1>

[![Release](https://img.shields.io/github/v/release/zhoutianrui-tongji/CellScoper)](https://github.com/zhoutianrui-tongji/CellScoper/releases) [![License](https://img.shields.io/badge/license-MIT-0D9488)](LICENSE) [![Python](https://img.shields.io/badge/python-3.9%2B-1D4ED8)](pyproject.toml)

[Documentation](https://zhoutianrui-tongji.github.io/CellScoper/) · [中文文档](https://zhoutianrui-tongji.github.io/CellScoper/zh/) · [Installation](https://zhoutianrui-tongji.github.io/CellScoper/start/) · [Gallery](https://zhoutianrui-tongji.github.io/CellScoper/gallery/) · [Results](https://zhoutianrui-tongji.github.io/CellScoper/outputs/) · [Citation](CITATION.cff)

CellScoper discovers subcellular domains from RNA positions in segmented cells. It learns recurring spatial patterns without reference labels, then uses marker genes to annotate known structures and checks those labels against held-out markers.

The pipeline takes transcript coordinates, cell boundaries and nuclear boundaries. It has been used with 10x Xenium, Atera and CosMx data.

## Workflow

![CellScoper workflow from individual transcripts to per-cell structure measurements](docs/cellscoper_overview.png)

*CellScoper constructs spatially connected MetaSpots (a), learns label-free GE and LENS representations (b), annotates structures and discovers MetaDomains (c), and summarizes cell × structure composition and shifts across cell cycle or hypoxia (d).*

## Documentation

For installation instructions, whole-section examples and a complete usage guide, see the [CellScoper documentation](https://zhoutianrui-tongji.github.io/CellScoper/) ([中文版](https://zhoutianrui-tongji.github.io/CellScoper/zh/)).

- [Get started](https://zhoutianrui-tongji.github.io/CellScoper/start/) with a Linux environment and your first sample.
- [Explore the workflow](https://zhoutianrui-tongji.github.io/CellScoper/workflow/) from MetaSpots to validated structure labels.
- [Whole-section gallery](https://zhoutianrui-tongji.github.io/CellScoper/gallery/) showing 168,236 cells and 479M transcripts.
- [Configure a run](https://zhoutianrui-tongji.github.io/CellScoper/configuration/) or [resume a large analysis](https://zhoutianrui-tongji.github.io/CellScoper/running/).

## Quick start

After [installation](https://zhoutianrui-tongji.github.io/CellScoper/start/), run from the repository root with the included 1,000-cell example (`examples/atera/`, CUDA GPU recommended), or try the [32-cell notebook](examples/discovery.ipynb) on CPU.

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

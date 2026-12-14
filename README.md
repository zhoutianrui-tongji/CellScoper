<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/CellScoper-logo-dark.png">
    <img src="docs/brand/CellScoper-logo-light.png" alt="CellScoper" width="400">
  </picture>
</h1>

[![Release](https://img.shields.io/github/v/release/zhoutianrui-tongji/CellScoper)](https://github.com/zhoutianrui-tongji/CellScoper/releases) [![License](https://img.shields.io/badge/license-MIT-0D9488)](LICENSE) [![Python](https://img.shields.io/badge/python-3.9%2B-1D4ED8)](pyproject.toml)

[Documentation](https://zhoutianrui-tongji.github.io/CellScoper/) · [Installation](https://zhoutianrui-tongji.github.io/CellScoper/start/) · [Input tables](https://zhoutianrui-tongji.github.io/CellScoper/inputs/) · [Results](https://zhoutianrui-tongji.github.io/CellScoper/outputs/) · [Citation](CITATION.cff)

CellScoper discovers subcellular domains from RNA positions in segmented cells. It learns recurring spatial patterns without reference labels, then uses marker genes to annotate known structures and checks those labels against held-out markers.

The pipeline takes transcript coordinates, cell boundaries and nuclear boundaries. It has been used with 10x Xenium, Atera and CosMx data.

## Whole-section analysis

CellScoper mapped **479 million transcripts across 168,236 cells** in one human breast cancer section. The tissue map shows the share of each cell’s MetaSpots assigned to a domain. The close-ups compare reference-free domains and marker-based labels in the same 44 × 44 µm field.

[![Atera breast cancer section and matched views of RNA domains and structure labels](docs/atera-section.png)](docs/atera-section.png)

[Explore the whole-section results and field selection](docs/gallery.md) · [Run a whole section](docs/running.md)

*Derived from [10x Genomics Atera FFPE human breast cancer](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-breast-cancer), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

## Workflow

![CellScoper workflow from individual transcripts to per-cell structure measurements](docs/cellscoper_overview.png)

*CellScoper groups nearby transcripts into MetaSpots, discovers recurring MetaDomains and reports structure measurements for each cell. Cells and plots are schematic. Organelle illustrations adapted from [Servier Medical Art](https://smart.servier.com/) under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).*

## Documentation

For installation instructions and a complete usage guide, see the [CellScoper documentation](https://zhoutianrui-tongji.github.io/CellScoper/).

- [Get started](https://zhoutianrui-tongji.github.io/CellScoper/start/) with a Linux environment and your first sample.
- [Explore the workflow](https://zhoutianrui-tongji.github.io/CellScoper/workflow/) from MetaSpots to validated structure labels.
- [Configure a run](https://zhoutianrui-tongji.github.io/CellScoper/configuration/) or [resume a large analysis](https://zhoutianrui-tongji.github.io/CellScoper/running/).

## Quick start

After [installation](https://zhoutianrui-tongji.github.io/CellScoper/start/), run from the repository root. For a short CPU check, use the [32-cell notebook](examples/discovery.ipynb). The command below uses all 1,000 example cells. We recommend a CUDA GPU.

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

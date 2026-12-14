<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/CellScoper-logo-dark.png">
    <img src="docs/brand/CellScoper-logo-light.png" alt="CellScoper" width="400">
  </picture>
</h1>

[Documentation](https://zhoutianrui-tongji.github.io/CellScoper/) · [Installation](https://zhoutianrui-tongji.github.io/CellScoper/start/) · [Input tables](https://zhoutianrui-tongji.github.io/CellScoper/inputs/) · [Results](https://zhoutianrui-tongji.github.io/CellScoper/outputs/) · [Citation](CITATION.cff)

CellScoper discovers subcellular domains from RNA positions in segmented cells. It learns recurring spatial patterns without reference labels, then uses marker genes to annotate known structures and checks those labels against held-out markers.

The pipeline takes transcript coordinates, cell boundaries and nuclear boundaries. It has been used with 10x Xenium, Atera and CosMx data.

![CellScoper workflow from individual transcripts to per-cell structure measurements](docs/cellscoper_overview.png)

*CellScoper groups nearby transcripts into MetaSpots, discovers recurring MetaDomains and reports structure measurements for each cell. Cells and plots are schematic. Organelle illustrations adapted from [Servier Medical Art](https://smart.servier.com/) under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).*

## Documentation

For installation instructions and a complete usage guide, see the [CellScoper documentation](https://zhoutianrui-tongji.github.io/CellScoper/).

- [Get started](https://zhoutianrui-tongji.github.io/CellScoper/start/) with a Linux environment and your first sample.
- [Explore the workflow](https://zhoutianrui-tongji.github.io/CellScoper/workflow/) from MetaSpots to validated structure labels.
- [Configure a run](https://zhoutianrui-tongji.github.io/CellScoper/configuration/) or [resume a large analysis](https://zhoutianrui-tongji.github.io/CellScoper/running/).

## Quick start

After [installation](https://zhoutianrui-tongji.github.io/CellScoper/start/), replace the paths below with your own [CSV or Parquet files](https://zhoutianrui-tongji.github.io/CellScoper/inputs/).

```bash
cellscoper \
  --spatial sample/spatial_transcripts.csv \
  --cell-boundaries sample/cell_boundaries.csv \
  --nucleus-boundaries sample/nucleus_boundaries.csv \
  --out-dir sample_out
```

Open `sample_out/OUTPUT_GUIDE.md` for a summary of your run. The [results guide](https://zhoutianrui-tongji.github.io/CellScoper/outputs/) explains how to inspect domains, check marker support and compare RNA shares across cells.

## Citation and license

If you use CellScoper in your research, please cite the [software release](CITATION.cff). CellScoper is available under the [MIT License](LICENSE).

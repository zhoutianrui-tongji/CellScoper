# Discover domains in breast cancer tissue

The [example notebook](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/examples/discovery.ipynb) follows the same RNA molecules through four views. The input comes from [10x Genomics Atera FFPE human breast cancer](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-breast-cancer). We selected 1,000 cells, retained two-dimensional coordinates and converted the tables to Parquet. The subset and derived figure are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[![RNA positions, MetaSpots, MetaDomains and structure labels for cell jgglfclh-1](atera-gallery.png)](atera-gallery.png)

**Cell jgglfclh-1** contains 3,909 retained transcripts. The solid line outlines the cell and the dotted line outlines its nucleus. Some points lie beyond the supplied polygon. Open the image for a larger view.

- **RNA positions** show the retained transcripts after preprocessing.
- **MetaSpots** group neighboring transcripts into local patches. Colors repeat.
- **MetaDomains** show patterns learned across cells without reference labels. Gray marks background.
- **Structure labels** use reference genes. The colors and names in this panel are independent of the domain IDs.

The notebook chooses a cell with the most distinct non-background domains, breaking ties by proximity to the 75th percentile of RNA depth and then by cell ID. The illustration favors visible domains. Use the full sample to assess frequency.

## Results across 1,000 cells

Our default run retained 2,695,369 of 2,839,925 transcripts and formed 166,577 MetaSpots. Three domains accounted for 34,260 MetaSpots (20.6%). The other 132,317 were background.

| Domain | MetaSpots |
| --- | ---: |
| MD 0 | 6,423 |
| MD 1 | 14,112 |
| MD 2 | 13,725 |

The separate `lens_count` marker test supported four labels in this sample: nuclear lamina, nuclear speckle, endoplasmic reticulum (ER) and outer mitochondrial membrane (OMM). A domain can span multiple labels. The [results guide](outputs.md) explains how to check support and read RNA shares.

## Reproduce the figure

The figure was generated on Linux with Python 3.9.23, PyTorch 2.8.0 (CUDA 12.8) and these [direct dependency versions](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/examples/gallery-constraints.txt). The constraints describe this run and do not pin transitive dependencies.

Follow [installation](start.md#install-cellscoper), then run these commands from the repository root.

```bash
python -m pip install jupyterlab
jupyter lab examples/discovery.ipynb
```

1. Select the kernel with CellScoper installed. Run all cells with `quick = True` to check the pipeline on 32 cells with two epochs. A result with only background is valid here.
2. Set `quick = False` and run all cells again. This trains on the included 1,000 cells using package defaults. We used a 24 GB RTX 3090. GPU, numerical libraries and package versions can affect domain assignments and the selected cell.
3. Open `examples/discovery_out/gallery.png`. Keep `run_manifest.json` and `params_used.yaml` alongside the image. To replot, set `run_cli = False` with the same mode.

[Prepare your own tables](inputs.md) or [plan a whole-section run](running.md).

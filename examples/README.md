# Examples

| Notebook | What it shows | Needs |
| --- | --- | --- |
| [xenium.ipynb](xenium.ipynb) | **Start here with your own data:** from a Xenium folder to a checked result | the example folder `xenium/` |
| [discovery.ipynb](discovery.ipynb) | Every output up close, and what CellScoper finds without reference genes, in 1,000 breast cancer cells | `plotly` |
| [single_cell.ipynb](single_cell.ipynb) | Structures added to a Scanpy, Squidpy or Seurat analysis | the run from `discovery.ipynb`, `scanpy`, `igraph`, `squidpy` 1.8.2 or later |
| [whole_section.ipynb](whole_section.ipynb) | Showcase: from a whole section to single molecules | a [whole-section run](https://zhoutianrui-tongji.github.io/CellScoper/running/), `plotly` |

The [documentation](https://zhoutianrui-tongji.github.io/CellScoper/xenium/) shows the notebooks with their interactive plots. [whole_section.py](whole_section.py) draws a summary figure from a whole-section run.

## Data

### `xenium/`: human lymph node

The files come from 10x Genomics, [Preview Data: FFPE Human Lymph Node with 5K Pan Tissue and Pathways Panel](https://www.10xgenomics.com/datasets/preview-data-xenium-prime-gene-expression), licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/).

We cut a 500 × 500 µm region (4,949 cells) and kept the layout of a Xenium output folder. `transcripts.parquet` keeps the raw rows of the region, including control probes, low-quality transcripts and transcripts outside cells, and the columns that the notebook uses. The boundary files hold the outlines of the same cells. `cell_types.csv` has the cell type of each cell from the dataset. We compared 400 random windows of about 4,900 cells and took the one with the most RNA per cell among those with at least 250 cells of each compared type.

### `atera/`: human breast cancer

The three tables come from 10x Genomics, [Preview Data: Atera In Situ Gene Expression, FFPE Human Breast Cancer](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-breast-cancer), licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). This license applies to the example data and derived visualizations, separately from the software license.

We sampled 1,000 cells without replacement (seed 42) from 168,333 cells in a processed boundary intersection. The Parquet files retain the original cell IDs, gene names, two-dimensional transcript coordinates and ordered polygon vertices. We omitted the supplied nuclear flags so that CellScoper computes nuclear membership from polygons. This is a teaching subset from one tissue section.

## Run the notebooks

After [installation](https://zhoutianrui-tongji.github.io/CellScoper/start/), open a notebook with the working directory set to `examples/`. In `discovery.ipynb`, the short run (`quick = True`) uses the first 32 distinct IDs in the cell boundary table and two LENS epochs to check installation. The discovery run uses all 1,000 cells with the package defaults. Open `quick_out/OUTPUT_GUIDE.md` for the installation check or `discovery_out/OUTPUT_GUIDE.md` for the full run. Finding no domains in the short run is normal.

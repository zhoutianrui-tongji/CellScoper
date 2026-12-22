# Atera breast cancer example

| Notebook | What it shows | Needs |
| --- | --- | --- |
| [discovery.ipynb](discovery.ipynb) | From RNA positions to structures in 1,000 cells | `plotly` |
| [single_cell.ipynb](single_cell.ipynb) | Structures added to a Scanpy, Squidpy or Seurat analysis | the run from `discovery.ipynb`, `scanpy`, `igraph`, `squidpy` 1.8.2 or later |
| [whole_section.ipynb](whole_section.ipynb) | From a whole section to single molecules | a [whole-section run](https://zhoutianrui-tongji.github.io/CellScoper/running/), `plotly` |

The [documentation](https://zhoutianrui-tongji.github.io/CellScoper/tutorial/) shows the notebooks with their interactive plots. [whole_section.py](whole_section.py) draws a summary figure from a whole-section run.

The three tables in `atera/` come from 10x Genomics, [Preview Data: Atera In Situ Gene Expression, FFPE Human Breast Cancer](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-breast-cancer), licensed under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). This license applies to the example data and derived visualizations, separately from the software license.

We sampled 1,000 cells without replacement (seed 42) from 168,333 cells in a processed boundary intersection. The Parquet files retain the original cell IDs, gene names, two-dimensional transcript coordinates and ordered polygon vertices. We omitted the supplied nuclear flags so that CellScoper computes nuclear membership from polygons. This is a teaching subset from one tissue section.

After [installation](https://zhoutianrui-tongji.github.io/CellScoper/start/), open [the notebook](discovery.ipynb) with the working directory set to `examples/`. The short run (`quick = True`) uses the first 32 distinct IDs in the cell boundary table and two LENS epochs to check installation. The discovery run uses all 1,000 cells with the package defaults. Open `quick_out/OUTPUT_GUIDE.md` for the installation check or `discovery_out/OUTPUT_GUIDE.md` for the full run. Finding no domains in the short run is normal.

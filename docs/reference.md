# Commands & functions

## The `cellscoper` command { #command }

```bash
cellscoper \
  --spatial transcripts.parquet \
  --cell-boundaries cell_boundaries.parquet \
  --nucleus-boundaries nucleus_boundaries.parquet \
  --out-dir sample_out
```

| Option | Meaning |
| --- | --- |
| `--spatial` | Transcript table, CSV or Parquet. Required. See [Input tables](inputs.md). |
| `--cell-boundaries` | Cell outlines. Required. |
| `--nucleus-boundaries` | Nucleus outlines. Required. |
| `--out-dir` | Folder for the results, one per sample. Required. |
| `--config` | YAML file with the [settings](configuration.md) you want to change. |
| `--no-resume` | Start over instead of continuing an earlier run in the same folder. |
| `--resume-from` | Rerun from a stage: `load_inputs`, `preprocess`, `build_anndata`, `annotate` or `write_outputs`. |
| `--dry-run-diff` | Print which stage the next run would start from, without running it. |
| `--no-save-intermediate` | Do not save the checkpoints used to resume. |
| `--no-show-sample` | Do not print the first rows of each input table. |
| `--internal-progress` | Print the steps inside each stage and their timing. |
| `--version`, `--help` | Print the version or the list of options. |

In a notebook, start the command with `!`. [Resume a run](running.md#resume-a-run) explains the stage options.

## `read_structures` { #read-structures }

```python
from cellscoper import read_structures

structures = read_structures("sample_out", min_transcripts=50)
```

Returns an AnnData of cells × supported structures. Each value is the share of the RNA on the structure's side of the cell (nucleus or cytoplasm) that lies in the structure.

| Argument | Meaning |
| --- | --- |
| `out_dir` | Folder of a finished run with annotation. |
| `min_transcripts` | Cells with fewer transcripts on that side get a missing value (`NaN`). Default `50`. |

| Part of the result | Contents |
| --- | --- |
| `obs` | `n_transcripts`, `n_nucleus` and `n_cytoplasm` of each cell. |
| `var` | `side`, `studies_passed`, `held_out_enrichment` with `ci_low` and `ci_high`, and `held_out_passed`. |
| `layers` | `n_transcripts` and `reference_coverage` on the structure's side. |
| `uns["not_supported"]` | Structures that the data did not support. They have no column. |

Used in [From a Xenium folder to a result](xenium.ipynb).

## `plot_cell` { #plot-cell }

```python
from cellscoper import plot_cell

cell = structures.obs_names[0]
plot_cell("sample_out", cell)  # colored by structure
plot_cell("sample_out", cell, gene="FOXA1")  # a gene of this cell, ringed
plot_cell("sample_out", cell, interactive=True)  # Plotly
```

Draws every transcript of one cell, with the cell outline (solid) and the nucleus outline (dotted). Returns Matplotlib axes, or a Plotly figure with `interactive=True`.

| Argument | Meaning |
| --- | --- |
| `out_dir`, `cell_id` | Folder of a finished run, and the cell to draw. |
| `color` | `"structure"` (default), `"metadomain"`, `"metaspot"` or `"rna"`. |
| `gene` | Gene whose molecules get a ring. The cell must contain it. |
| `ax`, `size` | Matplotlib axes to draw in, and the point size (default `3`). |
| `interactive` | `True` gives a zoomable figure with a button for each coloring. Needs `plotly`. |
| `cell_boundaries`, `nucleus_boundaries` | New paths of the outline tables, if you moved them after the run. |

Used in [Inside a cell](tutorial.ipynb).

## Functions for groups of cells { #groups }

Both are in `cellscoper.cell_features`. `groups` is a pandas Series that gives the group of each cell ID, such as `adata.obs["cell_type"]`.

| Function | Input | Result |
| --- | --- | --- |
| `pooled_concentration(table, groups, min_cells=20)` | `cell_structure_features.parquet` | How closely the genes of each structure sit together, per group. Groups with fewer than `min_cells` cells are left out. [Example](outputs.md#pooled-concentration) |
| `gene_structure_composition(points, groups=...)` | `final_data.parquet` | For each gene and group, the fraction of its transcripts with each label, per side. [Example](single-cell.ipynb) |

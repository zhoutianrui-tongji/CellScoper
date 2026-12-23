# Input tables

CellScoper expects three primary tabular inputs (CSV or Parquet, auto-detected), with fixed required columns as below.

!!! tip "10x Xenium compatibility"
    10x Xenium exports (`transcripts.parquet`, `cell_boundaries.parquet`, and `nucleus_boundaries.parquet`) match these column names directly. [Filter the transcript table](#filter-transcripts) before the run, and see [how several nuclei in one cell are handled](#nucleus-boundaries). For CosMx or custom segmentations, rename the columns to match the schema below.

    [Worked example: from a Xenium folder to a result →](xenium.ipynb)

!!! tip "Already have a Scanpy or Seurat object?"
    [Run CellScoper on the same cells and bring the structures back](single-cell.ipynb).

## Transcripts (`--spatial`)

- **Required columns**: `cell_id`, `x_location`, `y_location`, `feature_name`
- **Optional columns**:
    - `z_location`: transcript height in the same unit as `x_location`/`y_location` (e.g. Xenium `transcripts.parquet`). When the column has no missing values, the spatial gene embedding finds neighbours in 3D.
    - `overlaps_nucleus`: values `0/1` or `true/false`. Values are checked on input. Nucleus polygons determine nuclear membership.

```csv
cell_id,x_location,y_location,feature_name
C001,102.3,55.8,ACTB
C001,98.1,60.2,GAPDH
C002,210.0,120.5,TUBB
```

### Filter transcripts { #filter-transcripts }

CellScoper treats every `feature_name` as a gene and uses every row assigned to a retained cell. Remove control features and low-quality transcripts first. For Xenium, keep gene features with a quality value of at least 20, the default threshold of the 10x cell-feature matrix:

```python
import pandas as pd

rna = pd.read_parquet("transcripts.parquet")
rna = rna[rna["is_gene"] & (rna["qv"] >= 20)]
rna.to_parquet("transcripts_filtered.parquet", index=False)
```

??? note "Xenium software before 3.0: no `is_gene` column"
    Take the gene names from the count matrix and read the `.csv.gz` tables of the same output folder:

    ```python
    import pandas as pd
    import scanpy as sc  # pip install scanpy

    genes = sc.read_10x_h5("cell_feature_matrix.h5").var_names
    rna = pd.read_csv("transcripts.csv.gz")
    rna = rna[rna["feature_name"].isin(genes) & (rna["qv"] >= 20)]
    rna.to_parquet("transcripts_filtered.parquet", index=False)
    ```

    Then pass `cell_boundaries.csv.gz` and `nucleus_boundaries.csv.gz` as the two outline tables. `analysis_sw_version` in `experiment.xenium` gives the software version.

## Cell boundaries (`--cell-boundaries`)

- **Required columns**: `cell_id`, `vertex_x`, `vertex_y`
- **Meaning**: each row is one polygon vertex; vertices sharing a `cell_id` are grouped in boundary order (clockwise or counter-clockwise) to form the cell polygon.

```csv
cell_id,vertex_x,vertex_y
C001,90.0,40.0
C001,130.0,40.0
C001,130.0,80.0
C001,90.0,80.0
C002,200.0,100.0
C002,240.0,100.0
C002,240.0,140.0
C002,200.0,140.0
```

## Nucleus boundaries (`--nucleus-boundaries`) { #nucleus-boundaries }

- **Required columns**: `cell_id`, `vertex_x`, `vertex_y`
- **Meaning**: identical schema to cell boundaries; vertices sharing a `cell_id` define the nuclear polygon of that cell.
- **One nucleus per cell**: supply one polygon for each `cell_id`. Vertices from several nuclei under one `cell_id` are joined into a single convex outline, and cytoplasm between the nuclei is counted as nuclear.

??? note "Xenium cells with several nuclei"
    Xenium software 2.0 and later can report several nuclei for one cell. They share a `cell_id` and differ in `label_id`. The file runs as it is, with the nuclei of such a cell joined as described above. If many of your cells are multinucleate or you compare nucleus with cytoplasm, leave these cells out:

    ```python
    import pandas as pd

    nuclei = pd.read_parquet("nucleus_boundaries.parquet")
    one_nucleus = nuclei.groupby("cell_id")["label_id"].transform("nunique") == 1
    nuclei[one_nucleus].to_parquet("nucleus_boundaries_filtered.parquet", index=False)
    ```

    Pass the new file to `--nucleus-boundaries`. Cells without a nucleus polygon are removed from the run.

```csv
cell_id,vertex_x,vertex_y
C001,100.0,50.0
C001,120.0,50.0
C001,120.0,70.0
C001,100.0,70.0
C002,205.0,105.0
C002,225.0,105.0
C002,225.0,125.0
C002,205.0,125.0
```

## Before you run

!!! warning "Verify IDs & coordinate frame"
    - Only cells present in **all three tables** enter preprocessing; check that `cell_id` formats match exactly (including suffixes and leading zeros).
    - Cells without a nucleus polygon are removed, together with their transcripts.
    - Transcript coordinates and both boundary polygon tables must share the exact same coordinate frame and units.
    - Top-5 sampling previews print automatically unless `--no-show-sample` is passed.

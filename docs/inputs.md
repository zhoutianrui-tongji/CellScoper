# Input tables

CellScoper expects three primary tabular inputs (CSV or Parquet, auto-detected), with fixed required columns as below.

!!! tip "10x Xenium compatibility"
    10x Xenium exports (`transcripts.parquet`, `cell_boundaries.parquet`, and `nucleus_boundaries.parquet`) match these column names directly. [Filter the transcript table](#filter-transcripts) before the run, and see [how several nuclei in one cell are handled](#nucleus-boundaries). For other segmentations, rename the columns to match the schema below.

    [Worked example: from a Xenium folder to a result →](xenium.ipynb)

!!! tip "CosMx"
    CosMx exports hold the nuclei as label images. [Convert the export into the three tables](#cosmx) first.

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

### Gene names and species { #gene-names }

`feature_name` should hold gene symbols such as `ACTB`. Convert Ensembl IDs to symbols first, because the [reference](annotation.md#reference) for structure labels uses human gene symbols. Upper and lower case are treated alike, and earlier HGNC symbols and aliases are recognized.

??? note "Mouse and other species"
    Mouse genes are matched to the reference by the same symbol (`Actb` → `ACTB`). In a mouse brain panel of 2,704 genes, 49% are found in the reference, close to the two human examples (49% and 52%). Genes with a different symbol in mouse are not used as markers. The examples in this documentation are human tissue, so check on your own data that a structure passes the [held-out check](outputs.md#which-labels-have-support) before you use its label. MetaDomains do not use the reference.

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

## Prepare CosMx data { #cosmx }

You need two parts of the export: the flat files (`*tx_file.csv` and `*polygons.csv`, also as `.gz`), and the images `CellLabels_F*.tif` and `CompartmentLabels_F*.tif`. In AtoMx, the images belong to the raw files, in the folder `CellStatsDir`. Put both under one folder. The code finds them by name and writes the three input tables.

```bash
python -m pip install scikit-image tifffile
```

```python
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import tifffile
from skimage.measure import find_contours, regionprops

folder = Path("cosmx")  # change: folder with the flat files and the label images
fovs = [59]             # change: start with one or two fields of view
um = 0.12028            # µm per pixel
slide = ["x_global_px", "y_global_px"]

def read(pattern, columns):
    table = ds.dataset(next(folder.rglob(pattern)), format="csv")
    return table.to_table(columns, filter=ds.field("fov").isin(fovs)).to_pandas()

def save(data, x, y, file):
    out = pd.DataFrame({"cell_id": data.cell, x: data.x_global_px * um, y: data.y_global_px * um})
    if "target" in data:
        out["feature_name"] = data.target
    out.to_parquet(file, index=False)
    print(f"{file}: {len(out):,} rows, {out.cell_id.nunique():,} cells")

# Transcripts: assigned to a cell, without control probes
local_px = ["x_local_px", "y_local_px"]
rna = read("*tx_file.csv*", ["fov", "cell", "cell_ID", "target", *local_px, *slide])
probes = ("Negative", "NegPrb", "SystemControl", "FalseCode")
rna = rna[(rna.cell_ID > 0) & ~rna.target.str.startswith(probes)]

# Nucleus outlines: trace the nuclear pixels of each cell in its field of view,
# then move them to slide coordinates
nuclei = []
for fov, spots in rna.groupby("fov"):
    label = tifffile.imread(next(folder.rglob(f"CellLabels_F{fov:03d}.tif")))
    compartment = tifffile.imread(next(folder.rglob(f"CompartmentLabels_F{fov:03d}.tif")))
    local = np.c_[spots[local_px], np.ones(len(spots))]
    to_slide = np.linalg.lstsq(local, spots[slide], rcond=None)[0]
    cell = spots.drop_duplicates("cell_ID").set_index("cell_ID").cell
    for region in regionprops(label * (compartment == 1)):  # 1 = nuclear
        if region.label in cell.index:
            mask = np.pad(region.image, 1).astype(float)
            row, col = max(find_contours(mask, 0.5), key=len).T - 1
            pixels = np.c_[col + region.bbox[1], row + region.bbox[0], np.ones(len(row))]
            outline = pd.DataFrame(pixels @ to_slide, columns=slide)
            nuclei.append(outline.assign(cell=cell[region.label]))

save(rna, "x_location", "y_location", "transcripts.parquet")
save(read("*polygons.csv*", ["cell", *slide]), "vertex_x", "vertex_y", "cell_boundaries.parquet")
save(pd.concat(nuclei), "vertex_x", "vertex_y", "nucleus_boundaries.parquet")
```

Then pass `transcripts.parquet`, `cell_boundaries.parquet` and `nucleus_boundaries.parquet` to the [`cellscoper` command](start.md#install-cellscoper).

- **Tried on public data**: one field of view of the [human pancreas dataset](https://smi-public.objects.liquidweb.services/cosmx-wtx/Pancreas-CosMx-ReadMe.html) gives 3.2 million transcripts in 2,800 cells, 2,712 of them with a nucleus, in under half a minute. Inside or outside the traced nucleus agrees with the `CellComp` column of the export for more than 99.9% of the transcripts. A default run on these tables labels Nuclear Speckle and Mitochondria, and both pass the held-out check.
- **Pixel size**: 0.12028 µm is the value in the ReadMe of that dataset. Check it in yours.
- **Depth**: `z` is a slice number without a physical unit, so the code leaves it out and the run uses x and y.

## Before you run

!!! warning "Verify IDs & coordinate frame"
    - Only cells present in **all three tables** enter preprocessing; check that `cell_id` formats match exactly (including suffixes and leading zeros).
    - Cells without a nucleus polygon are removed, together with their transcripts.
    - Transcript coordinates and both boundary polygon tables must share the exact same coordinate frame and units.
    - Top-5 sampling previews print automatically unless `--no-show-sample` is passed.

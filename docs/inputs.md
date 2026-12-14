# Input tables

CellScoper expects three primary tabular inputs (CSV or Parquet), with required columns as below.

10x Xenium exports (`transcripts.parquet`, `cell_boundaries.parquet`, and `nucleus_boundaries.parquet`) match these column names directly. For CosMx or custom segmentations, rename the columns to the schema below.

## Transcripts table (`--spatial`)
- Required columns: `cell_id`, `x_location`, `y_location`, `feature_name`
- Meaning:
	- `cell_id`: the cell identifier each transcript belongs to
	- `x_location`/`y_location`: transcript coordinates in the same units as the polygon vertices
	- `feature_name`: gene or feature name of the transcript (e.g. `ACTB`)
	- `z_location`: optional transcript height (same unit as x/y, e.g. Xenium
	  `transcripts.parquet`); when present, the spatial gene embedding finds
	  neighbours in 3D, which separates structures better on Atera BRCA.
	- `overlaps_nucleus`: optional. Nuclear membership is inferred from the
	  nucleus polygons; the column is required only with
	  `module1.use_input_nucleus_flags: true` (values `0/1` or `true/false`).

Example rows

```csv
cell_id,x_location,y_location,feature_name
C001,102.3,55.8,ACTB
C001,98.1,60.2,GAPDH
C002,210.0,120.5,TUBB
```

## Cell boundaries (`--cell-boundaries`)
- Required columns: `cell_id`, `vertex_x`, `vertex_y`
- Meaning:
	- Each row is one polygon vertex of a cell boundary; vertices with the same `cell_id` are grouped to form the polygon.
	- Vertex ordering should trace the boundary (clockwise or counter‑clockwise) for each `cell_id`.

Example rows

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

## Nucleus boundaries (`--nucleus-boundaries`)
- Schema identical to cell boundaries: `cell_id`, `vertex_x`, `vertex_y`
- Vertices with the same `cell_id` define the nucleus polygon of that cell.

Example rows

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
- Column names are fixed as above; validation reports missing required columns.
- CSV/Parquet are auto‑detected; top‑5 sampling previews print unless `--no-show-sample`.
- Coordinates should be in the same reference frame for transcripts and boundaries.

Only cells present in all three tables enter preprocessing. Check that identifiers match exactly, including suffixes and leading zeros. The rows above illustrate the format. Use a complete sample for discovery and annotation.

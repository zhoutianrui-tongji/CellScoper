# Input tables

CellScoper expects three primary tabular inputs (CSV or Parquet, auto-detected), with fixed required columns as below.

!!! tip "10x Xenium compatibility"
    10x Xenium exports (`transcripts.parquet`, `cell_boundaries.parquet`, and `nucleus_boundaries.parquet`) match these column names directly. For CosMx or custom segmentations, rename the columns to match the schema below.

## Schema & example rows

=== "Transcripts (`--spatial`)"

    - **Required columns**: `cell_id`, `x_location`, `y_location`, `feature_name`
    - **Optional columns**:
      - `z_location`: transcript height in the same unit as `x_location`/`y_location` (e.g. Xenium `transcripts.parquet`). When present, the spatial gene embedding finds neighbours in 3D.
      - `overlaps_nucleus`: values `0/1` or `true/false`. By default nuclear membership is computed from nucleus polygons; required only with `module1.use_input_nucleus_flags: true`.

    ```csv
    cell_id,x_location,y_location,feature_name
    C001,102.3,55.8,ACTB
    C001,98.1,60.2,GAPDH
    C002,210.0,120.5,TUBB
    ```

=== "Cell boundaries (`--cell-boundaries`)"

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

=== "Nucleus boundaries (`--nucleus-boundaries`)"

    - **Required columns**: `cell_id`, `vertex_x`, `vertex_y`
    - **Meaning**: identical schema to cell boundaries; vertices sharing a `cell_id` define the nuclear polygon of that cell.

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
    - Transcript coordinates and both boundary polygon tables must share the exact same coordinate frame and units.
    - Top-5 sampling previews print automatically unless `--no-show-sample` is passed.

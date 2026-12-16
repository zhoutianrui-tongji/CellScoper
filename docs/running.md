# Running at scale

## Prepare a whole section

Start with the [included tutorial](gallery.md#try-the-smaller-tutorial) to verify your installation. For a full run, export the three [input tables](inputs.md) to `section/`. Keep cell IDs unique across fields of view and use one coordinate system for transcripts and both sets of polygons.

The [execution profile](configuration.md#execution) depends on the observed number of MetaSpots. On very large runs, `module5.lens_spots_per_epoch` limits how many randomly selected MetaSpots contribute to each training epoch. Save the settings below as `section.yaml` and run with your own section files:

=== "`section.yaml`"

    ```yaml
    module5:
      lens_spots_per_epoch: 1000000
    ```

=== "Run command"

    ```bash
    cellscoper --config section.yaml \
      --spatial section/spatial_transcripts.parquet \
      --cell-boundaries section/cell_boundaries.parquet \
      --nucleus-boundaries section/nucleus_boundaries.parquet \
      --out-dir section_out --no-show-sample
    ```

!!! info "Whole-section resource benchmark"
    The historical [10x Genomics Atera](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-breast-cancer) run retained **168,236 cells** and **479,345,287 transcripts** (23,713,544 MetaSpots, `streaming` profile). Using a 24 GB CUDA GPU, it took ~7 h 13 min with ~256 GiB peak host memory. Always benchmark memory and disk space on a representative subset first.

## Verify the outputs

1. Check that `section_out/run_manifest.json` reports `completed` and compare retained transcript and cell counts against your input totals.
2. Read `intermediate_results/execution_plan.json` under the output directory (`exact`, `sampled`, or `streaming`; inputs above `execution.sharded_min_transcripts` route through cell-sharded execution).
3. Sharded runs write transcripts to `final_data_dataset/` instead of `final_data.parquet`; check for both `_manifest.json` and `_SUCCESS` there. Each cell stays in one part file, and `pandas.read_parquet` reads the folder.

[Plot a whole-section map and local views →](gallery.md#replot-the-whole-section)

## Resume a run

Keep the same input paths and output directory. Run the original command with `--dry-run-diff` to preview which stages would rerun, then remove that flag to execute. The default policy checks which stages are affected by configuration or input changes.

| Task | Option |
| --- | --- |
| Reuse upstream checkpoints for annotation | `--resume-from annotate` |
| Start over | `--no-resume` |
| Avoid saving intermediate checkpoints | `--no-save-intermediate` |
| Show timing during a run | `--internal-progress` |
| Hide input previews | `--no-show-sample` |

See [resume](configuration.md#change-impact-and-resume) for details; `annotation.evidence_table_file` supplies a custom [reference](configuration.md#reference).

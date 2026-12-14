# Running at scale

## Prepare a whole section

Start with the [included tutorial](gallery.md#try-the-smaller-tutorial) to verify your installation. For a full run, export the three [input tables](inputs.md) to `section/`. Keep cell IDs unique across fields of view and use one coordinate system for transcripts and both sets of polygons.

The [execution profile](configuration.md#execution) depends on the observed number of MetaSpots. On very large runs, `module5.lens_spots_per_epoch` limits how many randomly selected MetaSpots contribute to each training epoch. The full Atera run used the following overrides.

```yaml
module5:
  lens_spots_per_epoch: 1000000
io:
  write_partitioned_dataset: true
```

Save the settings as `section.yaml`. Run this command with your own section files.

```bash
cellscoper --config section.yaml \
  --spatial section/spatial_transcripts.parquet \
  --cell-boundaries section/cell_boundaries.parquet \
  --nucleus-boundaries section/nucleus_boundaries.parquet \
  --out-dir section_out --no-show-sample
```

## Verify the outputs

1. Check that `section_out/run_manifest.json` reports `completed`. Compare the retained transcript and cell counts with your input totals.
2. Read `intermediate_results/execution_plan.json` under the output directory. The Atera whole section produced 23,713,544 MetaSpots and used `streaming`. The bundled tutorial subset used `exact`.
3. For `streaming` with partitioned output enabled, check for both `manifest.json` and `_SUCCESS` under `final_data_dataset/`. Each cell stays in one partition. Read either the parts or the single transcript table to avoid double counting.

The historical [10x Genomics Atera](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-breast-cancer) run retained 168,236 cells and 479,345,287 transcripts. It used a 24 GB CUDA GPU, took about 7 h 13 min and peaked at 256 GiB of host memory. Use a representative subset to estimate your own resource needs.

[Plot a whole-section map and local views](gallery.md#replot-the-whole-section).

## Resume a run

Keep the same input paths and output directory. Run the original command with `--dry-run-diff` to see what would run next. Remove that flag to execute the plan. The default policy checks which stages are affected by changes.

| Task | Option |
| --- | --- |
| Reuse upstream checkpoints for annotation | `--resume-from annotate` |
| Start over | `--no-resume` |
| Avoid saving intermediate checkpoints | `--no-save-intermediate` |
| Show timing during a run | `--internal-progress` |
| Hide input previews | `--no-show-sample` |
| Supply a custom annotation reference | `--gold-data reference.csv` |

See [resume policies](configuration.md#change-impact-and-resume) and [reference settings](configuration.md#reference) for details.

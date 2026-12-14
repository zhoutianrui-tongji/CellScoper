# Running at scale

## Choose a profile

`execution.profile: auto` routes from the realized MetaSpot count: up to 2,000,000 MetaSpots keeps full diagnostic
tables; larger runs (`streaming`, e.g. full Atera with ~24M MetaSpots) skip them and, with
`io.write_partitioned_dataset: true`, also write `final_data_dataset/`, a cell-aligned partitioned Parquet dataset with
`manifest.json` and `_SUCCESS`. The resolved plan is recorded in `intermediate_results/execution_plan.json` and in
`adata1.uns`. For LENS on very large runs, `module5.lens_spots_per_epoch` trains each epoch on a fixed number of random
MetaSpots, limiting the training workload per epoch. The full Atera BRCA run (168,236 cells, 479 million transcripts) added only these two keys to the
defaults:

```yaml
module5:
  lens_spots_per_epoch: 1000000
io:
  write_partitioned_dataset: true
```

Save this as `section.yaml` and add `--config section.yaml` to the [sample command](start.md#run-a-sample). The reported run used a 24 GB CUDA GPU, took 7 h 13 min and peaked at 256 GiB of host memory. Plan memory and disk space on a representative subset first.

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

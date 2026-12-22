# Running at scale

## Run a whole section

A whole section uses the same command as a small sample. CellScoper adapts training and memory use to the size of your data.

```bash
cellscoper \
  --spatial section/spatial_transcripts.parquet \
  --cell-boundaries section/cell_boundaries.parquet \
  --nucleus-boundaries section/nucleus_boundaries.parquet \
  --out-dir section_out
```

Check three things in the [input tables](inputs.md) first:

- `cell_id` values are unique across fields of view.
- Transcripts and both sets of polygons share one coordinate system.
- The transcript table is Parquet. Sections above 600 million transcripts are then processed in parts, so they need not fit in memory.

!!! info "Time and memory"
    A whole [Atera breast cancer section](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-breast-cancer) (168,236 cells, 479 million transcripts) took about 7 h 13 min on one 24 GB GPU, with a peak of about 256 GiB of host memory. This was measured with an earlier version.

## Check the result

Open `section_out/run_manifest.json`. A finished run has `status` set to `completed`. Then read `OUTPUT_GUIDE.md` for the number of cells and transcripts kept.

If the section was processed in parts, its transcripts are in the folder `final_data_dataset/` instead of `final_data.parquet`. `pandas.read_parquet` reads the folder directly.

[See a whole section, from tissue to molecules →](gallery.ipynb)

## Resume a run

Repeat the original command with the same inputs and output directory. Sharded runs track completed steps separately. The stage selector `--resume-from` and the stage preview below apply only to non-sharded runs.

!!! warning "Previewing a run updates its records"
    `--dry-run-diff` previews stages but overwrites `run_manifest.json` and `effective_params.yaml`. Save copies first if you need the previous records. Run again without the flag to execute.

| Task | Option |
| --- | --- |
| Reuse upstream checkpoints for annotation | `--resume-from annotate` |
| Start over | `--no-resume` |
| Avoid saving intermediate checkpoints | `--no-save-intermediate` |
| Show timing during a run | `--internal-progress` |
| Hide input previews | `--no-show-sample` |

See [resume](configuration.md#change-impact-and-resume) for details; `annotation.evidence_table_file` supplies a custom [reference](annotation.md#reference).

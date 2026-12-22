# From a whole breast cancer section to individual RNA molecules

CellScoper analyzed **168,236 cells** and **479,345,287 transcripts** in a single Atera FFPE human breast cancer section. The tissue map and both close-ups come from the same whole-section run.

![Whole-section map of MetaSpot assignment and matched views of MetaDomains and reference labels](atera-section.png)

**Left.** Each point marks the mean position of one cell’s boundary vertices. Color shows the fraction of its MetaSpots assigned to any non-background domain. Nuclear and cytoplasmic counts are pooled before division. The red ring marks the field center.

**Middle and right.** Both panels show the same 10,760 transcripts from seven cells in a 44 × 44 µm field. Lines trace cell boundaries. The middle panel shows reference-free assignments, with background in gray. The right panel shows marker-based labels. Colors are specific to each panel.

## Whole-section results

Of 23,713,544 MetaSpots, 6,813,080 (28.7%) were assigned to a domain. The remaining 16,900,464 were background (`-1`). The table excludes that background row.

| MetaDomain | MetaSpots | Cells containing the domain |
| --- | ---: | ---: |
| MD 0 | 3,545,712 | 153,962 |
| MD 1 | 1,807,853 | 115,194 |
| MD 2 | 1,459,515 | 95,221 |

A cell can contain several domains. All three carried the nuclear-boundary flag in this run. Their RNA profiles track the nuclear–cytoplasmic contrast across the segmented boundary, so the count alone does not establish three distinct organelles.

The run supported five reference structures across the section: nucleolus, nuclear lamina, nuclear speckle, endoplasmic reticulum (ER) and mitochondria. Nucleus and Cytosol are segmentation labels. See [how to read the results](outputs.md).

## How the field was chosen

We divided the section into 44 µm squares aligned to the coordinate origin and assigned cells to tiles by their boundary centers. Among occupied tiles we kept those with the median number of cell centers (six) and a summed cell transcript count within 5% of the median. We chose the eligible tile nearest the coordinate-wise median of all cell centers. Its center is (5,786, 3,278) µm. Transcripts from cells centered outside the tile can also appear in the field.

The field illustrates local organization. All totals above use the entire analyzed section. The field selection uses cell density and RNA depth independently of domain assignments and marker labels.

## Replot the whole section

This figure uses archived whole-section results from the [10x Genomics Atera FFPE human breast cancer preview dataset](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-breast-cancer), adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The run retained annotated cells and gene transcripts with QV ≥ 20, used x, y and z transcript coordinates and projected the field onto x and y for display. Labels come from the RNA localization evidence table. The run predates the 1.1.0 release and used a resolution threshold of 0.3 (1.1.0 default: 0.7), so labels from a new run may differ slightly.

After [running the whole section](running.md), run the [plotting script](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/examples/whole_section.py) from the repository root with matching cell polygons. The script requires non-sharded output.

```bash
python examples/whole_section.py section_out section/cell_boundaries.parquet section_out/atera-section.png
```

The script reads the per-cell table and the selected window of `final_data.parquet`. It checks the whole-section totals against the run manifest. The original input files and full results are separate from the teaching subset.

## Try the smaller tutorial

The [notebook](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/examples/discovery.ipynb) uses a separate 2D subset for hands-on practice. After [installation](start.md#install-cellscoper), run from the checkout:

```bash
python -m pip install jupyterlab
jupyter lab examples/discovery.ipynb
```

Run with `quick = True` to check installation on 32 cells or `quick = False` to train on the 1,000 bundled cells. Domain IDs and label support belong to each run. The [subset environment](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/examples/gallery-constraints.txt) records direct dependency versions for the tutorial only.

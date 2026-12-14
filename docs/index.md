---
hide:
  - toc
  - footer
title: CellScoper documentation
---

<div class="intro" markdown="1">
<div markdown="1">
<span class="eyebrow">Spatial transcriptomics &nbsp; / &nbsp; v1.0.0</span>

# ![CellScoper](brand/CellScoper-logo-light.svg#only-light)![CellScoper](brand/CellScoper-logo-dark.svg#only-dark) { #cellscoper }

Discover subcellular domains from RNA positions, annotate known structures with reference markers, and measure their RNA share in each cell.

<div class="intro-actions" markdown="1">
[Get started](start.md){ .md-button .md-button--primary } [How it works →](workflow.md){ .md-button }
</div>

<div class="platform-tags">
  <span>10x Xenium</span>
  <span>CosMx</span>
  <span>Atera</span>
  <span>2D &amp; 3D coordinates</span>
</div>

</div>
![Schematic of RNA positions grouped into subcellular domains](domains.svg#only-light){ .hero-diagram }
![Schematic of RNA positions grouped into subcellular domains](domains-dark.svg#only-dark){ .hero-diagram }
</div>

## From transcripts to results

<div class="routes" markdown="1">

[**01 &nbsp; Prepare your data →** <br>Match transcript coordinates to cell and nuclear polygons.](inputs.md)

[**02 &nbsp; Run CellScoper →** <br>Install the command line tool and run the bundled 1,000-cell sample.](start.md)

[**03 &nbsp; Read the outputs →** <br>Inspect MetaDomains, check marker support and compare cells.](outputs.md)

</div>

## Quick start

=== "1,000-cell example"

    ```bash
    cellscoper \
      --spatial examples/atera/spatial_transcripts.parquet \
      --cell-boundaries examples/atera/cell_boundaries.parquet \
      --nucleus-boundaries examples/atera/nucleus_boundaries.parquet \
      --out-dir sample_out
    ```

=== "Whole section"

    ```bash
    cellscoper --config section.yaml \
      --spatial section/spatial_transcripts.parquet \
      --cell-boundaries section/cell_boundaries.parquet \
      --nucleus-boundaries section/nucleus_boundaries.parquet \
      --out-dir section_out --no-show-sample
    ```

<div class="scale-card" markdown="1">
<div class="scale-metrics">
  <div><strong>1,000 cells</strong><span>Minutes on a GPU</span></div>
  <div><strong>168k cells · 479M RNAs</strong><span>Full section on a 24 GB GPU</span></div>
</div>

<div class="scale-links" markdown="1">
[Whole-section gallery](gallery.md)
[Running at scale](running.md)
[Configuration](configuration.md)
[Citation](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/CITATION.cff)
</div>
</div>

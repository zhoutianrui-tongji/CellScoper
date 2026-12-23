---
hide:
  - toc
  - footer
title: CellScoper documentation
---

<div class="intro" markdown="1">
<div markdown="1">
<span class="eyebrow">Spatial transcriptomics &nbsp; / &nbsp; v1.3.2</span>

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

## See it on real data

<div class="routes examples" markdown="1">

[![Structures in six lymph node cell types](example-xenium.png) <br>**From a Xenium folder to a result →** <br>Start here with your own data: filter, run, check, compare.](xenium.ipynb)

[![Structures in 12 cells](example-cells.png) <br>**Inside a cell →** <br>See what it finds without reference genes, down to single genes.](tutorial.ipynb)

[![ER share per cell type](example-celltypes.png) <br>**Add to your single-cell analysis →** <br>Bring structures into Scanpy, Squidpy or Seurat.](single-cell.ipynb)

[![ER share across a tumor section](example-section.png) <br>**Showcase: a whole section →** <br>Zoom from 168,236 cells to single RNA molecules.](gallery.ipynb)

</div>

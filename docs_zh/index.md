---
hide:
  - toc
  - footer
title: CellScoper 中文文档
---

<div class="intro" markdown="1">
<div markdown="1">
<span class="eyebrow">空间转录组亚细胞解析 &nbsp; / &nbsp; v1.0.0</span>

# ![CellScoper](brand/CellScoper-logo-light.svg#only-light)![CellScoper](brand/CellScoper-logo-dark.svg#only-dark) { #cellscoper }

从单个 RNA 分子的空间坐标出发，无监督发现亚细胞结构域，结合参考证据注释已知细胞器并定量每个细胞的 RNA 分布份额。

<div class="intro-actions" markdown="1">
[快速开始](start.md){ .md-button .md-button--primary } [工作原理 →](workflow.md){ .md-button }
</div>

<div class="platform-tags">
  <span>10x Xenium</span>
  <span>CosMx</span>
  <span>Atera</span>
  <span>2D / 3D 坐标</span>
</div>

</div>
![空间转录本聚合成 MetaSpots 并注释为亚细胞结构域的示意图](domains.svg#only-light){ .hero-diagram }
![空间转录本聚合成 MetaSpots 并注释为亚细胞结构域的示意图](domains-dark.svg#only-dark){ .hero-diagram }
</div>

## 三步完成分析

<div class="routes" markdown="1">

[**01 &nbsp; 准备输入数据 →** <br>准备转录本坐标、细胞边界和细胞核多边形三张表。](inputs.md)

[**02 &nbsp; 运行 CellScoper →** <br>安装命令行工具并跑通仓库自带的 1,000 细胞示例。](start.md)

[**03 &nbsp; 解读分析结果 →** <br>查看发现的 MetaDomains、验证指标以及单细胞结构份额。](outputs.md)

</div>

## 快速命令

=== "1,000 细胞示例"

    ```bash
    cellscoper \
      --spatial examples/atera/spatial_transcripts.parquet \
      --cell-boundaries examples/atera/cell_boundaries.parquet \
      --nucleus-boundaries examples/atera/nucleus_boundaries.parquet \
      --out-dir sample_out
    ```

=== "整张组织切片"

    ```bash
    cellscoper --config section.yaml \
      --spatial section/spatial_transcripts.parquet \
      --cell-boundaries section/cell_boundaries.parquet \
      --nucleus-boundaries section/nucleus_boundaries.parquet \
      --out-dir section_out --no-show-sample
    ```

<div class="scale-card" markdown="1">
<div class="scale-metrics">
  <div><strong>1,000 细胞</strong><span>GPU 上几分钟跑完</span></div>
  <div><strong>16.8 万细胞 · 4.79 亿转录本</strong><span>单张 24 GB 显卡跑完完整切片</span></div>
</div>

<div class="scale-links" markdown="1">
[全切片案例展示](gallery.md)
[大规模运行](running.md)
[参数配置](configuration.md)
[软件引用信息](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/CITATION.cff)
</div>
</div>

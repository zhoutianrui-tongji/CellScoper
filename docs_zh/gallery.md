# 乳腺癌全切片至单分子尺度的亚细胞解析

CellScoper 在单张 Atera FFPE 人乳腺癌组织切片上解析了 **168,236 个细胞** 与 **479,345,287 条转录本**。下方组织全局图与两张局部放大图均来自同一次全切片运行结果。

![全切片 MetaSpot 分配比例分布及局部 MetaDomains 与结构注释对比](atera-section.png)

**左图**：每个点代表一个细胞的几何中心，颜色表示该细胞落入非背景 MetaDomain 的 MetaSpot 比例（核内外合并统计），红圈标出右侧局部视野所在位置。

**中图与右图**：展示同一块 44 × 44 µm 视野内 7 个细胞的全部 10,760 条转录本，线条勾勒细胞边界。中图为无参考基因发现的 MetaDomains（灰色为背景），右图为基于参考基因的亚细胞结构注释，两组配色各自独立。

## 全切片运行统计 { #whole-section-results }

全切片共切分出 23,713,544 个 MetaSpot，其中 6,813,080 个（28.7%）归入非背景 MetaDomain，其余 16,900,464 个为背景（`-1`）。下表不含背景行：

| MetaDomain | MetaSpot 数量 | 检出细胞数 |
| --- | ---: | ---: |
| MD 0 | 3,545,712 | 153,962 |
| MD 1 | 1,807,853 | 115,194 |
| MD 2 | 1,459,515 | 95,221 |

同一个细胞可同时包含多个 MetaDomain。该切片中三个 MetaDomain 均带有跨核边界标记，它们的 RNA 谱沿着分割核边界追踪核质差异，因此仅凭数量并不能直接等同于三个独立细胞器。

该切片支持五类参考结构注释：核仁（nucleolus）、核纤层（nuclear lamina）、核散斑（nuclear speckle）、内质网（ER）和线粒体（mitochondria）；未命中区域标记为分割标签 `Nucleus` 与 `Cytosol`。详见 [结果解读指南](outputs.md)。

## 视野选择方法 { #how-the-field-was-chosen }

我们将整张切片划分为 44 µm 网格，按细胞边界中心归入对应网格；在有效网格中筛选包含中位细胞数（6 个）且转录本总数位于全切片网格中位数 ±5% 以内的候选视野，最终选取最靠近所有细胞坐标中位中心的网格（中心位于 `(5,786, 3,278) µm`）。边缘中心落在网格外的细胞，其落在视野内的转录本也会一并显示。

该视野仅用于展示局部空间组织，上述全部汇总数字均基于整张切片统计，且视野筛选完全独立于 MetaDomain 划分与结构注释结果。

## 复现全切片绘图 { #replot-the-whole-section }

该展示图基于 [10x Genomics Atera FFPE 人乳腺癌预览数据集](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-breast-cancer)（按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 协议使用）的归档结果。运行保留带注释细胞与 QV ≥ 20 的基因转录本，使用三维（x, y, z）坐标并在二维平面投影展示；结构标签来自 RNA 定位证据表。该次运行早于 1.1.0 发布，分辨率阈值为 0.3（1.1.0 默认 0.7），重新运行得到的标签可能略有差异。

按 [大规模运行指南](running.md) 跑完完整切片后，可在仓库根目录执行 [绘图脚本](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/examples/whole_section.py) 绘制本次运行结果。脚本需要非分片输出和匹配的细胞边界。

```bash
python examples/whole_section.py section_out section/cell_boundaries.parquet section_out/atera-section.png
```

脚本会读取单细胞汇总表与对应窗口内的 `final_data.parquet`，并对照 `run_manifest.json` 校验全切片总数。

## 体验轻量级自带教程 { #try-the-smaller-tutorial }

仓库内置的 [交互式 Notebook](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/examples/discovery.ipynb) 提供了一个独立二维子集用于上手练习。按 [快速开始](start.md) 安装后，在仓库根目录运行：

```bash
python -m pip install jupyterlab
jupyter lab examples/discovery.ipynb
```

设置 `quick = True` 可在 32 个细胞上验证安装是否正常；设置为 `quick = False` 则会在仓库内置的 1,000 个细胞上完整跑通发现与注释。教程依赖锁定记录在 [examples/gallery-constraints.txt](https://github.com/zhoutianrui-tongji/CellScoper/blob/main/examples/gallery-constraints.txt)。

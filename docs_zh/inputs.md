# 输入表格式

CellScoper 需要三张核心输入表（支持 CSV 或 Parquet，自动识别格式），必需列名固定如下。

!!! tip "10x Xenium 原生兼容"
    10x Xenium 导出的 `transcripts.parquet`、`cell_boundaries.parquet` 和 `nucleus_boundaries.parquet` 列名已原生兼容，运行前请先[过滤转录本](#filter-transcripts)，并了解[一个细胞有多个核时如何处理](#nucleus-boundaries)。其他分割结果按下方格式重命名对应列即可。

    [完整案例：从 Xenium 输出文件夹到结果 →](xenium.ipynb)

!!! tip "CosMx"
    CosMx 导出的细胞核是标签图像，请先[把导出文件转换成三张输入表](#cosmx)。

!!! tip "已经有 Scanpy 或 Seurat 对象？"
    [对同一批细胞运行 CellScoper，再把结构结果接回来](single-cell.ipynb)。

## 转录本表（`--spatial`）

- **必需列**：`cell_id`、`x_location`、`y_location`、`feature_name`
- **可选列**：
    - `z_location`：Z 轴高度（与 x/y 同单位，如 Xenium `transcripts.parquet`）；该列无缺失值时，空间基因嵌入会在三维邻域中统计共定位。
    - `overlaps_nucleus`：取值 `0/1` 或 `true/false`。读取时会校验该列的值。核内外归属由细胞核多边形判断。

```csv
cell_id,x_location,y_location,feature_name
C001,102.3,55.8,ACTB
C001,98.1,60.2,GAPDH
C002,210.0,120.5,TUBB
```

### 基因名与物种 { #gene-names }

`feature_name` 应为基因符号，例如 `ACTB`。如果是 Ensembl 编号，请先换成基因符号，因为结构标签使用的[参考证据库](annotation.md#reference)采用人类基因符号。匹配时不区分大小写，也能识别 HGNC 的旧称和别名。

??? note "小鼠和其他物种"
    小鼠基因按同名符号匹配参考（`Actb` → `ACTB`）。一个 2,704 基因的小鼠脑面板有 49% 的基因能在参考中找到，与两个人类示例（49% 和 52%）相近。小鼠中符号不同的基因不会用作标志基因。本文档的示例都是人类组织，因此使用某个结构的标签之前，请先确认它在你的数据里通过了[留出检验](outputs.md#which-labels-have-support)。MetaDomain 不使用参考。

### 过滤转录本 { #filter-transcripts }

CellScoper 把每个 `feature_name` 都当作基因，并使用保留细胞中的每一行转录本。请先去掉对照探针和低质量转录本。Xenium 数据保留基因类特征且质量值不低于 20 的转录本，这也是 10x 细胞 × 特征矩阵的默认阈值：

```python
import pandas as pd

rna = pd.read_parquet("transcripts.parquet")
rna = rna[rna["is_gene"] & (rna["qv"] >= 20)]
rna.to_parquet("transcripts_filtered.parquet", index=False)
```

??? note "Xenium 软件 3.0 之前的输出：没有 `is_gene` 列"
    从计数矩阵取基因名，并读取同一输出目录里的 `.csv.gz` 表：

    ```python
    import pandas as pd
    import scanpy as sc  # pip install scanpy

    genes = sc.read_10x_h5("cell_feature_matrix.h5").var_names
    rna = pd.read_csv("transcripts.csv.gz")
    rna = rna[rna["feature_name"].isin(genes) & (rna["qv"] >= 20)]
    rna.to_parquet("transcripts_filtered.parquet", index=False)
    ```

    两张边界表也相应换成 `cell_boundaries.csv.gz` 和 `nucleus_boundaries.csv.gz`。软件版本见 `experiment.xenium` 中的 `analysis_sw_version`。

## 细胞边界表（`--cell-boundaries`）

- **必需列**：`cell_id`、`vertex_x`、`vertex_y`
- **说明**：每行代表细胞边界多边形的一个顶点，同一 `cell_id` 的顶点应按顺时针或逆时针依次绕边界排列构成闭合多边形。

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

## 细胞核边界表（`--nucleus-boundaries`） { #nucleus-boundaries }

- **必需列**：`cell_id`、`vertex_x`、`vertex_y`
- **说明**：格式与细胞边界表完全一致，同一 `cell_id` 的顶点定义该细胞的细胞核多边形。
- **每个细胞一个核**：每个 `cell_id` 只提供一个多边形。同一 `cell_id` 下多个核的顶点会合并成一个凸轮廓，核之间的细胞质也会算作核内。

??? note "Xenium 中有多个核的细胞"
    Xenium 软件 2.0 及以后的版本可能为一个细胞给出多个核：它们的 `cell_id` 相同，`label_id` 不同。文件可以直接运行，这类细胞的几个核会按上述方式合并。如果样本中多核细胞较多，或者要比较核内与核外，请先去掉这些细胞：

    ```python
    import pandas as pd

    nuclei = pd.read_parquet("nucleus_boundaries.parquet")
    one_nucleus = nuclei.groupby("cell_id")["label_id"].transform("nunique") == 1
    nuclei[one_nucleus].to_parquet("nucleus_boundaries_filtered.parquet", index=False)
    ```

    把新文件传给 `--nucleus-boundaries`。没有细胞核多边形的细胞不会进入运行。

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

## 准备 CosMx 数据 { #cosmx }

需要导出文件中的两部分：平面文件（`*tx_file.csv` 和 `*polygons.csv`，`.gz` 也可以），以及图像 `CellLabels_F*.tif` 和 `CompartmentLabels_F*.tif`。在 AtoMx 中，这些图像属于原始文件，位于 `CellStatsDir` 文件夹。把两部分放在同一个文件夹下，代码会按文件名查找，并写出三张输入表。

```bash
python -m pip install scikit-image tifffile
```

```python
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import tifffile
from skimage.measure import find_contours, regionprops

folder = Path("cosmx")  # 改这里：放平面文件和标签图像的文件夹
fovs = [59]             # 改这里：先用一两个视野试跑
um = 0.12028            # 每像素的微米数
slide = ["x_global_px", "y_global_px"]

def read(pattern, columns):
    table = ds.dataset(next(folder.rglob(pattern)), format="csv")
    return table.to_table(columns, filter=ds.field("fov").isin(fovs)).to_pandas()

def save(data, x, y, file):
    out = pd.DataFrame({"cell_id": data.cell, x: data.x_global_px * um, y: data.y_global_px * um})
    if "target" in data:
        out["feature_name"] = data.target
    out.to_parquet(file, index=False)
    print(f"{file}: {len(out):,} rows, {out.cell_id.nunique():,} cells")

# 转录本：只留已分配到细胞的，去掉对照探针
local_px = ["x_local_px", "y_local_px"]
rna = read("*tx_file.csv*", ["fov", "cell", "cell_ID", "target", *local_px, *slide])
probes = ("Negative", "NegPrb", "SystemControl", "FalseCode")
rna = rna[(rna.cell_ID > 0) & ~rna.target.str.startswith(probes)]

# 细胞核轮廓：在每个视野里描出各细胞的核像素，
# 再换算到整张玻片的坐标
nuclei = []
for fov, spots in rna.groupby("fov"):
    label = tifffile.imread(next(folder.rglob(f"CellLabels_F{fov:03d}.tif")))
    compartment = tifffile.imread(next(folder.rglob(f"CompartmentLabels_F{fov:03d}.tif")))
    local = np.c_[spots[local_px], np.ones(len(spots))]
    to_slide = np.linalg.lstsq(local, spots[slide], rcond=None)[0]
    cell = spots.drop_duplicates("cell_ID").set_index("cell_ID").cell
    for region in regionprops(label * (compartment == 1)):  # 1 = 细胞核
        if region.label in cell.index:
            mask = np.pad(region.image, 1).astype(float)
            row, col = max(find_contours(mask, 0.5), key=len).T - 1
            pixels = np.c_[col + region.bbox[1], row + region.bbox[0], np.ones(len(row))]
            outline = pd.DataFrame(pixels @ to_slide, columns=slide)
            nuclei.append(outline.assign(cell=cell[region.label]))

save(rna, "x_location", "y_location", "transcripts.parquet")
save(read("*polygons.csv*", ["cell", *slide]), "vertex_x", "vertex_y", "cell_boundaries.parquet")
save(pd.concat(nuclei), "vertex_x", "vertex_y", "nucleus_boundaries.parquet")
```

然后把 `transcripts.parquet`、`cell_boundaries.parquet` 和 `nucleus_boundaries.parquet` 传给 [`cellscoper` 命令](start.md#install-cellscoper)。

- **已在公开数据上试过**：[人胰腺数据集](https://smi-public.objects.liquidweb.services/cosmx-wtx/Pancreas-CosMx-ReadMe.html)的一个视野得到 2,800 个细胞、320 万条转录本，其中 2,712 个细胞有核，用时不到半分钟。转录本在描出的核内还是核外，与导出文件 `CellComp` 列的一致率超过 99.9%。用默认设置运行这三张表，核散斑和线粒体得到标注，并且都通过了留出检验。
- **像素大小**：0.12028 µm 来自该数据集的说明文件，请核对你自己数据的数值。
- **深度**：`z` 是切面编号，没有物理单位，所以代码不使用它，运行时只用 x 和 y。

## 运行前核对

!!! warning "确保细胞编号与坐标系一致"
    - 只有同时出现在**三张输入表**中的细胞才会进入预处理；请核对三张表的 `cell_id` 格式（含后缀、前导零与数据类型）完全一致。
    - 没有细胞核多边形的细胞会连同其转录本一起移除。
    - 转录本坐标与细胞/细胞核边界多边形必须处于同一坐标系和单位。
    - 运行时默认打印前 5 行抽样预览，可加 `--no-show-sample` 关闭。

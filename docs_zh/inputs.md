# 输入表格式

CellScoper 需要三张核心输入表（支持 CSV 或 Parquet，自动识别格式），必需列名固定如下。

!!! tip "10x Xenium 原生兼容"
    10x Xenium 导出的 `transcripts.parquet`、`cell_boundaries.parquet` 和 `nucleus_boundaries.parquet` 列名已原生兼容，运行前请先[过滤转录本](#filter-transcripts)，并了解[一个细胞有多个核时如何处理](#nucleus-boundaries)；CosMx 或自定义分割结果按下方格式重命名对应列即可。

    [完整案例：从 Xenium 输出文件夹到结果 →](xenium.ipynb)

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

## 运行前核对

!!! warning "确保细胞编号与坐标系一致"
    - 只有同时出现在**三张输入表**中的细胞才会进入预处理；请核对三张表的 `cell_id` 格式（含后缀、前导零与数据类型）完全一致。
    - 没有细胞核多边形的细胞会连同其转录本一起移除。
    - 转录本坐标与细胞/细胞核边界多边形必须处于同一坐标系和单位。
    - 运行时默认打印前 5 行抽样预览，可加 `--no-show-sample` 关闭。

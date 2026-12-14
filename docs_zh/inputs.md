# 输入表格式

CellScoper 需要三张核心输入表（支持 CSV 或 Parquet，自动识别格式），必需列名固定如下。

!!! tip "10x Xenium 原生兼容"
    10x Xenium 导出的 `transcripts.parquet`、`cell_boundaries.parquet` 和 `nucleus_boundaries.parquet` 列名已原生兼容，可直接传入；CosMx 或自定义分割结果按下方格式重命名对应列即可。

## 表结构与示例

=== "转录本表（`--spatial`）"

    - **必需列**：`cell_id`、`x_location`、`y_location`、`feature_name`
    - **可选列**：
      - `z_location`：Z 轴高度（与 x/y 同单位，如 Xenium `transcripts.parquet`）；提供该列时，空间基因嵌入会在三维邻域中统计共定位。
      - `overlaps_nucleus`：取值 `0/1` 或 `true/false`。默认由细胞核多边形重新判断核内外归属，仅当设置 `module1.use_input_nucleus_flags: true` 时需要此列。

    ```csv
    cell_id,x_location,y_location,feature_name
    C001,102.3,55.8,ACTB
    C001,98.1,60.2,GAPDH
    C002,210.0,120.5,TUBB
    ```

=== "细胞边界表（`--cell-boundaries`）"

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

=== "细胞核边界表（`--nucleus-boundaries`）"

    - **必需列**：`cell_id`、`vertex_x`、`vertex_y`
    - **说明**：格式与细胞边界表完全一致，同一 `cell_id` 的顶点定义该细胞的细胞核多边形。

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
    - 转录本坐标与细胞/细胞核边界多边形必须处于同一坐标系和单位。
    - 运行时默认打印前 5 行抽样预览，可加 `--no-show-sample` 关闭。

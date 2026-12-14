# 输入表格式

CellScoper 需要三张核心输入表（支持 CSV 或 Parquet，自动识别格式），所需列名如下。

10x Xenium 导出的 `transcripts.parquet`、`cell_boundaries.parquet` 和 `nucleus_boundaries.parquet` 列名已原生兼容，可直接传入；CosMx 或自定义分割结果按下方表头重命名对应列即可。

## 转录本表（`--spatial`）

- 必需列：`cell_id`、`x_location`、`y_location`、`feature_name`
- 字段说明：
	- `cell_id`：每条转录本所属的细胞编号
	- `x_location` / `y_location`：转录本空间坐标，需与多边形顶点使用相同坐标单位
	- `feature_name`：基因或特征名称（如 `ACTB`）
	- `z_location`：可选 Z 轴高度（与 x/y 同单位，例如 Xenium `transcripts.parquet`）；提供该列时，空间基因嵌入会在三维邻域中统计共定位，在 Atera BRCA 等三维数据上能更好区分结构
	- `overlaps_nucleus`：可选列。默认由细胞核多边形重新判断转录本是否在核内；仅当设置 `module1.use_input_nucleus_flags: true` 时需要此列（取值为 `0/1` 或 `true/false`）

示例行：

```csv
cell_id,x_location,y_location,feature_name
C001,102.3,55.8,ACTB
C001,98.1,60.2,GAPDH
C002,210.0,120.5,TUBB
```

## 细胞边界表（`--cell-boundaries`）

- 必需列：`cell_id`、`vertex_x`、`vertex_y`
- 字段说明：
	- 每一行代表细胞边界多边形的一个顶点，按 `cell_id` 分组构成闭合细胞轮廓
	- 同一 `cell_id` 的顶点应按顺时针或逆时针顺序依次绕边界排列

示例行：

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

## 细胞核边界表（`--nucleus-boundaries`）

- 列结构与细胞边界表完全相同：`cell_id`、`vertex_x`、`vertex_y`
- 同一 `cell_id` 的顶点定义该细胞的细胞核多边形。

示例行：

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

- 以上必需列名固定，缺少必需列时校验阶段会直接报错提示。
- 自动检测 CSV 与 Parquet；默认打印前 5 行抽样预览，可加 `--no-show-sample` 关闭。
- 转录本坐标与细胞/细胞核边界多边形必须处于同一坐标系。

只有同时出现在三张表中的细胞才会进入预处理。请确认三张表的 `cell_id` 完全一致（包括后缀与前导零）。上方示例行仅演示格式，正式发现与注释请使用完整的样本数据。

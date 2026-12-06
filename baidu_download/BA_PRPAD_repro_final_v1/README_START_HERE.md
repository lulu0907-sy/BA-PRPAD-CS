# BA-PRPAD NPY PyCharm 完整运行包

## 1. 包的定位

本代码包用于 Windows + PyCharm 环境下运行 BA-PRPAD 实验，覆盖：

- Sen4AgriNet 2019/2020 × TCF/TCG/TDG；
- Stage 1–5 数据处理；
- MeanSTD、MedianMAD、ParcelMeanSTD、IForestTime、BA-PRPAD；
- 三地区、六 year-region 结果汇总；
- `tau` 敏感性、边界权重消融和 Sen4AgriNet 边界扰动；
- AI4Boundaries 边界占比、几何扰动与绘图；
- 结构化 `.npy` 表格和 patch 级 Stage 3 分块存储。

本包保留恢复流水线的科学算法，主要修改是：

1. CSV 表格改为结构化 NPY；
2. Stage 3 按 NetCDF patch 分块写出；
3. Stage 4、MeanSTD、MedianMAD、BA-PRPAD 按块读取；
4. 使用一个统一 PyCharm 入口；
5. 增加运行日志、环境检查、命令行入口和合成冒烟测试。

> NPY 减少文本解析和写盘开销，但 NetCDF 解码、逐地块循环、Isolation Forest 和几何运算仍然需要时间，不能保证整套实验按固定倍数加速。

---

## 2. 项目根目录

推荐解压到：

```text
C:\BA_PRPAD\BA_PRPAD_NPY_PyCharm_Complete_v1
```

不要把代码包放入中文、空格过多或层级过深的目录。

---

## 3. PyCharm 解释器

打开整个项目目录，然后设置解释器：

```text
File → Settings → Project → Python Interpreter
```

选择：

```text
C:\Uuser\anaconda3\envs\ba_prpad\python.exe
```

在 PyCharm Terminal 中验证：

```powershell
python --version
python -c "import sys; print(sys.executable)"
python .\verify_environment.py
```

---

## 4. 安装环境

已有 `ba_prpad` 环境且环境检查通过时，不需要重装。

新建环境：

```powershell
conda env create -f .\environment-ba-prpad.yml
conda activate ba_prpad
```

或者在现有环境安装：

```powershell
conda install --override-channels -c conda-forge -y `
  "python=3.10" `
  "numpy=1.26.*" `
  "pandas=2.2.*" `
  "scipy=1.13.*" `
  "matplotlib=3.8.*" `
  "netcdf4=1.6.*" `
  "geopandas=0.14.*" `
  "fiona=1.9.*" `
  "shapely=2.0.*" `
  "scikit-learn=1.5.*"
```

GDAL 环境变量：

```powershell
$GdalData = Join-Path $env:CONDA_PREFIX "Library\share\gdal"
$ProjData = Join-Path $env:CONDA_PREFIX "Library\share\proj"
conda env config vars set GDAL_DATA="$GdalData" PROJ_DATA="$ProjData" PROJ_LIB="$ProjData"
conda deactivate
conda activate ba_prpad
```

---

## 5. 数据目录

代码要求：

```text
data\Sen4AgriNet\2019\TCF\*.nc
data\Sen4AgriNet\2019\TCG\*.nc
data\Sen4AgriNet\2019\TDG\*.nc
data\Sen4AgriNet\2020\TCF\*.nc
data\Sen4AgriNet\2020\TCG\*.nc
data\Sen4AgriNet\2020\TDG\*.nc
```

AI4Boundaries：

```text
data\AI4Boundaries\ai4boundaries_parcels_vector_sampled.gpkg
data\AI4Boundaries\ai4boundaries_sampling.gpkg
```

不需要复制大型数据。编辑：

```text
setup_data_junctions.ps1
```

将下载源路径改成实际位置，然后执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_data_junctions.ps1
```

---

## 6. 先运行代码包冒烟测试

该测试会自动创建一个很小的人工 NetCDF 数据，运行 Stage 1–6 和五种方法，仅用于确认代码能够运行：

```powershell
python .\smoke_test_package.py
```

正常结束：

```text
SMOKE TEST PASSED
```

冒烟测试不能证明真实实验结果正确，也不能代替正式数据运行。

---

## 7. PyCharm 主入口

打开：

```text
pycharm_run.py
```

通常只修改文件顶部 `USER SETTINGS`：

```python
DATASET = "sen4agrinet"
TASK = "verify"
YEARS = ("2019",)
REGIONS = ("TCG", "TCF", "TDG")
DEEP_CHECK = True
ALLOW_LARGE = False
FORCE = False

K = 2.0
TAU = 0.40
CENTER_WEIGHT = 1.0
BOUNDARY_WEIGHT = 1.5
IFOREST_CONTAMINATION = 0.10
RANDOM_STATE = 42
```

`pycharm_run_2019.py` 只是兼容入口，不再作为主要编辑文件。

---

## 8. 主实验运行顺序

### 8.1 数据验证

```python
TASK = "verify"
YEARS = ("2019",)
REGIONS = ("TCG", "TCF", "TDG")
DEEP_CHECK = True
```

每个区域必须满足：

```text
Bad file count: 0
```

### 8.2 Stage 1

建议一个 year-region 一次：

```python
TASK = "stage1"
YEARS = ("2019",)
REGIONS = ("TCG",)
```

依次换成 TCF、TDG。

### 8.3 Stage 2

```python
TASK = "stage2"
YEARS = ("2019",)
REGIONS = ("TCG",)
```

当前固定筛选条件：

```text
patch agriculture ratio >= 0.20
parcel_size >= 150
center_pixels >= 30
valid_time_count >= 20
parcel_std >= 0.005
crop_purity >= 0.80
connected_components == 1
```

### 8.4 规模估算

```python
TASK = "estimate"
YEARS = ("2019",)
REGIONS = ("TCG", "TCF", "TDG")
ALLOW_LARGE = False
```

重点查看：

```text
Filtered parcels
Expected pixel rows
Rough pixel NPY size
Free disk
```

### 8.5 Stage 3

确认空间后，每次运行一个区域：

```python
TASK = "stage3"
YEARS = ("2019",)
REGIONS = ("TCG",)
ALLOW_LARGE = True
```

### 8.6 Stage 4、Stage 5

```python
TASK = "stage4"
```

然后：

```python
TASK = "stage5"
```

### 8.7 三个主要方法

```python
TASK = "main-methods"
```

顺序为：

```text
MeanSTD → MedianMAD → BA-PRPAD
```

### 8.8 另外两个基线

```python
TASK = "extras"
```

运行：

```text
ParcelMeanSTD → IForestTime
```

### 8.9 汇总

2019 三地区：

```python
TASK = "summary"
YEARS = ("2019",)
REGIONS = ("TCG", "TCF", "TDG")
```

2019/2020 六单元：

```python
TASK = "summary"
YEARS = ("2019", "2020")
REGIONS = ("TCG", "TCF", "TDG")
```

---

## 9. 扩展实验

主实验完成后运行。

### Tau 敏感性

```python
TASK = "tau-sensitivity"
```

默认：

```text
0.10, 0.20, 0.30, 0.40, 0.50
```

### 边界权重消融

```python
TASK = "wb-ablation"
```

默认：

```text
1.0, 1.5
```

### Sen4AgriNet 边界扰动

```python
TASK = "boundary-perturbation"
```

默认：

```text
erode_1, dilate_1, shift_x_1, shift_y_1
```

该任务会为每种模式重新执行 Stage 3、Stage 4、Stage 5 和 BA-PRPAD，会占用大量磁盘。

### 扩展结果汇总

```python
TASK = "extended-summary"
```

---

## 10. AI4Boundaries

验证：

```python
DATASET = "ai4boundaries"
TASK = "verify"
```

边界占比：

```python
TASK = "statistics"
```

几何扰动：

```python
TASK = "perturbation"
```

绘图：

```python
TASK = "plot"
```

完整流程：

```python
TASK = "all"
```

AI4Boundaries 脚本保留 CSV 供现有绘图读取，统一入口会同时生成对应 NPY 副本。

---

## 11. 命令行运行

不修改 Python 文件也可以运行：

```powershell
python .\run_pipeline_cli.py --task verify --years 2019 --regions TCG TCF TDG --deep-check
python .\run_pipeline_cli.py --task stage1 --years 2019 --regions TCG
python .\run_pipeline_cli.py --task stage3 --years 2019 --regions TCG --allow-large
python .\run_pipeline_cli.py --task summary --years 2019 2020 --regions TCG TCF TDG
python .\run_pipeline_cli.py --dataset ai4boundaries --task all
```

---

## 12. 输出目录

所有正式 NPY 输出写入：

```text
output_npy_v1
```

日志写入：

```text
logs
```

详细输出结构见 `CODE_FLOW_AND_OUTPUTS.md`。

---

## 13. 中断恢复

默认：

```python
FORCE = False
```

程序会跳过已有的非空输出。

某阶段中断时，删除该阶段对应的不完整目录，然后重新运行。不要随意设置 `FORCE=True`，否则会覆盖已完成结果。

---

## 14. NPY 查看

```powershell
python .\inspect_npy_table.py ".\output_npy_v1\2019_TCG\02_filtering\filtered_parcel_metadata.npy"
```

Python：

```python
from npy_table_io import read_table

df = read_table(
    r"output_npy_v1\2019_TCG\02_filtering\filtered_parcel_metadata.npy"
)
print(df.head())
```

内存映射：

```python
import numpy as np

arr = np.load(
    r"output_npy_v1\2019_TCG\02_filtering\filtered_parcel_metadata.npy",
    allow_pickle=False,
    mmap_mode="r",
)
print(arr.dtype.names)
```

---

## 15. 重要边界

- 当前异常率不是 Accuracy、Precision、Recall 或 F1；
- Sen4AgriNet 没有真实病害、干旱或产量损失标签；
- AI4Boundaries 是外部边界结构验证，不是 Sen4AgriNet 主检测的直接输入；
- 本包没有重定义恢复算法，主要完成 NPY I/O 和运行流程整合；
- 正式论文公平比较仍需要进一步统一共同样本和指标公式。

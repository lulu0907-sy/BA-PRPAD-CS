# NPY 结果表使用说明

## 读取成 DataFrame

```python
from npy_table_io import read_table

df = read_table("result.npy")
```

## 直接 NumPy 内存映射

```python
import numpy as np

arr = np.load("result.npy", allow_pickle=False, mmap_mode="r")
print(arr.dtype.names)
print(arr.shape)
```

## 只查看指定列

```python
from npy_table_io import read_table

df = read_table("result.npy", columns=["parcel_id", "parcel_size"])
```

## 命令行查看

```powershell
python .\inspect_npy_table.py ".\output_npy_v1\2019_TCG\01_statistics\raw_parcel_metadata.npy"
```

## 旧 CSV 转换

```powershell
python .\convert_csv_to_npy.py --root ".\旧结果目录"
```

不要在验证前使用删除 CSV 的参数。

## 本机对比

```powershell
python .\benchmark_npy_vs_csv.py ".\旧结果目录\某个结果.csv"
```

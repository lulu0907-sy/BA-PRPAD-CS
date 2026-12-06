# BA-PRPAD 代码流程与输出解释

## 1. 总体数据流

```text
Sen4AgriNet .nc
    ↓
Stage 1：原始 patch / parcel 统计
    ↓
Stage 2：质量筛选
    ↓
Stage 3：每个像素的 NDVI 时间序列，按 patch 写成 NPY
    ↓
Stage 4：聚合 core / boundary / all 地块曲线
    ↓
Stage 5：核心区与边界区结构差异
    ↓
Stage 6：五种异常检测方法
    ↓
Summary：地区、年份、六单元汇总
    ↓
Tau、边界权重、边界扰动、AI4Boundaries
```

---

## 2. 输入数据

每个 Sen4AgriNet `.nc` 文件至少需要：

```text
B04/B04        Red，多时相
B08/B08        NIR，多时相
parcels/parcels  地块 ID 栅格
labels/labels    作物类别栅格
```

NDVI：

```text
(B08 - B04) / (B08 + B04 + 1e-6)
```

有效范围：

```text
-0.1 <= NDVI <= 1.0
```

---

## 3. Stage 1：原始统计

代码：

```text
stage1_statistics.py
```

主要操作：

- 读取每个 `.nc`；
- 计算 NDVI；
- 提取 parcel；
- 自适应腐蚀得到 center；
- parcel 与 center 差集得到 boundary；
- 统计地块大小、核心/边界像素、作物纯度、有效时相和 NDVI 特征。

输出：

```text
<year>_<region>/01_statistics/
├─ raw_patch_metadata.npy
└─ raw_parcel_metadata.npy
```

---

## 4. Stage 2：质量筛选

代码：

```text
stage2_filtering_formal.py
```

输出：

```text
02_filtering/
├─ filtered_patch_metadata.npy
├─ filtered_parcel_metadata.npy
├─ filter_summary.npy
└─ filter_manifest.json
```

后续阶段只处理筛选后的地块。

---

## 5. Stage 3：像素 NDVI 时序

代码：

```text
stage3_pixel_timeseries_streaming.py
```

一行代表一个像素，字段包括：

```text
year, region, experiment_id, boundary_mode, file,
parcel_id, crop_label, x, y, pixel_type, t1...tT
```

不再生成一个区域级超大 CSV，而是：

```text
03_pixel_timeseries/
├─ chunk_manifest.npy
├─ pixel_timeseries_report.txt
└─ chunks/
   ├─ patch_1.npy
   ├─ patch_2.npy
   └─ ...
```

这是主要的 I/O 加速点。

---

## 6. Stage 4：地块曲线聚合

代码：

```text
stage4_parcel_timeseries.py
```

按 patch 块读取 Stage 3，分别计算：

```text
center mean / median
boundary mean / median
all mean / median
```

输出：

```text
04_parcel_timeseries/
├─ parcel_center_timeseries_mean.npy
├─ parcel_center_timeseries_median.npy
├─ parcel_boundary_timeseries_mean.npy
├─ parcel_boundary_timeseries_median.npy
├─ parcel_all_timeseries_mean.npy
├─ parcel_all_timeseries_median.npy
└─ parcel_timeseries_summary.npy
```

---

## 7. Stage 5：Core–Boundary 差异

代码：

```text
stage5_center_boundary.py
```

分析核心和边界的：

- 时相差；
- 绝对差；
- 均值差；
- 标准差差异；
- 振幅差；
- 边界比例。

输出：

```text
05_center_boundary/
├─ parcel_boundary_center_difference.npy
└─ figures/
```

---

## 8. MeanSTD

代码：

```text
stage6_anomaly_detection.py
```

主入口参数：

```text
K = 2.0
aggregation = mean
```

输出目录：

```text
06_anomaly_k2.0/
```

---

## 9. MedianMAD

代码：

```text
run_prpad_threshold_sensitivity_fast.py
```

主运行器传入：

```text
K = 2.0
aggregation = mean
```

输出目录：

```text
06_prpad_mad_k2.0/
```

---

## 10. BA-PRPAD

代码：

```text
stage6_ba_prpad.py
```

主要逻辑：

1. 每个地块用核心像素 median 得到核心曲线；
2. 从同年、同区域、同作物的其他地块构建 leave-one-out median/MAD 参考；
3. 核心阈值权重 1.0；
4. 边界阈值权重 1.5；
5. 核心异常像素比例达到 `tau=0.40` 时，地块该时相判为异常候选。

输出目录：

```text
06_ba_prpad_k2p0_tau0p4_bw1p5/
```

主要表：

```text
parcel_core_timeseries.npy
pixel_anomaly_records.npy
pixel_anomaly_summary_by_parcel.npy
pixel_anomaly_summary_by_time.npy
parcel_anomaly_records.npy
parcel_anomaly_summary.npy
pixel_vs_parcel_anomaly_comparison.npy
experiment_summary.txt
```

---

## 11. ParcelMeanSTD 与 IForestTime

代码：

```text
stage6_additional_baselines.py
```

输出：

```text
06_extra_parcel_meanstd_k2p0_tau0p4/
06_extra_iforest_time_contam0p1_tau0p4/
```

---

## 12. 五方法汇总

代码：

```text
pycharm_run.py → TASK="summary"
```

输出：

```text
summary_<years>_<regions>_<n>units/
├─ year_region_method_summary.npy
├─ year_macro_region_mean_summary.npy
├─ overall_macro_year_region_summary.npy
└─ pooled_parcel_summary.npy
```

汇总同时保留不同 PPD/BFAC 历史口径字段，不能在未审校前直接混合使用。

---

## 13. 扩展实验

### Tau 敏感性

```text
TASK="tau-sensitivity"
```

每个 tau 会建立独立 BA-PRPAD 输出目录。

### 边界权重消融

```text
TASK="wb-ablation"
```

比较 `wb=1.0` 与 `wb=1.5`。

### 边界扰动

```text
TASK="boundary-perturbation"
```

每个模式重新生成：

```text
03_pixel_timeseries_<mode>/
04_parcel_timeseries_<mode>/
05_center_boundary_<mode>/
06_ba_prpad_<mode>_.../
```

### 扩展汇总

```text
TASK="extended-summary"
```

输出：

```text
extended_summary_<years>_<regions>/extended_experiment_summary.npy
```

---

## 14. AI4Boundaries

代码：

```text
ai4b_boundary_statistics_filtered.py
ai4b_boundary_perturbation_filtered.py
plot_ai4b_filtered_results.py
```

作用：

- 验证真实农业地块边界带占比；
- 分析地块面积与边界占比的关系；
- 分析腐蚀、膨胀和平移导致的几何变化。

AI4Boundaries 不参与 Sen4AgriNet 主方法的逐地块异常判断。

---

## 15. NPY 表格格式

表格以 NumPy structured array 保存：

```python
import numpy as np
arr = np.load(path, allow_pickle=False, mmap_mode="r")
```

优点：

- 无 CSV 文本解析；
- 数值直接二进制存储；
- 支持内存映射；
- `allow_pickle=False`；
- Stage 3 可分块读取和恢复。

限制：

- 不如 CSV 方便直接用文本编辑器查看；
- 字符串字段使用固定宽度 Unicode；
- 算法本身仍可能成为主要耗时。

---

## 16. 日志和停止条件

日志：

```text
logs/pycharm_<dataset>_<task>_<units>_<timestamp>.log
```

停止并检查的情况：

- `Bad file count > 0`；
- Stage 3 报告存在 failed files；
- Stage 3 存在 missing parcels；
- Stage 4 聚合数量异常；
- 内存不足；
- 输出目录参数不是 `K=2.0, tau=0.40, wb=1.5`；
- 汇总缺少某一种方法。

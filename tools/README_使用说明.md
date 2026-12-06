# BA-PRPAD 第一篇：P0/P1 补充实验启动包（2026-11-28）

**严格区分：** 本包首先执行只读预检；不代表已完成 P0 或 P1。由于当前只能获取服务器路径与文件名，未获取历史源代码和冻结输出的实际字段结构，不能安全地直接修改 Stage15 或重新运行 Stage16。

## 1. 目标与固定路径

- 工作区：`/data/sy/BA-PRAD`
- Sen4AgriNet：`/data/sy/BA-PRAD/datasets/Sen4AgriNet/data`
- BA-PRPAD 源代码：`/data/sy/BA-PRAD/baidu_download/BA_PRPAD_repro_final_v1`
- 历史输出：`/data/sy/BA-PRAD/baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1`
- **新输出**：`/data/sy/BA-PRAD/supplement_P0_P1/STEP01_时间戳`
- 第二篇项目 `/data/sy/BA_PRPAD_DL_Paper2` 完全不参与本实验。

## 2. 使用 Xftp 上传

将本包文件夹中的 `step01_preflight.py` 上传至：

`/data/sy/BA-PRAD/tools/step01_preflight.py`

在 Xshell 运行：

```bash
BASE=/data/sy/BA-PRAD
PY=/home/sy/miniforge3/bin/python
"$PY" -B "$BASE/tools/step01_preflight.py" --base "$BASE" 2>&1 | tee "$BASE/logs/BA_PRPAD_P0P1_step01_$(date +%Y%m%d_%H%M%S).log"
```

该命令不会修改原始实验代码、历史结果和 Sen4AgriNet `.nc` 数据；只读取路径、轻量表头、NumPy/Parquet 元信息、相关 Python 源码。不会重新 SHA256 扫描约129GiB 数据。

输出包括：`summary.txt`、`report.json`、`table_headers.json`、`candidate_result_files.csv`、`script_matches.csv`、`source_sha256.json`、`selected_code_readonly.tar.gz` 和 `STEP01_REPORT_TO_UPLOAD.zip`。

请将 **`STEP01_REPORT_TO_UPLOAD.zip`** 下载并上传至当前对话，以便精准连接正式576例 P0 得分表和 P1 注入脚本。由于此包包含历史代码片段，上传前可以自行检查是否含有敏感路径或私有配置。

## 3. P0 数据合同（下一步）

文件 `p0_tradeoff_from_normalized.py` 是已经实现的评价器，但需要先从正式 Stage16 冻结结果转换成以下 CSV 格式：

```csv
method,unit,case_id,time_id,case_type,is_event,score,split
```

其中：
- `method`：五方法之一；
- `unit`：真实年份 × 地区单元；
- `case_id`：冻结576例中的真实身份；
- `time_id`：原始 parcel-time 对齐键；
- `case_type`：`core`、`boundary`、`clean`；
- `is_event`：注入核心异常对应的观测时间为 `1`；
- `score`：**连续异常强度值（越大越异常）**，必须有真实文件映射；
- `split`：`calibration` / `test`，必须基于既有独立协议，不可悄悄把冻结测试集用作调阈集。

P0 评价器采用五方法共同可评价的 parcel-time 样本，评估 `core + is_event=1` 的受控异常检出，与 `clean` 干净对照上的背景响应。边界注入案例不能与未经修改的 `clean` 样本混作真实负类。输出曲线、等负担表和统计元信息；若使用 `--mode descriptive` 从原测试集选等负担阈值，只能称为事后探索性比较。

运行示例（**正式的 `normalized.csv` 必须在核对历史 Stage16 真实字段后才能构造**）：

```bash
BASE=/data/sy/BA-PRAD
PY=/home/sy/miniforge3/bin/python
"$PY" -B "$BASE/tools/p0_tradeoff_from_normalized.py" \
  --input "$BASE/supplement_P0_P1/p0_normalized_verified.csv" \
  --output "$BASE/supplement_P0_P1/P0_DESCRIPTIVE_$(date +%Y%m%d_%H%M%S)" \
  --mode descriptive
```

如能独立确认正常校准样本，`--mode calibrated` 会严格只在该校准集合上选择每个方法对应目标负担的阈值。

## 4. P1 固定 ΔNDVI 实验合同（下一步）

P1 必须沿用 Stage15 已冻结的576例身份、3时相事件窗口、原始2019/2020×TCF/TCG/TDG 六单元、五方法同一评价口径，避免在生成固定绝对偏移时改动其它实验条件。

- 待核对 `15e_generate_full_benchmark_cases.py` 与 `15e_generate_full_benchmark_cases_FIXED_SAVEZ_FILE_KEY.py` 等修复版实际关系及正式冻结日志，不能仅凭文件名选最终代码。
- 新偏移幅度预注册建议：`-0.05, -0.10, -0.15` NDVI（必须报告每次实际偏移及裁剪率）。固定扰动与 MAD 参考尺度脱钩。
- 保持原地块 mask、缺失值、注入空间（core / boundary）和固定事件日不变。
- 将新案例输出到新目录，**不能覆盖 Stage15/Stage16 历史输出**。
- 在数据锁定条件下用五个原始方法重新推理评价。模型参考必须来自不被干预的原始数据。
- P1 先比较不同偏移下的受控检出；不将半合成结论宣称为真实受损地块的检测精度。
- `FigS_UnitStability` 如在服务器找到，核对它是不是同一参数、同一指标的六单元稳定性表；单元内稳定性不等于跨域独立测试。

## 5. 停机条件

1. 如果找不到五方法**连续得分**，不得假装二元预测具有任意阈值扫描能力。
2. 如果冻结案例身份/事件日无法从 Stage15/16 结果精确恢复，先找正确日志和主结果文件，不重新生成随机案例。
3. 如果历史运行来源有 `FIXED` 与非 `FIXED` 的冲突，以冻结证据、SHA和审计日志为准，不以文件名推测。
4. 原始历史项目和 NC 数据不移动、不重命名、不覆盖。

# BA-PRPAD STEP05 PATH A — exploratory decision-score study

运行：将整个 ZIP 上传至 `/data/sy/BA-PRAD/tools`，`unzip -n` 后执行 `bash /data/sy/BA-PRAD/tools/BA_PRPAD_STEP05_PATHA_20261129/run_step05.sh`。
默认 STEP04 来源为 `/data/sy/BA-PRAD/supplement_P0_P1/STEP04_20261129_135620_17320`；可用 `STEP04_ROOT=/actual/path` 覆盖。默认 Python `/data/sy/envs/ba_prpad_paper2/bin/python`，可用 PY 覆盖。CPU 六单元并行，`WORKERS=3` 可降低内存压力。无 GPU、无 IForest 重训、无 NC 读取、无历史文件写入。依赖 numpy/pandas，继承已运行成功的 STEP04 环境。输出新目录，自动打包 PASS 或中止日志。

## 冻结变体
- BA-PRPAD (A0): 原 40% core voting 的等价连续分数，即第 ceil(0.4*n) 大的像元绝对标准化偏差。
- A1/A2/A3: 分母 max(sigma, 0.03/0.05/0.08)，投票不变。
- A4_Combined: hypot(sigma, 1.4826*median(abs(coreNDVI - median(coreNDVI))))，投票不变。
- A5/A6: abs(core mean/median - reference median)/sigma。
- STEP05 的 A4 不是历史 Stage18 A4。只测试决策评分，不生成或改变空间诊断图。无效参考时相仍按原门禁排除（不把 sigma=0 或样本不足的时相强行纳入），故尺度下限仅检验正的小尺度。当前时相本身用于 intra MAD，无反事实干净样本输入。双侧绝对偏差保持不变。

## 评价
- 复用 STEP04 的五档剂量、裁剪门禁、576例索引、固定校准/保留对照划分（3137/2810条），基线得分直接复用并核对 SHA256。计算时核验原始案例和参考缓存的 SHA256，重放 BA 原始、固定剂量、干净对照分数以及裁剪标记；无需环境排查。
- 全量、逐剂量合格、五档共同合格（146个核心案例438时相）均报告。原MAD在共同集另行比较。
- 每个方法按原校准对照独立计算 101 个分位数阈值（严格 score > threshold）。实际背景负担 0–30% 的插值归一化面积：重复负担取最高检出率，线性插值，无外推；如需要，补显式零报警端点。不是 AUROC，也非真实 FPR。
- 共同合格核心案例按 unit 分层、SHA256('PATHA_V1|'+UID) 固定排序拆半。探索组用校准背景评估，按五剂量等权平均 pAUC 选唯一候选（同分按名字）；内部检查用另一半核心案例和原保留背景。全部变体均报告，不凭内部检查结果重新挑选。探索和检查均来自已见基准，不是独立测试。
- 探索工程门槛（不是统计显著性或正式非劣效试验）：内部检查五剂量平均 pAUC 比 BA 原版提升 >=0.03，且距 MedianMAD <=0.02（允许超过），并单列距 IForestTime <=0.02。只有满足前两项才考虑后续独立验证；同时满足三项为更强候选。报告逐剂量实际差异，不以平均值替代逐剂量观察。
- A5 与 MedianMAD 比较精确分数接近比例与 Spearman 排序相关，避免将已有方法重新命名为新创新。边界扰动下检查核心评分不变；不证明真实空间准确性。

## 输出
`STEP05_candidate_summary.csv` 五档均值、选中候选和内部检查差值；`STEP05_pauc.csv` 每剂量/轨道；`STEP05_calibrated.csv` 六目标校准负担与实际负担；`STEP05_curves.csv` 曲线；`STEP05_actual_burden_descriptive.csv` 实际负担插值；`STEP05_coremean_equivalence.csv` 等价性；`STEP05_internal_positive_split.csv` 分组；`STEP05_new_*_scores.csv` 新方法及 BA 重放原始分数；`STEP05_audit.json` 门槛结果。上传 `STEP05_RESULTS_TO_UPLOAD.zip`。

本地测试：`python selftest.py /path/to/extracted_STEP04_results`（候选使用模拟复制分数测试报告，不能作为实验结果）。真实服务器候选计算未运行。所有旧实验不覆盖。禁止将探索结果写成外部独立泛化结论；后续如采用新公式，必须在独立案例及真实场景重新验证地块决策和空间/地块输出一致性。

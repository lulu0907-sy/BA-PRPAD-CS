# BA-PRPAD P0/P1 STEP02（2026-11-28）

## 本包根据 STEP01 的真实服务器目录和 Stage 15/16 源码编写

研究对象：第一篇 BA-PRPAD，不是 BA-TRAE；不使用第二篇 `BA_PRPAD_DL_Paper2` 的 Test 数据。所有历史输入保持只读。

### 已从 STEP01 验证

- 数据集六单元合计 3869 NC 完整；无需重新下载。
- 源代码根目录：`/data/sy/BA-PRAD/baidu_download/BA_PRPAD_repro_final_v1`
- Stage 16 BA-PRPAD 预测掩膜 576 个；四种基线合计 2304 个，保存有连续分数。
- Stage 15 的 `full_generated_case_index.csv` 提供 576 例、clean/injected NPZ 位置；若旧清单保留历史机器绝对路径，优先用本机真实文件和冻结 case UID 定位，再核验 SHA256。
- 已发现 `publication_package_v1/table3_unit_stability.csv`；P0 将在找到时复制到新目录。

### Xftp 上传和 Xshell 运行

将 `BA_PRPAD_P0P1_STEP02_20261128.zip` 上传到 `/data/sy/BA-PRAD/tools/`：

```bash
BASE=/data/sy/BA-PRAD
cd "$BASE/tools"
unzip -n BA_PRPAD_P0P1_STEP02_20261128.zip -d "$BASE/tools"
bash "$BASE/tools/BA_PRPAD_P0P1_STEP02_20261128/run_step02_on_server.sh"
```

如提示 NO_NUMPY_PYTHON_FOUND：

```bash
/home/sy/miniforge3/bin/conda create -y --prefix /data/sy/BA-PRAD/envs/p0p1 python=3.11 numpy matplotlib
bash /data/sy/BA-PRAD/tools/BA_PRPAD_P0P1_STEP02_20261128/run_step02_on_server.sh
```

若现有 conda 已有相同环境且包含 numpy，无需重复安装。脚本不会自动安装软件。

### P0 怎么计算

- 固定 τ=0.40；BA-PRPAD 对每个地块时间，从核心像元的有限异常分数中取第 `ceil(τ × n_core_valid)` 大值，成为与原判定在任意 K 下等价的连续地块分数。
- MeanSTD、MedianMAD、ParcelMeanSTD 使用冻结结果保存的 `clean/injected_parcel_score`；IForestTime 使用已有 `-score_samples` 分数。
- 576例全数审核：192 core-level-shift，192 boundary-only，192 clean-control；原有 BA-PRPAD K=2.0 必须严格复现 96.70% 事件检测和24.57%共同可评价背景负担，否则停止。
- 每单元32个 clean-control 病例固定随机哈希选16个仅校准阈值、16个作为独立未校准干净背景评估；192 core-level-shift 的576个阳性时相仅用于最终评估。阈值选择不用注入阳性标签。
- 对5个方法分别计算背景负担5%/10%/15%/20%/25%/30%的**校准目标**、实际 held-out 背景负担及阳性检出率；实际 held-out 负担不保证严格等于目标。
- IForestTime 原生模型.predict 使用分作物/时间的 cutoff；本实验额外统一在保存的连续分数上重新校准全局阈值，属于独立重新阈值评价，不是复现原始IForestTime决策规则。审稿论文应明确此差别。
- 无真实完整异常真值，本表为背景报警负担，不得称自然真实 FPR。区分“仅有注入阳性”的受控评价。

### P1 怎么计算

- 原 Stage 15 clean NDVI、有效掩膜、中心/边界掩膜、case UID、三时相注入窗口及 GT 不变。
- 用方法无关的固定绝对 NDVI 负向偏移 0.05/0.10/0.15 替代原来的 `2.5 × BA-PRPAD reference_sigma`。这仅消除**扰动幅度**的 MAD 耦合；由于复用原筛选出来的576例及事件窗口，不是完全外部独立基准，正文应如实说明。
- 生成**新的** 3×576=1728 个 injected NPZ，在 `/data/sy/BA-PRAD/supplement_P0_P1/STEP02_P1_fixed_delta_v1`。原 Stage 15 原件不覆盖。
- 检查每例实际偏移、地块边界掩膜、裁剪比率和样本可用性，并将原 Stage 16 BA-PRPAD 的 frozen clean/injected 决策在原 `2.5×MAD` 数据上先复现后才计算固定偏移。
- 当前 P1 只计算 BA-PRPAD 初步事件检出率；**还没有重新计算 MeanSTD、MedianMAD、ParcelMeanSTD、IForestTime 的固定偏移五方法结果。** 不要据此声称 P1 公平对照已完成。
- 若某个幅度出现裁剪超标（单例 >5% 或单时刻 >10%），会标为 `ready_for_five_method_rerun=false`，不得直接把该幅度当成通过裁剪门禁。

### 结果上传

运行完成后发送：

`/data/sy/BA-PRAD/supplement_P0_P1/STEP02_RESULTS_TO_UPLOAD.zip`

此报告 ZIP 不包含大体积 1728 个新 NPZ，仅包含 P0 结果、P1 审计和样本映射。下一步根据 P1 的裁剪和方法结果设定运行五方法正式对照，并将 `FigS_UnitStability` 结果整合到正文。

### 安全限制

- 运行前会拒绝覆盖任何已有目标输出目录；如需要重跑，不要删除历史结果，使用新的 `--out` 路径。
- 如果原始指标无法复现，P0 会报 `P0_STOP` 并中止，不产生虚假性能报告。
- 不调用 Stage 15/16 历史执行入口，以免触发历史脚本中写死的输出路径。
- 不篡改真实 GT，不解封 BA-TRAE 的 Test 集。

### 本地软件检验（非真实实验结果）

脚本已经在独立构造的576例模拟文件上通过端到端测试，覆盖冻结指标重放、P0表格生成、P1三幅度新NPZ、裁剪门禁和报告 ZIP。模拟数据不是实际 Sen4AgriNet，产生的数值不可写入论文。可运行 `python selftest_synthetic.py` 验证核心计算公式。

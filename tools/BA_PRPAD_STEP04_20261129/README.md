# BA-PRPAD 第一篇论文 STEP04（2026-11-29）

## 目标
直接复用 STEP03-B FIX03 的历史训练输入、方法实现和 STEP02 的分数阈值协议，补齐固定 NDVI 降幅 0.20、0.25 两档；在 0.05/0.10/0.15/0.20/0.25 五档下统一比较五方法。

## 服务器执行
将整个 ZIP 上传到 /data/sy/BA-PRAD/tools，执行：

```bash
BASE=/data/sy/BA-PRAD
cd "$BASE/tools"
unzip -n BA_PRPAD_STEP04_20261129.zip -d "$BASE/tools"
bash "$BASE/tools/BA_PRPAD_STEP04_20261129/run_step04.sh"
```

使用已经验证的 /data/sy/envs/ba_prpad_paper2/bin/python，不安装包、不重新下载数据、不运行独立环境排查，不覆盖 Stage15–19 或 STEP02/03。只创建一个新的 supplement_P0_P1/STEP04_* 目录。建议使用 screen 运行；中断后重新启动会创建另一个独立目录，当前版本不支持断点续算。

## 实验协议
- 保留原始576案例：192核心异常（576阳性时相）、192边界扰动、192干净对照；保留注入空间和三时相窗口。以 Stage15 原始干净NDVI在内存中生成五档，不保存新增大体积NPZ；固定负向偏移使用 max(x-d,-0.1)，按 STEP02 的 float32 存储精度模拟输入。
- 保留原案例裁剪门禁：案例裁剪比例>5%或任一注入时相>10%则该案例不合格。输出全量描述、逐剂量合格、五档共同合格三个轨道。背景负担仍使用全部192干净案例的共同有效时相；干净对照不发生注入。
- 直接使用 FIX03 已核验的原始 04_parcel_timeseries 路径及SHA，不再递归搜索边界扰动版本；必要身份核验与计算合并。IForestTime 每单元重新拟合一次（历史未保存模型），五档共享，保留原模型决策与重放检查。其余方法复用冻结参考；前三档对照 FIX03 全部11520条事件判定，确认不是新协议。
- 原冻结工作点：BA K=2/tau=.4；三种统计基线原K=2；IForestTime 原分作物/分时相 predict。另提供 P0 全球连续分数扫描，严格复用 STEP02 的 96/96 对照案例划分及505个方法×阈值网格。所有新分数按历史 float32 缓存精度计算 P0 规则；原工作点仍以原预测规则计算。P0 的 IForestTime 全球阈值与原 predict 不同。校准目标5/10/15/20/25/30%，实际测试负担另列。测试负担15/20/22/30%插值和0–30%归一化面积仅事后描述，不是独立测试或真实FPR/AUROC。
- 不增加A4消融或tau扫描；不根据结果追加剂量；不涉及第二篇BA-TRAE。

## 主要输出
- STEP04_fixed_threshold_summary.csv：五档×五方法×三轨道的原工作点检出、持续性指标及背景负担。
- STEP04_calibrated_burden.csv：原P0六档校准目标，列实际保留集负担、检出和事件持续性。
- STEP04_curves.csv：全101档阈值网格（五方法、五剂量、三个轨道）。
- STEP04_actual_burden_descriptive.csv / STEP04_partial_area_descriptive.csv：共同合格集事后实际负担插值/区间面积，无支撑不外推。
- STEP04_clipping_audit.csv：2880条案例×剂量审计；逐案例实现剂量及裁剪率。
- STEP04_event_scores.csv：19200条事件记录（核心14400逐时相分数、边界4800案例级新增触发计数，边界行无连续分数）；STEP04_clean_scores.csv：29735条方法×共同有效对照时相分数。
- STEP04_original_mad_matched.csv：原MAD基准在全量及五档共同合格集合上对照；STEP04_original_mad_scores.csv：原阳性时相连续分数。
- STEP04_unit_summary.csv / STEP04_boundary_summary.csv：共同合格单元和边界新增触发统计。
- STEP04_audit.json：协议、覆盖数、排除身份与来源哈希；STEP04_status.txt、STEP04_server.log、STEP04_file_manifest.json。

成功标志 STEP04_STATUS=PASS，上传终端打印的 STEP04_RESULTS_TO_UPLOAD.zip。失败也打包日志；不得将部分输出当成正式结果。仅做了本地语法、真实前序结果结构/计数、核心函数及合成评分端到端报告测试，未访问服务器执行新增实验。

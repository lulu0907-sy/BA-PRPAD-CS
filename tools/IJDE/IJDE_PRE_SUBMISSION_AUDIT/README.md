# IJDE 投稿前证据核查（2026-12-18）

只读核查，不重新训练、不重抽样、不修改阈值或冻结结果。

## 已核实

- 冻结 F02 的 DEV/HOLD 1152 个身份按 (year, parcel_id) 连接，恰有两组交叉同号。2019/893600：DEV TCF patch_06_00 core_level_shift；HOLD TCG patch_06_27 clean_control。2020/1535629：DEV TCF patch_05_00 clean_control；HOLD TCG patch_05_27 core_level_shift。完整身份不重复；同号不证明实际地理重叠，也不证明地理分离。
- STEP05 原始校准 score CSV 的 SHA256 与 F02 input_sha256.csv 匹配；96 个校准身份，每单元16。按 F02 源码 (region, parcel_id) across years 排除 HOLD 576 个身份，calibration 与 HOLD 排除键交集0；校准全部属于共享拟合候选行。归档输出显示96/96均有有限 IForestTime 分数，共3249个原始有效日期；用于六方法共同支持阈值校准的3051个观测均有有限IF分数。fit 指模型输入训练样本，不指每棵树实际子抽样。原始 Stage4 数组需本地再次直接重放。
- BARC 原始来源： https://github.com/AmeyGohil/hack-the-harvest ，04_Evaluation/BARC_Corn.2021-2023.gpkg。在线确认公开。GPKG SHA256 9647257991ab9466d578743bc407093232fab40606bc8c5d90113039a6a50c40；notebook SHA256 8ccf44381e1d38fa69d30385e883bfe623a9ebc0397aee6b4e5b0b06fd37926a。历史下载审计6个目标中2个通过；GPKG本身通过，但不代表全部仓库文件下载成功。2021–2023多边形为2019分析代理边界，并非已认证的2019原始地块真值。
- 公开论文仓库 https://github.com/lulu0907-sy/BA-PRPAD-CS 实际可访问，main 最新 commit abbcc03473e9ebad67ebe56538959635c7ee9e7e；v1.0.0。在线图号映射 https://github.com/lulu0907-sy/BA-PRPAD-CS/blob/main/docs/FIGURE_MAPPING.md 仍是 IEEE v7 图1–9，Fig8–9才有冻结果重绘通过（非像素一致）；Fig3–7仅历史候选渲染器；1–2手绘。已比对公开 README 中 Level1 SHA256 和 Library ZIP 一致：6ec4309259738f22fa98ed21b174fdbfd4950b9c310966e996e755ecd87a2b88。
- IJDE 新6主图+4附图映射见 IJDE_FIGURE_MAPPING_PROPOSED.csv，根据 Integrated 6main caption/README 和 V5 实际函数名核对；尚未验证新脚本已发布，也未认证最终手工/PPT PDF组装字节级一致性。旧公开图号清单不能直接作为 IJDE 图号清单。

## 本地服务器待做

归档提供了原始 NC 清单（3869文件，138374395820 bytes），不是边缘地块统计。本次环境没有原始 NC、Sen4AgriNet 原始矢量或Stage4数组，不能给出原始多边形重叠面积或实际切片边缘地块数。打包固定输入，不需要重跑实验。脚本读取实际 parcel label 二维数组，按最外圈行/列计数，每个完整身份去重，分别报告131528 eligible、131401 common-valid、576 DEV、576 HOLD、96 calibration及原始切片记录。--all-raw 扫描3869清单文件；不加仅扫描包含冻结身份的切片，raw统计会明确标注为选中patch。边缘接触不等于被截断，也不等于完整多边形重叠。

使用既有 Python 环境（numpy/pandas/netCDF4，矢量核查另需 geopandas/shapely/GDAL）。--stage4-root 为 output_npy_v1。脚本验证6个原始 Stage4 mean 文件哈希，逐作物逐日期比较 n_train，核对3051个实际校准日期进入成功拟合模型。仅写新输出目录，失败即停并保存状态。未在真实原始数据上运行；仅完成语法、CLI和合成边缘掩膜测试。

命令（在解压后的 IJDE_PRE_SUBMISSION_AUDIT 目录执行）：

    BASE=/data/sy/BA-PRAD
    PY=/data/sy/envs/ba_prpad_paper2/bin/python
    "$PY" audit_raw_inputs.py --nc-root "$BASE/datasets/Sen4AgriNet/data" --stage4-root "$BASE/baidu_download/BA_PRPAD_repro_final_v1/output_npy_v1" --all-raw --out "$BASE/IJDE_PRE_SUBMISSION_AUDIT_$(date +%Y%m%d_%H%M%S)"

如果原始矢量存在，在 original_vectors_template.csv 四行填入原始记录的 vector_path（绝对路径）、layer（可空）、id_column；若编号多次出现，提供精确选定源要素的 match_column、match_value；可填 SHA256。不可使用裁剪过的栅格矢量化结果冒充原始多边形。另加 --original-vectors <filled_manifest.csv>，脚本按 EPSG:3035 计算相交面积、IoU、双方相交面积比例、最小距离及接触，并输出几何SHA256。无原始矢量时保持 BLOCKED；匹配不唯一时停止，不按编号盲目拼接。

主要输出：edge_summary.csv、selected_parcel_edge_flags.csv.gz、collision_raster_edge_flags.csv、stage4_fit_by_unit.csv、actual_calibration_fit_observations.csv、original_polygon_overlap.csv（有原始矢量时）、audit_status.json。

## 证据来源

- PAPER1_TEMPORAL_FINAL_F02_FIX01_QNY8aO2c_RESULTS.tar.gz、paper1_temporal_final_F02_FIX01_v1.py
- STEP05_RESULTS_TO_UPLOAD.zip（STEP05_new_clean_scores.csv）
- PAPER1_TEMPORAL_STAGEA_GRdDyHFC_RESULTS.tar.gz（1152 identities、日期、reference pool）
- PAPER1_TEMPORAL_FINAL_F01_pOr3XjjV_RESULTS.tar.gz（131401 T2_SUPPORTED paired membership）
- BA-PRPAD-CS_LEVEL1_RESULTS.zip（StageB clean score支持）
- BA-PRPAD-CS_release_candidate_v3.zip（raw inventory及历史图号）
- R0_N03F05_GITHUB_BOUNDARY_SOURCE_20261210_192239.tar.gz
- IJDE_Figures_Integrated_6main.zip、IJDE_FIGURES_FINAL_V5.zip、GitHub实际公开页面。

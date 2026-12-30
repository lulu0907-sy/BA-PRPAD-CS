# IJDE 统计图绘图代码

本包按上一轮修订图号生成 **Fig. 3、Fig. 4 和 Fig. S1–S6**。当前数据已齐备，可直接生成这八张图。脚本沿用上一轮统计图的布局，以复审核验目录为主输入。补充的阈值和置信区间由公开冻结档案提取，BARC 采用稿件和原图报告的统计量。

## 运行

在这个目录运行以下命令。需要 Python 3.11+、NumPy、pandas 和 Matplotlib。依赖清单见 requirements.txt。本次用 Python 3.13 完成绘图。

~~~powershell
python source/rebuild.py
~~~

生成的 PDF、SVG 和 600 dpi PNG 分别位于 output/figures、output/svg 和 output/preview。默认一次生成八张。如只想更新指定图，可使用以下命令。

~~~powershell
python source/rebuild.py 3 S2 S6
python source/rebuild.py --data-dir 'D:/your_tables' --out 'D:/new_figures' 4 S1
~~~

每张图只要求表中列出的 CSV。替换数据时沿用列名、单位与实验水平。若样本规模、掩膜、剂量、预算或阈值规则变化，同步修订绘图代码中的版式标签和英文图注。新数据若改变图面的数值范围，也要检查横纵轴显示范围。

| 图 | 输入 CSV | 数据来源及口径 |
|---|---|---|
| 3 | coverage、supports、scale_diagnostic | 第二轮核验表。107 例、两档协同剂量、同一参照和冻结背景。22 个唯一条件，全覆盖按剂量去重。固定分母为事后诊断。 |
| 4 | uniform_actual20、cs_transfer、boundary_units | 第二轮核验表提供 113 例留出剂量比较和六个年瓦片消融。CS 转移表由归档重新生成，20% 为名义目标。 |
| S1 | method_ci、uniform_doses、uniform_units | 冻结归档提取五剂量均值区间。第二轮核验表提供逐剂量区间和逐单元点估计。 |
| S2 | F03_group_means | 按 F03_replot_192 重新汇总。192 例 DEV，固定降幅 0.15 与 0.25，20% 名义目标，两降幅共用背景。 |
| S3 | dev_tau、ablation、supports | 第二轮核验表。用 192 例紧凑掩膜显示投票比例，142 例显示组件消融，107/113/192 例显示嵌套分析。 |
| S4 | S4 | 修订稿表 8、表 11 和原图 6d。四田数据汇总，397 名额、396 个目标。 |
| S5 | S5 | 修订稿表 12。各窗口和日期支持组合分别有样本计数与相关系数。 |
| S6 | S6 | 原补图 S4 显示的八个区间，按原精度录入，396 个名额、396 个目标。 |

以上 CSV 内含各自的单位口径。支持度和 pAUC 差是数值差。只有明确以百分数或百分点命名的列才已乘 100。S4–S6 的来源和舍入约定见 source/BARC数据来源.md。旧版 evidence 与第二轮核验目录中主要重叠绘图表一致，当前打包采用第二轮表。

## 从冻结结果重建三个绘图表

无参数时，prepare_data.py 从包内的 F03_replot_192.csv 汇总出 F03_group_means.csv。提供已核验的 Level 1 ZIP 时，同时导出 cs_transfer.csv 和 method_ci.csv。该命令会更新这三张 CSV。归档校验与本文修订使用相同版本。 [公开结果发布页](https://github.com/lulu0907-sy/BA-PRPAD-CS/releases)

~~~powershell
python source/prepare_data.py
python source/prepare_data.py --level1 'D:/你的归档/BA-PRPAD-CS_LEVEL1_RESULTS.zip'
~~~

## 后续数据

当前图稿所需输入已经全部包含。只有要独立重算 BARC 结果、改样本或恢复地图时，才需要继续提供数据。最小字段和用途见 [还需哪些数据.md](还需哪些数据.md)。


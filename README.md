# 香港 2020 应急物资“空-地”协同动态配送

> 精细化时空视角下城市传染病防控应急物资“空-地”协同动态配送模式研究——**香港 2020 连片 7 区多源时空数据建模、多目标优化算法与 A\*+VO 复合避障实验代码与成果库**。

- **研究区**：九龙 5 区 + 葵青 + 沙田（`183.55 km²`，`517` 个 500 m 格网，`EPSG:2326`，14 所公立医院，29,558 栋建筑）
- **经济口径**：2020 港元（柴油 `13.50 HKD/L`、中电 `1.218 HKD/kWh`、固定基线 `340.0 HKD`）
- **地图与图式规范**：自然资源部标准地图 `GS(2019)4342号` / `GS(2019)4343号`（边界零修改、线划比例尺）；全套图件统一采用**中文宋体（`SimSun`）+ 英文/数字 `Times New Roman`**、300 DPI，流程图去底色且**字体全部加粗**，并在 `results/submission_figures/` 同步提供《测绘科学》要求的 **`.tif`（LZW 无损）、`.jpg`**（共 11 张）以及 **Visio 原生可编辑 `.vsdx` 流程图文件**（图 1 / 图 2 / 图 4 / 图 8，非位图粘贴）
- **写论文直达**：👉 **[论文写作素材总表（章节映射 / 参数表 / 实验表 / 合规图件）](docs/paper_writing_pack.md)** ｜ [与原论文差异与修改汇总](docs/hk_2020_modifications_and_comparison.md) ｜ [场景参数依据](data/processed/study_scenario_parameters_and_rationale.md)

---

## 快速开始（直接获取图与表格）

**方式一：无需安装任何软件，直接拿结果（推荐）**
1. **网页直接看**：点击 [docs/paper_writing_pack.md](docs/paper_writing_pack.md) 直接复制论文表格；或点击下方表格中的链接在线查看高清图与数据。
2. **一键下载到本地**：点击本页面右上角绿色 **`<> Code`** 按钮 → 选择 **`Download ZIP`** → 解压到电脑：
   - 所有实验高清图（`.png`）与 Excel 可直接打开的 `.csv` 数据表在 **`results/`** 文件夹内；
   - 可编辑机制/实验流程图（图 1 / 图 2 / 图 4 / 图 8 **原生 Visio `.vsdx`**，以及 `.drawio` / `.pptx` 源文件）与透明底图标素材库在 **`results/figures/`** 内；
   - **可直接投稿的 300 DPI `.tif`（LZW 无损）、`.jpg` 及 Visio 可编辑 `.vsdx` 全套图件**在 **`results/submission_figures/`** 内；
   - 地图底图成果（`study_mnr_*.png`）在**解压根目录**；
   - 论文写作汇总文档在 **`docs/paper_writing_pack.md`**，与原论文的修改对照汇总在 **`docs/hk_2020_modifications_and_comparison.md`**。

<details>
<summary><b>方式二：在本地重新运行实验代码（可选，适合开发者）</b></summary>

先安装 [`uv`](https://docs.astral.sh/uv/)，在项目根目录运行：

```bash
uv sync
.venv/Scripts/python.exe scripts/run_exp1_scip_validation.py       # 实验 1：SCIP vs 改进 NSGA-II (n=6)
.venv/Scripts/python.exe scripts/run_exp2_ablation_and_moea.py     # 实验 2：消融与 MOEA 对比 (450 轮)
.venv/Scripts/python.exe scripts/run_exp3_collaborative_and_vo.py  # 实验 3：协同效能与 A*+VO 仿真
```

</details>

---

## 实验与核心成果一览

| 实验 | 规模与设置 | 核心量化成果 | 结果文件与图件 |
|---|---|---|---|
| **实验 1：模型精确验证** | `n=6`（`S01–S06`）<br>SCIP 10.0 vs 改进 NSGA-II（5 轮） | • SCIP 求得 **11 个**全局最优解，与评价模型误差 `< 1e-12`<br>• 改进 NSGA-II 仅耗时 **7.83 s**（快 **16×**），3/5 轮 **11/11** 全命中，平均 `IGD = 0.0147`，`HV = 0.8921` | [对比图](results/exp1_scip_validation/exp1_scip_vs_nsga2_n6.png)<br>[汇总 JSON](results/exp1_scip_validation/exp1_results.json) |
| **实验 2：消融与算法对比** | `n=7, 12, 18` × 6 算法 × 25 轮<br>（共 **450** 轮，配对 Wilcoxon 检验） | • **消融（表 4）**：显著优于传统 NSGA-II，IGD 降 **22.1%–50.8%**、HV 升 **5.9%–44.4%**（`p < 0.03`）；定向变异主导收敛，精英档案优化均匀性（`n=12` SP=`0.0885`）<br>• **对比（表 5）**：全规模显著优于 MOEA/D（IGD 降 **38.7%–74.0%**，`p ≤ 0.0012`）；中小规模显著优于 SPEA2，`n=18` HV 高 **26.9%** | [对比图](results/exp2_ablation_and_moea/exp2_ablation_and_moea_plots.png)<br>[表 4](results/exp2_ablation_and_moea/exp2_ablation_table4.csv) ｜ [表 5](results/exp2_ablation_and_moea/exp2_comparison_table5.csv) |
| **实验 3：协同效能与动态避障** | `n=7, 14, 21` × 6 模式 × 25 轮<br>+ **75** 次 A\*+VO 动态仿真 | • **三目标同步优化（vs 纯卡车）**：时间 **-27.7%～-38.3%**、紧迫度 **-37.5%～-51.0%**、成本 **-3.9%～-12.2%**（香港高油价/低电价放大协同经济优势），硬时间窗成功率 **100%**（单目标时间 GA 在 `n=21` 跌至 **8.0%**）<br>• **VO 动态避障（表 6）**：触发 `23/75` 次，完整呈现切弯降本、绕飞增耗、降速非单调背离三类机制 | [图 5 模式](results/exp3_collaborative_and_vo/exp3_fig5_mode_comparison.png) ｜ [图 6 前沿](results/exp3_collaborative_and_vo/exp3_fig6_pareto_3d.png)<br>[图 7 避障](results/exp3_collaborative_and_vo/exp3_fig7_avoidance_zoom.png) ｜ [路径图](results/exp3_collaborative_and_vo/exp3_mnr_collaborative_routes_n21.png)<br>[效能表](results/exp3_collaborative_and_vo/exp3_mode_performance.csv) ｜ [表 6](results/exp3_collaborative_and_vo/exp3_table6_vo_costs.csv) |

---

## 期刊精修主图一览（图 1 – 图 8，300 DPI，宋体 + Times New Roman）

| **图 1：总体研究框架与技术路线图（去底色・全粗体，[`.vsdx`](results/submission_figures/fig1_research_framework.vsdx) / `.drawio`）** | **图 2：空-地协同配送机制示意图（去底色・全粗体，[`.vsdx`](results/submission_figures/fig2_collaborative_mechanism.vsdx) / `.pptx`）** |
| :---: | :---: |
| ![图 1 总体研究框架](results/figures/fig1_research_framework.png) | ![图 2 空-地协同配送机制](results/figures/fig2_collaborative_mechanism.png) |
| **图 3：医疗可达性与需求紧迫性空间格局（纯白底版）** | **图 4：实验设计方案（浅色分组填充・全粗体，[`.vsdx`](results/submission_figures/fig4_experiment_design.vsdx) / `.drawio`）** |
| ![图 3 医疗可达性与需求紧迫度](study_fig3_access_urgency_white.png) | ![图 4 实验设计方案](results/figures/fig4_experiment_design.png) |
| **图 5：不同规模下各配送模式综合效能对比** | **图 6：三维目标空间帕累托前沿对比** |
| ![图 5 配送模式对比](results/exp3_collaborative_and_vo/exp3_fig5_mode_comparison.png) | ![图 6 三维帕累托前沿](results/exp3_collaborative_and_vo/exp3_fig6_pareto_3d.png) |
| **图 7：无人机静态与动态避障路径规划结果** | **图 8：VO 动态避障机制示意图（去底色・全粗体，[`.vsdx`](results/submission_figures/fig8_vo_avoidance_mechanism.vsdx) / `.pptx`）** |
| ![图 7 静态与动态避障](results/exp3_collaborative_and_vo/exp3_fig7_avoidance_zoom.png) | ![图 8 VO动态避障机制](results/figures/fig8_vo_avoidance_mechanism.png) |

---

## 补充可视化图（实验扩展与底图对照）

> 以下图件为本研究的扩展实验可视化与标准底图对照版本（独立于对标原论文的图 1 – 图 8 主图序列），可供答辩展示、附录补充或审稿回复使用。

| **补充图 1：实验 1 模型精确验证（`n=6`，SCIP vs 改进 NSGA-II）** | **补充图 2：实验 2 消融与主流 MOEA 对比（`n=7, 12, 18`）** |
| :---: | :---: |
| ![实验 1 SCIP vs 改进 NSGA-II](results/exp1_scip_validation/exp1_scip_vs_nsga2_n6.png) | ![实验 2 消融与算法对比](results/exp2_ablation_and_moea/exp2_ablation_and_moea_plots.png) |
| **补充图 3：香港七区 `n=21` 空-地协同配送最优权衡路径图** | **补充图 4：图 3 自然资源部标准底图对照版（`GS(2019)4342号`）** |
| ![n=21 协同配送路径图](results/exp3_collaborative_and_vo/exp3_mnr_collaborative_routes_n21.png) | ![图 3 标准底图版](study_mnr_fig3_access_urgency.png) |

---

## 目录速览

- `docs/` — [论文写作素材总表](docs/paper_writing_pack.md)、[与原论文差异与修改汇总](docs/hk_2020_modifications_and_comparison.md)
- `src/air_ground/` — 核心模型、改进 NSGA-II、SCIP 求解器、MOEA/D・SPEA2・单目标 GA、A\*+VO 动态避障
- `scripts/` — 七区 GIS 数据管线、标准底图配准与 QGIS 出图、实验 1–3 与期刊字体重绘/格式导出脚本（`replot_exp_and_export.py`、`export_editable_vsdx.py`）
- `data/processed/` — [场景参数依据](data/processed/study_scenario_parameters_and_rationale.md)、模型配置 JSON、需求点/医院/栅格 GeoJSON、卡车与无人机 OD 矩阵（大体积原始数据已 `.gitignore`）
- `results/figures/` — 图 1 / 图 2 / 图 4 / 图 8 **原生 Visio 可编辑 `.vsdx`**、`.drawio` / `.pptx`、300 DPI `.png` 及 `assets/` 透明底素材与香港专题小图
- `results/submission_figures/` — 全套 11 张 300 DPI 投稿级 `.tif`（LZW 无损）与 `.jpg` 文件 + 4 张流程图/示意图原生 `.vsdx` 文件
- `results/exp*` — 实验 1–3 完整 CSV/JSON 原始数据与高清图件

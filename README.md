# Hong Kong 2020 Air-Ground Collaborative Emergency Medical Supply Delivery

精细化时空视角下城市传染病防控应急物资“空-地”协同动态配送模式研究（2020 年香港实景迁移、数学模型、多目标优化算法与 A\*+VO 动态避障完整复现）。

## 项目概况

- **研究区域**：香港 7 个陆域相连行政区（九龙五区：油尖旺、深水埗、九龙城、黄大仙、观塘 + 葵青区 + 沙田区，总边界面积 `183.55 km²`，有效 `500 m × 500 m` 核心人口栅格 `517` 个）
- **基准年份与坐标系**：`2020` 年，主投影坐标系 `EPSG:2326`（Hong Kong 1980 Grid），经济参数统一标定为 2020 港元口径（柴油 `13.50 HKD/L`、中电电价 `1.218 HKD/kWh`、固定基线 `340.0 HKD`）
- **标准底图合规**：基于自然资源部标准地图服务网站（`http://bzdt.ch.mnr.gov.cn/index.html`）下载的审图号 `GS(2019)4343号` 与 `GS(2019)4342号` 粤港澳大湾区标准地图制作，底图边界完全无修改，比例尺一律采用线划比例尺。

## 仓库目录结构

```text
.
├── docs/
│   └── paper_writing_pack.md        # 论文写作素材总表（章节映射、参数表、实验数据表、合规图件与讨论亮点）
├── src/air_ground/
│   ├── data_loader.py               # 香港 2020 七区场景数据与 OD 矩阵加载器
│   ├── model_core.py                # 空地协同三目标评价模型（式 1–11）、任务段编码修复、IGD/GD/HV/SP
│   ├── nsga2_improved.py            # 改进 NSGA-II（精英档案记忆回溯式 13 + 定向 Metropolis 变异式 14）
│   ├── scip_exact.py                # SCIP 10.0 精确 ε-约束法 MILP/MINLP 求解器
│   ├── moea_baselines.py            # MOEA/D 与 SPEA2 多目标对比基线算法
│   ├── ga_single_obj.py             # 单目标 GA（时间 / 成本 / 紧迫度）基线
│   └── vo_avoidance.py              # 5m 建筑栅格静态 A* 航迹提取 + 5 障碍物 VO 连续空间动态避障仿真
├── scripts/
│   ├── build_7dist_pipeline.py              # 七区多源空间数据管线与熵值法紧迫度评估
│   ├── build_stratified_demand_and_od.py    # 方案 B 路网赋速、S01–S21 分层抽样与卡车 OD
│   ├── compute_drone_static_astar.py        # 3m 建筑安全膨胀 + 5m 栅格静态 A* 避障矩阵
│   ├── prepare_mnr_basemap.py               # 自然资源部标准地图 EPS 栅格化与 EPSG:2326 配准
│   ├── setup_mnr_qgis_layout.py             # QGIS 标准地图版面与线划比例尺自动出图
│   ├── verify_scip_solver.py                # SCIP 10.0 精确求解器环境验证
│   ├── run_exp1_scip_validation.py          # 实验 1（3.4.1）：SCIP 精确前沿 vs 改进 NSGA-II (n=6)
│   ├── run_exp2_ablation_and_moea.py        # 实验 2（3.4.2–3.4.3）：消融与 MOEA/D・SPEA2 对比 (n=7,12,18 × 25)
│   └── run_exp3_collaborative_and_vo.py     # 实验 3（3.4.4）：6 种配送策略与 A*+VO 动态避障评估 (n=7,14,21 × 25)
├── data/processed/
│   ├── study_scenario_parameters_and_rationale.md  # 5 项场景参数与规则完整依据文档
│   ├── study_hk_2020_model_params.json             # 2020 香港模型结构化参数配置
│   ├── study_mnr_basemap_metadata.json             # 自然资源部标准底图元数据
│   ├── study_demand_top21_2020.geojson             # 跨七区分层高紧迫需求点 (S01–S21)
│   ├── study_depot_2020.geojson                    # 应急配送中心 (Depot)
│   ├── study_hospitals_public_2020.geojson         # 14 家公立医院
│   ├── study_grid_500m.geojson                     # 500m 栅格与熵值法紧迫度分级
│   ├── study_truck_od_top21.json / *.csv           # 方案 B 卡车 OD 时间/距离矩阵
│   └── study_drone_astar_od_top21.json / *.csv     # 无人机 5m 网格静态 A* 避障 OD 矩阵
├── results/
│   ├── exp1_scip_validation/        # SCIP n=6 精确前沿表、汇总 JSON 及三维对比图
│   ├── exp2_ablation_and_moea/      # 表 4 消融表、表 5 算法对比表、450 轮明细及对比图
│   └── exp3_collaborative_and_vo/   # 6 模式效能表、表 6 VO 避障代价表、图 5/6/7 及标准地图路径图
├── study_2020.qgz                   # QGIS 专题工程
├── study_mnr_urgency_map.png        # 区位总图与研究区紧迫性格局图
├── study_mnr_fig3_access_urgency.png# 医院可达性与需求紧迫性对比图
├── pyproject.toml / uv.lock         # Python 依赖环境 (uv)
└── README.md
```

> 注：大体积原始数据包（OSM `.pbf`、高德 2020 POI `2020.zip`、CHP 病例原始 GeoJSON、WorldPop 栅格及中间 `.gpkg`/`.tif` 图层）已通过 `.gitignore` 排除在版本控制之外，可通过 `scripts/` 中的管线脚本本地复现。

## 环境配置与复现运行

本项目使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 依赖（含 `geopandas`、`rasterio`、`networkx`、`scikit-image`、`pyscipopt`、`scipy`、`matplotlib` 等）：

```bash
uv sync

# 实验 1：n=6 SCIP 精确前沿 vs 改进 NSGA-II 收敛性验证
.venv/Scripts/python.exe scripts/run_exp1_scip_validation.py

# 实验 2：n=7, 12, 18 × 25 次 消融实验与 MOEA/D・SPEA2 对比
.venv/Scripts/python.exe scripts/run_exp2_ablation_and_moea.py

# 实验 3：n=7, 14, 21 × 25 次 6 种配送模式与 A*+VO 动态避障评估
.venv/Scripts/python.exe scripts/run_exp3_collaborative_and_vo.py
```

## 论文写作素材总表

撰写论文时可直接查阅 **[docs/paper_writing_pack.md](docs/paper_writing_pack.md)**，内含：
- **章节 → 图表/数据一一对应导航**（第 2–5 章）；
- **研究区 8 指标熵权表**与**香港 2020 物理/经济/算法参数依据表**；
- **实验一至三可直接入稿的排版汇总表**（含双侧配对 Wilcoxon 符号秩检验 $p$ 值及表 4/5/6 对应数据）；
- **8 张现成图件清单与自然资源部标准底图审图合规核查**；
- **4 条可直接用于结果分析与讨论的核心亮点结论**。

## 核心实验结果摘要

1. **实验 1 — SCIP 精确收敛性验证（`n=6`，`S01–S06`）**
   - SCIP 三方向 $\varepsilon$-约束法求得 `11` 个全局最优解（`status=optimal`），与 Python 评价模型最大绝对误差 `< 1e-12`。
   - 改进 NSGA-II 在 `3/5` 轮中 `100%` 命中全部 `11/11` 个精确最优解（5 轮平均归一化 `IGD = 0.0147`，并额外补充 `12` 个中间非支配解，归一化 `HV = 0.8921` 高于 SCIP 离散网格 `0.8795`）。
2. **实验 2 — 消融与多目标对比（`n=7, 12, 18` × `25` 次，共 `450` 轮）**
   - **消融（表 4）**：改进 NSGA-II 在全部规模下显著优于传统 NSGA-II（IGD 降幅 `22.1%–50.8%`，HV 增幅 `5.9%–44.4%`，Wilcoxon `p < 0.03`）；定向 Metropolis 变异主导收敛精度，精英档案回溯显著改善中大规模前沿均匀性（`n=12` SP 降至 `0.0885`，`p = 0.0125`）。
   - **横向对比（表 5）**：全规模三项指标显著优于 MOEA/D（IGD 降幅 `38.7%–74.0%`，`p ≤ 0.0012`）；中小规模显著优于 SPEA2（`p ≤ 0.0006`），大规模 `n=18` 均值全面占优（HV 高出 `26.9%`）。
3. **实验 3 — 协同配送效能与 A\*+VO 动态避障（`n=7, 14, 21` × `25` 次）**
   - **综合效能**：较纯卡车模式，空地协同在三组规模下平均配送时间缩短 **`27.7%–38.3%`**、总紧迫度降低 **`37.5%–51.0%`**；受香港高油价（`13.50 HKD/L`）与低电价（`1.218 HKD/kWh`）结构影响，总配送成本同时降低 **`3.9%–12.2%`**，任务无硬窗违约成功率保持 `100%`。
   - **动态避障（表 6）**：`23/75` 轮触发 VO 实时重规划，完整复现连续空间平滑降本、局部绕行增本及去程速度衰减导致的非单调紧迫度背离三类机制。

## 项目进度

- [x] 七区多源空间底库构建（路网、建筑、病例、人口、14 家公立医院、5 类人流 POI、熵值法紧迫度分级）
- [x] 自然资源部标准地图底图配准与线划比例尺 QGIS 出图规范
- [x] 5 项香港 2020 场景参数与规则定稿及底层 OD 矩阵同步
- [x] SCIP 精确验证（`n = 6`）与改进 NSGA-II 联调
- [x] 消融实验与多目标算法对比（`n = 7, 12, 18` × `25` 次）
- [x] 真实场景空地协同效能与 A\*+VO 动态避障仿真实验（`n = 7, 14, 21` × `25` 次）及合规路径出图

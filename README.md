# Hong Kong 2020 Air-Ground Collaborative Emergency Medical Supply Delivery

精细化时空视角下城市传染病防控应急物资“空-地”协同动态配送模式研究（2020 年香港实景迁移与仿真实现）。

## 项目概况

- **研究区域**：香港 7 个陆域相连行政区（九龙五区：油尖旺、深水埗、九龙城、黄大仙、观塘 + 葵青区 + 沙田区，总边界面积 `183.55 km²`，有效 `500 m × 500 m` 核心人口栅格 `517` 个）
- **基准年份与坐标系**：`2020` 年，主投影坐标系 `EPSG:2326`（Hong Kong 1980 Grid）
- **标准底图合规**：基于自然资源部标准地图服务网站（`http://bzdt.ch.mnr.gov.cn/index.html`）下载的审图号 `GS(2019)4343号` 与 `GS(2019)4342号` 粤港澳大湾区标准地图制作，底图边界完全无修改，比例尺一律采用线划比例尺。

## 仓库目录结构

```text
.
├── data/
│   └── processed/
│       ├── study_scenario_parameters_and_rationale.md  # 5 项场景参数与规则完整依据文档
│       ├── study_hk_2020_model_params.json             # 2020 香港模型结构化参数配置
│       ├── study_mnr_basemap_metadata.json             # 自然资源部标准底图元数据
│       ├── study_demand_top21_2020.geojson             # 跨七区分层高紧迫需求点 (S01–S21)
│       ├── study_depot_2020.geojson                    # 应急配送中心 (Depot)
│       ├── study_hospitals_public_2020.geojson         # 14 家公立医院
│       ├── study_grid_500m.geojson                     # 500m 栅格与熵值法紧迫度分级
│       ├── study_truck_od_top21.json / *.csv           # 方案 B 卡车 OD 时间/距离矩阵
│       └── study_drone_astar_od_top21.json / *.csv     # 无人机 5m 网格静态 A* 避障 OD 矩阵
├── scripts/
│   ├── build_7dist_pipeline.py                         # 七区多源空间数据管线与熵值法紧迫度评估
│   ├── build_stratified_demand_and_od.py               # 方案 B 路网赋速、S01–S21 分层抽样与卡车 OD
│   ├── compute_drone_static_astar.py                   # 3m 建筑安全膨胀 + 5m 栅格静态 A* 避障矩阵
│   ├── prepare_mnr_basemap.py                          # 自然资源部标准地图 EPS 栅格化与 EPSG:2326 配准
│   ├── setup_mnr_qgis_layout.py                        # QGIS 标准地图版面与线划比例尺自动出图
│   └── verify_scip_solver.py                           # SCIP 10.0 精确求解器环境验证
├── study_2020.qgz                                      # QGIS 专题工程
├── study_mnr_urgency_map.png                           # 区位总图与研究区紧迫性格局图
├── study_mnr_fig3_access_urgency.png                   # 医院可达性与需求紧迫性对比图
├── pyproject.toml / uv.lock                            # Python 依赖环境 (uv)
└── README.md
```

> 注：大体积原始数据包（OSM `.pbf`、高德 2020 POI `2020.zip`、CHP 病例原始 GeoJSON、WorldPop 栅格及中间 `.gpkg`/`.tif` 图层）已通过 `.gitignore` 排除在版本控制之外，可通过 `scripts/` 中的管线脚本本地复现。

## 环境配置

本项目使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 依赖（含 `geopandas`、`rasterio`、`networkx`、`scikit-image`、`pyscipopt` 等）：

```bash
uv sync
```

## 当前进度

- [x] 七区多源空间底库构建（路网、建筑、病例、人口、14 家公立医院、5 类人流 POI、熵值法紧迫度分级）
- [x] 自然资源部标准地图底图配准与线划比例尺 QGIS 出图规范
- [x] 5 项香港 2020 场景参数与规则定稿及底层 OD 矩阵同步（详见 `data/processed/study_scenario_parameters_and_rationale.md`）
- [ ] SCIP 精确验证（`n = 6`）与改进 NSGA-II 联调
- [ ] 消融实验与多目标算法对比（`n = 7, 12, 18` × `25` 次）
- [ ] 真实场景空地协同效能与 VO 动态避障仿真实验（`n = 7, 14, 21` × `25` 次）

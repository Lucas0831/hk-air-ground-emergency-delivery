import json
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import label
from shapely.geometry import Point

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
OUT_DIR = BASE_DIR / "data" / "processed"

# Scheme B: Hong Kong statutory HGV 70 km/h cap + urban operational speed reduction (Transport Department)
SCHEME_B_TRUCK_SPEEDS = {
    "motorway": 60.0,
    "motorway_link": 35.0,
    "trunk": 50.0,
    "trunk_link": 30.0,
    "primary": 30.0,
    "primary_link": 25.0,
    "secondary": 25.0,
    "secondary_link": 20.0,
}
CONNECTOR_SPEED_KMH = 15.0

# Scheme 5A: Cross-7-district stratified quotas summing to 21 (7 x 1, 2, 3 multiples)
QUOTAS_N21 = {
    "油尖旺區 Yau Tsim Mong District": 5,
    "觀塘區 Kwun Tong District": 3,
    "深水埗區 Sham Shui Po District": 3,
    "沙田區 Sha Tin District": 3,
    "九龍城區 Kowloon City District": 3,
    "黃大仙區 Wong Tai Sin District": 2,
    "葵青區 Kwai Tsing District": 2,
}


def main():
    grid = gpd.read_file(OUT_DIR / "study_grid_500m.gpkg")
    dists = gpd.read_file(OUT_DIR / "study_districts.gpkg").to_crs(2326)
    depot = gpd.read_file(OUT_DIR / "study_depot_2020.gpkg")
    roads = gpd.read_file(OUT_DIR / "study_roads_truck_topo.gpkg")

    # Apply Scheme B speeds directly to truck topology network
    roads["speed_kmh"] = roads["highway"].astype(str).map(SCHEME_B_TRUCK_SPEEDS).fillna(25.0)
    roads["time_h"] = (roads["length_m"] / 1000.0) / roads["speed_kmh"]
    roads.to_file(OUT_DIR / "study_roads_truck_topo.gpkg", driver="GPKG")
    roads.to_crs(4326).to_file(OUT_DIR / "study_roads_truck_topo.geojson", driver="GeoJSON")
    print(f"Updated study_roads_truck_topo with Scheme B speeds ({len(roads)} edges).")

    with rasterio.open(OUT_DIR / "study_obstacle_5m.tif") as src:
        obs_arr = src.read(1)
        obs_tr = src.transform
        height, width = obs_arr.shape

    lbl, _ = label(obs_arr == 0, structure=np.ones((3, 3)))
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    giant_id = int(np.argmax(counts))

    def snap_to_open_pad(pt: Point, max_radius_px: int = 80):
        c0, r0 = ~obs_tr * (pt.x, pt.y)
        r0, c0 = int(np.clip(r0, 0, height - 1)), int(np.clip(c0, 0, width - 1))
        if lbl[r0, c0] == giant_id:
            return pt.x, pt.y, 0.0
        best, best_d2 = None, 1e18
        for dr in range(-max_radius_px, max_radius_px + 1):
            rr = r0 + dr
            if rr < 0 or rr >= height:
                continue
            for dc in range(-max_radius_px, max_radius_px + 1):
                cc = c0 + dc
                if cc < 0 or cc >= width:
                    continue
                if lbl[rr, cc] == giant_id:
                    d2 = dr * dr + dc * dc
                    if d2 < best_d2:
                        best_d2 = d2
                        best = (rr, cc)
        if best is None:
            return pt.x, pt.y, -1.0
        px, py = obs_tr * (best[1] + 0.5, best[0] + 0.5)
        return float(px), float(py), float(np.hypot(px - pt.x, py - pt.y))

    core = grid[grid["is_core_cell"]].copy()
    core["centroid"] = core.geometry.centroid
    joined = gpd.sjoin(core.set_geometry("centroid"), dists[["name", "geometry"]], how="left", predicate="within")

    # Round 1: Top-1 highest urgency cell from each of the 7 districts (S01..S07 cover all 7 districts)
    # Round 2+: Remaining quota cells sorted globally by urgency_u0
    round1, rest = [], []
    for dname, q in QUOTAS_N21.items():
        sub = joined[joined["name"] == dname].sort_values("urgency_u0", ascending=False).head(q)
        round1.append(sub.iloc[0])
        if len(sub) > 1:
            rest.append(sub.iloc[1:])

    r1_df = pd.DataFrame(round1).sort_values("urgency_u0", ascending=False)
    rest_df = pd.concat(rest).sort_values("urgency_u0", ascending=False)
    sel = pd.concat([r1_df, rest_df]).reset_index(drop=True)

    sel["node_id"] = [f"S{i+1:02d}" for i in range(len(sel))]
    sel = sel.rename(columns={"name": "district_name"})

    # Scheme 2A: Time windows bound to urgency tier
    # Extreme urgency -> hard TW (phi=0), tight T_li = 1.5 h
    # High urgency -> soft TW (phi=1), deterministic seeded T_li in {1.5, 2.0} h
    rng = np.random.default_rng(2020)
    tw_is_soft, tw_late = [], []
    for _, r in sel.iterrows():
        if str(r["urgency_tier"]) == "极度紧迫":
            tw_is_soft.append(0)
            tw_late.append(1.5)
        else:
            tw_is_soft.append(1)
            tw_late.append(float(rng.choice([1.5, 2.0])))
    sel["tw_early_h"] = 0.5
    sel["tw_late_h"] = tw_late
    sel["tw_is_soft"] = tw_is_soft

    # Scheme 3A: Mixed payload (~20% heavy bulk > Q_drone=5.0 kg forced truck-only; ~80% 1.5..5.0 kg)
    # Pick top 4 by combined demographic/epidemic burden (pop_2020 + 200 * case_count)
    burden = sel["pop_2020"].astype(float) + 200.0 * sel["case_count"].astype(float)
    heavy_idx = set(burden.nlargest(4).index.tolist())
    heavy_vals = burden.loc[list(heavy_idx)]
    light_idx = [i for i in sel.index if i not in heavy_idx]
    light_u = sel.loc[light_idx, "urgency_u0"].astype(float)

    weights_kg = []
    is_heavy = []
    for i in sel.index:
        if i in heavy_idx:
            norm = (burden.loc[i] - heavy_vals.min()) / max(heavy_vals.max() - heavy_vals.min(), 1e-9)
            w = round(5.5 + 2.5 * float(norm), 2)
            weights_kg.append(w)
            is_heavy.append(1)
        else:
            norm = (sel.loc[i, "urgency_u0"] - light_u.min()) / max(light_u.max() - light_u.min(), 1e-9)
            w = round(1.5 + 3.5 * float(norm), 2)
            weights_kg.append(w)
            is_heavy.append(0)
    sel["demand_w_kg"] = weights_kg
    sel["is_heavy_truck_only"] = is_heavy

    sel_gdf = gpd.GeoDataFrame(sel.drop(columns=["index_right"], errors="ignore"), geometry=sel["centroid"], crs="EPSG:2326")
    sel_gdf["x_2326"] = sel_gdf.geometry.x
    sel_gdf["y_2326"] = sel_gdf.geometry.y

    pads = [snap_to_open_pad(g) for g in sel_gdf.geometry]
    sel_gdf["pad_x_2326"] = [p[0] for p in pads]
    sel_gdf["pad_y_2326"] = [p[1] for p in pads]
    sel_gdf["pad_snap_m"] = [round(p[2], 2) for p in pads]

    sel_gdf.to_file(OUT_DIR / "study_demand_top21_2020.gpkg", driver="GPKG")
    sel_gdf.to_crs(4326).to_file(OUT_DIR / "study_demand_top21_2020.geojson", driver="GeoJSON")
    print(f"Saved stratified Top-21 nodes (max pad_snap_m = {sel_gdf['pad_snap_m'].max():.2f} m):")
    print(sel_gdf[["node_id", "district_name", "urgency_u0", "urgency_tier", "tw_is_soft", "tw_late_h", "demand_w_kg", "is_heavy_truck_only"]].to_string(index=False))

    # Build Scheme B truck graph & OD matrix for DEPOT + S01..S21
    G = nx.Graph()
    for _, row in roads.iterrows():
        coords = list(row.geometry.coords)
        u = (round(coords[0][0], 1), round(coords[0][1], 1))
        v = (round(coords[-1][0], 1), round(coords[-1][1], 1))
        if u != v:
            if not G.has_edge(u, v) or row["time_h"] < G[u][v]["time_h"]:
                G.add_edge(u, v, length_m=float(row["length_m"]), time_h=float(row["time_h"]))

    gn = list(G.nodes())
    gn_arr = np.array(gn)

    def snap_road(pt: Point):
        d2 = (gn_arr[:, 0] - pt.x) ** 2 + (gn_arr[:, 1] - pt.y) ** 2
        i = int(np.argmin(d2))
        return gn[i], float(np.sqrt(d2[i]))

    d_row = depot.iloc[0]
    all_nodes = [{
        "node_id": "DEPOT", "grid_id": -1, "district_name": "九龍城區 Kowloon City District",
        "urgency_u0": 0.0, "urgency_tier": "Depot",
        "tw_early_h": 0.0, "tw_late_h": 99.0, "tw_is_soft": 1,
        "demand_w_kg": 0.0, "is_heavy_truck_only": 0,
        "pt": d_row.geometry,
        "pad_2326": [float(d_row["pad_x_2326"]), float(d_row["pad_y_2326"])],
        "pad_snap_m": float(d_row["pad_snap_m"]),
    }]
    for _, r in sel_gdf.iterrows():
        all_nodes.append({
            "node_id": r["node_id"], "grid_id": int(r["grid_id"]), "district_name": r["district_name"],
            "urgency_u0": float(r["urgency_u0"]), "urgency_tier": str(r["urgency_tier"]),
            "tw_early_h": float(r["tw_early_h"]), "tw_late_h": float(r["tw_late_h"]), "tw_is_soft": int(r["tw_is_soft"]),
            "demand_w_kg": float(r["demand_w_kg"]), "is_heavy_truck_only": int(r["is_heavy_truck_only"]),
            "pt": r.geometry,
            "pad_2326": [float(r["pad_x_2326"]), float(r["pad_y_2326"])],
            "pad_snap_m": float(r["pad_snap_m"]),
        })

    snapped = {}
    for item in all_nodes:
        nd, dist_m = snap_road(item["pt"])
        snapped[item["node_id"]] = {"graph_node": nd, "road_snap_m": round(dist_m, 2), **{k: v for k, v in item.items() if k != "pt"}}

    labels = [x["node_id"] for x in all_nodes]
    time_mat = pd.DataFrame(0.0, index=labels, columns=labels)
    dist_mat = pd.DataFrame(0.0, index=labels, columns=labels)
    for src_id in labels:
        lt, paths = nx.single_source_dijkstra(G, snapped[src_id]["graph_node"], weight="time_h")
        for dst_id in labels:
            if src_id == dst_id:
                continue
            dst_gn = snapped[dst_id]["graph_node"]
            p = paths[dst_gn]
            dr = sum(G[p[k]][p[k + 1]]["length_m"] for k in range(len(p) - 1))
            ds = snapped[src_id]["road_snap_m"] + snapped[dst_id]["road_snap_m"]
            time_mat.loc[src_id, dst_id] = round(lt[dst_gn] + (ds / 1000.0) / CONNECTOR_SPEED_KMH, 6)
            dist_mat.loc[src_id, dst_id] = round((dr + ds) / 1000.0, 5)

    od_payload = {
        "sampling": "stratified_7_districts_scheme_5a",
        "road_speed_rule": "scheme_b_hk_td_operational",
        "quotas_n21": QUOTAS_N21,
        "nodes": {
            k: {
                "grid_id": v["grid_id"], "district_name": v["district_name"],
                "urgency_u0": v["urgency_u0"], "urgency_tier": v["urgency_tier"],
                "tw_early_h": v["tw_early_h"], "tw_late_h": v["tw_late_h"], "tw_is_soft": v["tw_is_soft"],
                "demand_w_kg": v["demand_w_kg"], "is_heavy_truck_only": v["is_heavy_truck_only"],
                "road_snap_m": v["road_snap_m"],
                "graph_node_2326": list(v["graph_node"]), "pad_2326": v["pad_2326"], "pad_snap_m": v["pad_snap_m"],
            }
            for k, v in snapped.items()
        },
        "time_hours": time_mat.to_dict(),
        "distance_km": dist_mat.to_dict(),
    }
    with open(OUT_DIR / "study_truck_od_top21.json", "w", encoding="utf-8") as f:
        json.dump(od_payload, f, ensure_ascii=False, indent=2)
    time_mat.to_csv(OUT_DIR / "study_truck_od_time_h_top21.csv")
    dist_mat.to_csv(OUT_DIR / "study_truck_od_dist_km_top21.csv")

    print("\nGreedy pure-truck check under Scheme B (S01..Sn):")
    for k in [6, 7, 12, 14, 18, 21]:
        rem = [f"S{i:02d}" for i in range(1, k + 1)]
        cur, tt, td = "DEPOT", 0.0, 0.0
        arr = []
        while rem:
            nxt = min(rem, key=lambda x: time_mat.loc[cur, x])
            tt += time_mat.loc[cur, nxt]
            td += dist_mat.loc[cur, nxt]
            arr.append((nxt, tt))
            cur = nxt
            rem.remove(nxt)
        tt_ret = tt + time_mat.loc[cur, "DEPOT"]
        td_ret = td + dist_mat.loc[cur, "DEPOT"]
        over15 = sum(1 for _, t in arr if t > 1.5)
        hard_over = sum(1 for nid, t in arr if snapped[nid]["tw_is_soft"] == 0 and t > snapped[nid]["tw_late_h"])
        print(f"  n={k:2d}: last_cust={tt:.3f}h, return={tt_ret:.3f}h, dist={td_ret:.1f}km, >1.5h={over15}/{k}, hard_viol={hard_over}")

    # Update master study_hk_2020_model_params.json with all 5 finalized rules
    with open(OUT_DIR / "study_hk_2020_model_params.json", encoding="utf-8") as f:
        params = json.load(f)

    params["scenario_rules_finalized"] = {
        "rationale_doc": "data/processed/study_scenario_parameters_and_rationale.md",
        "item1_road_network_and_speed": {
            "scheme": "Scheme B (HK Cap.374 HGV 70 km/h cap + Transport Department urban operational reduction)",
            "topology": "undirected_4_tier_high_grade_network",
            "truck_speeds_kmh": SCHEME_B_TRUCK_SPEEDS,
            "connector_speed_kmh": CONNECTOR_SPEED_KMH,
        },
        "item2_time_window_and_urgency": {
            "scheme": "Scheme 2A (Urgency-tier bound hard/soft time windows)",
            "T_ei_hours": 0.5,
            "T_li_hours_choices": [1.5, 2.0],
            "hard_tw_rule": "极度紧迫 -> phi=0 (hard), T_li=1.5h",
            "soft_tw_rule": "高度紧迫 -> phi=1 (soft), seeded(2020) T_li in {1.5, 2.0}h",
            "early_reward_slope": 0.5,
            "early_reward_floor": 0.1,
            "a1": 2.0,
            "a2": 1.5,
            "hard_urgency_penalty": 100.0,
            "failure_threshold": 100000.0,
        },
        "item3_drone_payload_and_fixed_cost": {
            "scheme": "Scheme 3A (Mixed light/heavy payload) + 3-Cost-A (Unified 2020 HKD fixed baseline)",
            "Q_drone_kg": 5.0,
            "Q_trunk_kg": 1000.0,
            "light_payload_range_kg": [1.5, 5.0],
            "heavy_truck_only_range_kg": [5.5, 8.0],
            "heavy_node_count_in_n21": 4,
            "E_TD_fixed_cost_HKD": 340.0,
            "battery_swap_time_h": 0.0,
        },
        "item4_obstacle_avoidance": {
            "scheme": "Static 3.0m buffer (5m grid A* + giant free-space pad snap) + Dynamic Scheme 4A",
            "static_buffer_m": 3.0,
            "obstacle_grid_res_m": 5.0,
            "dynamic_obstacle_count": 5,
            "dynamic_radius_m_range": [15.0, 30.0],
            "dynamic_speed_ms_range": [1.5, 2.5],
            "vo_speed_decay_ratio_range": [0.3, 1.0],
        },
        "item5_sampling_and_experiment_scales": {
            "scheme": "Scheme 5A (7-district multiple scale progression)",
            "scip_exact_validation_n": 6,
            "ablation_and_moea_scales": [7, 12, 18],
            "ablation_and_moea_runs": 25,
            "collaborative_and_vo_scales": [7, 14, 21],
            "collaborative_and_vo_runs": 25,
        },
    }
    params["economic_parameters_hkd_2020"]["E_TD_fixed_cost_HKD"] = 340.0
    params["demand_sampling"] = {
        "strategy": "Stratified sampling across all 7 districts (high/extreme urgency pool, nested n=6/7/12/14/18/21)",
        "demand_file": "data/processed/study_demand_top21_2020.gpkg",
        "truck_od_file": "data/processed/study_truck_od_top21.json",
        "drone_od_file": "data/processed/study_drone_astar_od_top21.json",
        "quotas_n21": QUOTAS_N21,
        "nodes_n6": [f"S{i:02d}" for i in range(1, 7)],
        "nodes_n7": [f"S{i:02d}" for i in range(1, 8)],
        "nodes_n12": [f"S{i:02d}" for i in range(1, 13)],
        "nodes_n14": [f"S{i:02d}" for i in range(1, 15)],
        "nodes_n18": [f"S{i:02d}" for i in range(1, 19)],
        "nodes_n21": [f"S{i:02d}" for i in range(1, 22)],
    }
    with open(OUT_DIR / "study_hk_2020_model_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)

    print("All Scheme B / 2A / 3A / 4A / 5A demand, truck OD & params saved!")


if __name__ == "__main__":
    main()

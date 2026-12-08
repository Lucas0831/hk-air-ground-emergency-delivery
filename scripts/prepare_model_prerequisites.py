import json
import re
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import Point
from skimage.graph import MCP_Geometric

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ROADS_TRUCK_GPKG = OUT_DIR / "kowloon_roads_truck.gpkg"
ROADS_DRIVABLE_GPKG = OUT_DIR / "kowloon_roads_drivable.gpkg"
HOSPITALS_GPKG = OUT_DIR / "kowloon_hospitals_core_2020.gpkg"
BUILDINGS_GPKG = OUT_DIR / "kowloon_buildings.gpkg"
BOUNDARY_GPKG = OUT_DIR / "kowloon_boundary.gpkg"
POP_TIF = OUT_DIR / "kowloon_pop_2020_100m.tif"
GRID_GPKG = OUT_DIR / "kowloon_grid_500m.gpkg"
GRID_GEOJSON = OUT_DIR / "kowloon_grid_500m.geojson"

TRUCK_SPEED_DEFAULTS = {
    "motorway": 80.0,
    "motorway_link": 50.0,
    "trunk": 70.0,
    "trunk_link": 50.0,
    "primary": 50.0,
    "primary_link": 50.0,
    "secondary": 50.0,
    "secondary_link": 50.0,
}

DRIVABLE_SPEED_DEFAULTS = {
    **TRUCK_SPEED_DEFAULTS,
    "tertiary": 40.0,
    "tertiary_link": 35.0,
    "unclassified": 30.0,
    "residential": 25.0,
    "living_street": 20.0,
    "service": 20.0,
    "junction": 30.0,
    "traffic_island": 30.0,
}


def parse_speed(val, highway: str, defaults: dict) -> float:
    if pd.notna(val):
        m = re.search(r"(\d+(?:\.\d+)?)", str(val))
        if m:
            spd = float(m.group(1))
            if 10.0 <= spd <= 120.0:
                return spd
    return defaults.get(str(highway), 25.0)


def clean_truck_network():
    print("1. Cleaning truck road network topology & assigning HK speed limits...")
    roads = gpd.read_file(ROADS_TRUCK_GPKG).to_crs(2326)
    roads["speed_kmh"] = [
        parse_speed(ms, hw, TRUCK_SPEED_DEFAULTS)
        for ms, hw in zip(roads["maxspeed"], roads["highway"])
    ]
    roads = roads.explode(index_parts=False).reset_index(drop=True)
    roads["length_m"] = roads.geometry.length
    roads = roads[roads["length_m"] > 0.1].copy()
    roads["time_h"] = (roads["length_m"] / 1000.0) / roads["speed_kmh"]

    # Build undirected planar graph using rounded 0.1 m endpoints
    G = nx.Graph()
    edge_comp_id = []
    for idx, row in roads.iterrows():
        coords = list(row.geometry.coords)
        u = (round(coords[0][0], 1), round(coords[0][1], 1))
        v = (round(coords[-1][0], 1), round(coords[-1][1], 1))
        if u == v:
            continue
        # Keep shortest travel-time edge if parallel edges exist between same endpoints
        if G.has_edge(u, v):
            if row["time_h"] < G[u][v]["time_h"]:
                G[u][v].update(
                    length_m=float(row["length_m"]),
                    time_h=float(row["time_h"]),
                    speed_kmh=float(row["speed_kmh"]),
                    highway=str(row["highway"]),
                    edge_idx=int(idx),
                )
        else:
            G.add_edge(
                u,
                v,
                length_m=float(row["length_m"]),
                time_h=float(row["time_h"]),
                speed_kmh=float(row["speed_kmh"]),
                highway=str(row["highway"]),
                edge_idx=int(idx),
            )

    giant_nodes = max(nx.connected_components(G), key=len)
    G_giant = G.subgraph(giant_nodes).copy()

    def is_in_giant(geom):
        coords = list(geom.coords)
        u = (round(coords[0][0], 1), round(coords[0][1], 1))
        return u in giant_nodes

    roads_giant = roads[roads.geometry.apply(is_in_giant)].reset_index(drop=True)
    roads_giant.to_file(OUT_DIR / "kowloon_roads_truck_topo.gpkg", driver="GPKG")
    roads_giant.to_crs(4326).to_file(OUT_DIR / "kowloon_roads_truck_topo.geojson", driver="GeoJSON")
    print(
        f"   Raw segments: {len(roads)} -> Giant connected network: {len(roads_giant)} edges, "
        f"{G_giant.number_of_nodes()} nodes, {roads_giant['length_m'].sum()/1000:.2f} km"
    )
    return roads_giant, G_giant


def compute_hospital_accessibility(grid: gpd.GeoDataFrame, pub_hospitals: gpd.GeoDataFrame, bldgs: gpd.GeoDataFrame):
    print("2. Computing 10-public-hospital accessibility time via 50m cost raster...")
    drivable = gpd.read_file(ROADS_DRIVABLE_GPKG).to_crs(2326)
    drivable["speed_kmh"] = [
        parse_speed(ms, hw, DRIVABLE_SPEED_DEFAULTS)
        for ms, hw in zip(drivable["maxspeed"], drivable["highway"])
    ]
    # Sort ascending so faster highways overwrite slower local streets when rasterized
    drivable = drivable.sort_values("speed_kmh", ascending=True).reset_index(drop=True)

    # Build 50m grid covering Kowloon grid + boundary
    minx, miny, maxx, maxy = grid.total_bounds
    res = 50.0
    width = int(np.ceil((maxx - minx) / res)) + 2
    height = int(np.ceil((maxy - miny) / res)) + 2
    x0 = minx - res
    y1 = maxy + res
    transform = from_origin(x0, y1, res, res)

    # Land mask from populated raster + buildings + drivable roads + grid cells
    with rasterio.open(POP_TIF) as pop_src:
        pop_arr = pop_src.read(1)
        pop_nodata = pop_src.nodata
        # Reproject valid pop mask polygons? Simpler: rasterize boundary minus pure water using buildings + roads + pop pixels
        # Actually rasterize grid_500m cells with pop>0 or buildings, plus all drivable roads (including bridges/tunnels)
        pass

    # Build land-passable mask: buildings buffered 150m + drivable roads buffered 75m + grid cells with pop_2020 > 0
    land_shapes = (
        [(g, 1) for g in bldgs.geometry.buffer(150.0)]
        + [(g, 1) for g in drivable.geometry.buffer(75.0)]
        + [(g, 1) for g in grid[grid["pop_2020"] > 0].geometry]
    )
    land_mask = rasterize(
        land_shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype=np.uint8,
    )

    # Speed grid (km/h): base 5.0 km/h (pedestrian/off-road access) on land, 0 (impassable) on open harbor
    speed_grid = np.where(land_mask == 1, 5.0, 0.0).astype(np.float32)

    # Burn drivable roads onto speed_grid (also guarantees bridges/tunnels over water are passable at road speed)
    road_shapes = [(g, float(s)) for g, s in zip(drivable.geometry, drivable["speed_kmh"])]
    road_speed = rasterize(
        road_shapes,
        out_shape=(height, width),
        transform=transform,
        fill=0.0,
        all_touched=True,
        dtype=np.float32,
    )
    speed_grid = np.where(road_speed > 0, np.maximum(speed_grid, road_speed), speed_grid)

    # Cost per meter in hours = 1 / (speed_kmh * 1000)
    with np.errstate(divide="ignore"):
        cost_per_m = np.where(speed_grid > 0, 1.0 / (speed_grid * 1000.0), np.inf).astype(np.float64)

    # Hospital source pixel indices
    starts = []
    for pt in pub_hospitals.geometry:
        col, row = ~transform * (pt.x, pt.y)
        r, c = int(np.floor(row)), int(np.floor(col))
        if 0 <= r < height and 0 <= c < width:
            if not np.isfinite(cost_per_m[r, c]):
                cost_per_m[r, c] = 1.0 / (25.0 * 1000.0)
            starts.append((r, c))

    mcp = MCP_Geometric(cost_per_m, sampling=(res, res))
    cum_cost, _ = mcp.find_costs(starts)  # hours

    # Save 50m accessibility raster
    acc_tif = OUT_DIR / "kowloon_hosp_access_50m.tif"
    out_acc = np.where(np.isfinite(cum_cost), cum_cost, -9999.0).astype(np.float32)
    with rasterio.open(
        acc_tif,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs="EPSG:2326",
        transform=transform,
        nodata=-9999.0,
        compress="lzw",
    ) as dst:
        dst.write(out_acc, 1)

    # Compute mean accessibility time inside each 500m grid cell (using finite land/road pixels, fallback to centroid)
    grid_vals = []
    for geom in grid.geometry:
        gminx, gminy, gmaxx, gmaxy = geom.bounds
        c0 = max(0, int(np.floor((gminx - x0) / res)))
        c1 = min(width, int(np.ceil((gmaxx - x0) / res)))
        r0 = max(0, int(np.floor((y1 - gmaxy) / res)))
        r1 = min(height, int(np.ceil((y1 - gminy) / res)))
        sub = cum_cost[r0:r1, c0:c1]
        fin = sub[np.isfinite(sub)]
        if len(fin) > 0:
            grid_vals.append(float(np.mean(fin)))
        else:
            cx, cy = geom.centroid.x, geom.centroid.y
            cc, rr = ~transform * (cx, cy)
            rr, cc = int(np.clip(rr, 0, height - 1)), int(np.clip(cc, 0, width - 1))
            v = cum_cost[rr, cc]
            grid_vals.append(float(v) if np.isfinite(v) else np.nan)

    grid["hosp_access_h"] = np.round(grid_vals, 5)
    core = grid[grid["pop_2020"] > 0]
    print(
        f"   Saved 50m accessibility raster: {acc_tif}\n"
        f"   Core 223 cells hosp_access_h: min={core['hosp_access_h'].min():.4f} h ({core['hosp_access_h'].min()*60:.1f} min), "
        f"median={core['hosp_access_h'].median():.4f} h ({core['hosp_access_h'].median()*60:.1f} min), "
        f"max={core['hosp_access_h'].max():.4f} h ({core['hosp_access_h'].max()*60:.1f} min)"
    )
    return grid


def compute_entropy_urgency(grid: gpd.GeoDataFrame):
    print("3. Computing Entropy Weight Method urgency index (u_i^0) & 4-tier classification...")
    # Filter core populated cells (223 cells) per paper Section 3.1 boundary edge trimming
    grid["is_core_cell"] = (grid["pop_2020"] > 0) & grid["hosp_access_h"].notna()
    core_idx = grid.index[grid["is_core_cell"]]

    indicators = [
        "hosp_access_h",
        "case_count",
        "pop_density_km2",
        "poi_transport",
        "poi_enterprise",
        "poi_leisure",
        "poi_shopping",
        "poi_catering",
    ]
    X = grid.loc[core_idx, indicators].astype(float).values
    n, m = X.shape

    # Min-Max normalization (all 8 indicators are positive '+' per Table 1)
    x_min = X.min(axis=0)
    x_max = X.max(axis=0)
    span = np.where(x_max > x_min, x_max - x_min, 1.0)
    R = (X - x_min) / span

    # Shift slightly for log stability while preserving 0 in final score
    R_eps = R + 1e-6
    P = R_eps / R_eps.sum(axis=0, keepdims=True)
    k = 1.0 / np.log(n)
    E = -k * np.sum(P * np.log(P), axis=0)
    d = 1.0 - E
    w = d / d.sum()

    u0 = R @ w
    # Scale u0 to match paper Eq.(11) numeric scale? Wait: paper u_i^0 is in [0, 1] (notice max(..., 0.1) and 100 hard penalty)!
    # Let's check: u0 = sum(w_j * R_ij) in [0, 1]
    grid["urgency_u0"] = np.nan
    grid.loc[core_idx, "urgency_u0"] = np.round(u0, 6)

    # 4-tier classification (Jenks / quantiles — check quantile vs equal/natural breaks)
    # Use mapclassify FisherJenks if available, else quantiles/qcut
    try:
        import mapclassify
        fj = mapclassify.FisherJenks(u0, k=4)
        bins = fj.bins
        labels_idx = fj.yb
    except Exception:
        labels_idx = pd.qcut(u0, q=4, labels=False)
        bins = None

    tier_names = ["常规紧迫", "中度紧迫", "高度紧迫", "极度紧迫"]
    grid["urgency_tier"] = "非核心边缘"
    grid.loc[core_idx, "urgency_tier"] = [tier_names[int(i)] for i in labels_idx]
    grid["urgency_rank"] = np.nan
    grid.loc[core_idx, "urgency_rank"] = pd.Series(u0, index=core_idx).rank(ascending=False, method="min").astype(int)

    weights_dict = {col: round(float(wt), 6) for col, wt in zip(indicators, w)}
    print("   Entropy weights:")
    for col, wt in weights_dict.items():
        print(f"     - {col:18s}: {wt:.4f} ({wt*100:.2f}%)")
    print("   Urgency tier counts:", grid["urgency_tier"].value_counts().to_dict())
    print(f"   u0 range (core 223): min={u0.min():.4f}, median={np.median(u0):.4f}, max={u0.max():.4f}")

    grid.to_file(GRID_GPKG, driver="GPKG")
    grid.to_crs(4326).to_file(GRID_GEOJSON, driver="GeoJSON")
    return grid, weights_dict


def build_obstacle_raster_and_od(grid: gpd.GeoDataFrame, bldgs: gpd.GeoDataFrame, G_truck: nx.Graph, pub_hospitals: gpd.GeoDataFrame):
    print("4. Generating 3.0m building inflation raster (5m res) and truck OD matrix...")
    # 4a. 3.0m building inflation
    bldgs_buf = bldgs.copy()
    bldgs_buf["geometry"] = bldgs.geometry.buffer(3.0)
    bldgs_buf.to_file(OUT_DIR / "kowloon_buildings_buf3m.gpkg", driver="GPKG")

    minx, miny, maxx, maxy = grid.total_bounds
    res = 5.0
    width = int(np.ceil((maxx - minx) / res))
    height = int(np.ceil((maxy - miny) / res))
    transform = from_origin(minx, maxy, res, res)

    obs_arr = rasterize(
        [(g, 1) for g in bldgs_buf.geometry],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        all_touched=True,
        dtype=np.uint8,
    )
    obs_tif = OUT_DIR / "kowloon_obstacle_5m.tif"
    with rasterio.open(
        obs_tif,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="uint8",
        crs="EPSG:2326",
        transform=transform,
        nodata=255,
        compress="lzw",
    ) as dst:
        dst.write(obs_arr, 1)
    occ_pct = 100.0 * (obs_arr == 1).sum() / obs_arr.size
    print(f"   Saved 5m static obstacle raster: {obs_tif} ({width}x{height}, obstacle occupancy={occ_pct:.2f}%)")

    # 4b. Select Depot & Top 20 Demand Points
    # Depot: Central Kowloon Medical/Emergency Logistics Hub at Kowloon Hospital / HA HQ (Argyle St 147A/B)
    kh = pub_hospitals[pub_hospitals["name_en"] == "Kowloon Hospital"].iloc[0]
    depot_pt = kh.geometry
    depot_gdf = gpd.GeoDataFrame(
        [{"node_id": "DEPOT", "name": "Kowloon Central Emergency Depot (Kowloon Hospital / HA HQ Hub)", "x_2326": depot_pt.x, "y_2326": depot_pt.y}],
        geometry=[depot_pt],
        crs="EPSG:2326",
    )
    depot_gdf.to_file(OUT_DIR / "kowloon_depot_2020.gpkg", driver="GPKG")
    depot_gdf.to_crs(4326).to_file(OUT_DIR / "kowloon_depot_2020.geojson", driver="GeoJSON")

    top20 = grid[grid["is_core_cell"]].sort_values("urgency_u0", ascending=False).head(20).copy()
    top20_pts = top20.copy()
    top20_pts["geometry"] = top20.geometry.centroid
    top20_pts["node_id"] = [f"D{i+1:02d}" for i in range(len(top20_pts))]
    top20_pts["x_2326"] = top20_pts.geometry.x
    top20_pts["y_2326"] = top20_pts.geometry.y
    top20_pts.to_file(OUT_DIR / "kowloon_demand_top20_2020.gpkg", driver="GPKG")
    top20_pts.to_crs(4326).to_file(OUT_DIR / "kowloon_demand_top20_2020.geojson", driver="GeoJSON")

    # Snap Depot + Top 20 to giant truck graph nodes
    graph_nodes = list(G_truck.nodes())
    gn_arr = np.array(graph_nodes)

    def snap_node(pt: Point):
        d2 = (gn_arr[:, 0] - pt.x) ** 2 + (gn_arr[:, 1] - pt.y) ** 2
        idx = int(np.argmin(d2))
        return graph_nodes[idx], float(np.sqrt(d2[idx]))

    all_nodes = [{"node_id": "DEPOT", "grid_id": -1, "urgency_u0": 0.0, "pt": depot_pt}]
    for _, r in top20_pts.iterrows():
        all_nodes.append({"node_id": r["node_id"], "grid_id": int(r["grid_id"]), "urgency_u0": float(r["urgency_u0"]), "pt": r.geometry})

    snapped = {}
    for item in all_nodes:
        nd, dist_m = snap_node(item["pt"])
        snapped[item["node_id"]] = {"graph_node": nd, "snap_dist_m": round(dist_m, 2), **{k: v for k, v in item.items() if k != "pt"}}

    # Compute all-pairs shortest time & distance on G_truck
    labels = [x["node_id"] for x in all_nodes]
    time_mat = pd.DataFrame(0.0, index=labels, columns=labels)
    dist_mat = pd.DataFrame(0.0, index=labels, columns=labels)

    for src_id in labels:
        src_gn = snapped[src_id]["graph_node"]
        lengths_t, paths = nx.single_source_dijkstra(G_truck, src_gn, weight="time_h")
        for dst_id in labels:
            if src_id == dst_id:
                continue
            dst_gn = snapped[dst_id]["graph_node"]
            t_road = lengths_t[dst_gn]
            path = paths[dst_gn]
            d_road = sum(G_truck[path[i]][path[i + 1]]["length_m"] for i in range(len(path) - 1))
            # Add last-mile snap access at 20 km/h if snap distance > 0
            d_snap = snapped[src_id]["snap_dist_m"] + snapped[dst_id]["snap_dist_m"]
            t_snap = (d_snap / 1000.0) / 20.0
            time_mat.loc[src_id, dst_id] = round(t_road + t_snap, 6)
            dist_mat.loc[src_id, dst_id] = round((d_road + d_snap) / 1000.0, 5)

    od_payload = {
        "nodes": {k: {"grid_id": v["grid_id"], "urgency_u0": v["urgency_u0"], "snap_dist_m": v["snap_dist_m"], "graph_node_2326": list(v["graph_node"])} for k, v in snapped.items()},
        "time_hours": time_mat.to_dict(),
        "distance_km": dist_mat.to_dict(),
    }
    od_json = OUT_DIR / "kowloon_truck_od_top20.json"
    with open(od_json, "w", encoding="utf-8") as f:
        json.dump(od_payload, f, ensure_ascii=False, indent=2)
    time_mat.to_csv(OUT_DIR / "kowloon_truck_od_time_h_top20.csv")
    dist_mat.to_csv(OUT_DIR / "kowloon_truck_od_dist_km_top20.csv")

    depot_times = time_mat.loc["DEPOT", [l for l in labels if l != "DEPOT"]]
    print(f"   Saved OD matrix: {od_json}")
    print(f"   Depot->Top20 truck travel time: min={depot_times.min()*60:.1f} min, max={depot_times.max()*60:.1f} min")
    return top20_pts, depot_gdf


def save_hk_params(entropy_weights: dict):
    print("5. Saving calibrated 2020 Hong Kong HKD model parameters...")
    fx_hkd_per_cny = 1.125  # 2020 annual average ~ 1 CNY = 1.125 HKD (1 HKD = 0.889 CNY)
    params = {
        "scenario": "Hong Kong Kowloon 5 Districts (2020)",
        "currency": "HKD",
        "fx_reference": {
            "2020_avg_hkd_per_cny": fx_hkd_per_cny,
            "note": "2020 annual average market rate (1 HKD ≈ 0.889 CNY; 1 CNY ≈ 1.125 HKD)"
        },
        "hospitals": {
            "scope": "10 Public Hospitals in Kowloon (Hospital Authority, 2020)",
            "file": "data/processed/kowloon_hospitals_public_2020.gpkg",
        },
        "entropy_weights": entropy_weights,
        "physical_parameters": {
            "w_d_kg": 20.0,
            "B_Wh": 1000.0,
            "v_d_kmh": 45.0,
            "g_ms2": 9.81,
            "rho_kgm3": 1.225,
            "zeta_m2": 0.44,
            "n_rotors": 6,
            "alpha_L_per_km": 0.10,
            "beta_L_per_km_kg": 0.0003,
            "drone_obstacle_buffer_m": 3.0,
            "T_ei_hours": 0.5,
            "T_li_hours_choices": [1.5, 2.0],
            "a1": 2.0,
            "a2": 1.5,
            "Q_drone_kg_recommended": 5.0,
            "Q_trunk_kg_recommended": 1000.0,
        },
        "economic_parameters_hkd_2020": {
            "y_t_HKD_per_L": 13.50,
            "y_t_source": "2020 Hong Kong Euro V road diesel retail reference (C&SD/LegCo: Jan-Feb HK$14.50-14.81/L, late Apr HK$13.30/L, annual midpoint ~HK$13.50/L; zero fuel duty)",
            "y_d_HKD_per_kWh": 1.218,
            "y_d_source": "CLP Power Hong Kong 2020 Average Net Tariff = 121.8 HK cents/kWh (92.2c basic - 1.2c rebate + 30.8c FCA)",
            "y_t_prime_HKD_per_km": round(1.2 * fx_hkd_per_cny, 2),
            "y_d_prime_HKD_per_km": round(0.7 * fx_hkd_per_cny, 2),
            "lambda_soft_penalty_HKD_per_h": round(20.0 * fx_hkd_per_cny, 2),
            "M_hard_penalty_HKD": round(1000.0 * fx_hkd_per_cny, 2),
            "conversion_note": "Operating & penalty coefficients scaled from paper Table 3 CNY values at 2020 average FX (1.125 HKD/CNY); fuel and electricity use actual 2020 HK Euro V diesel and CLP Kowloon tariffs."
        },
        "algorithm_parameters": {
            "max_generations": 250,
            "pop_size": 200,
            "crossover_prob": 0.7,
            "mutation_probs": {"swap_or_invert": 0.5, "guided_metropolis": 0.4, "boundary_flip": 0.1},
            "archive_backtrack_prob": 0.1,
        },
    }
    param_path = OUT_DIR / "hk_2020_model_params.json"
    with open(param_path, "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)
    print(f"   Saved calibrated parameters: {param_path}")


if __name__ == "__main__":
    grid = gpd.read_file(GRID_GPKG)
    hospitals = gpd.read_file(HOSPITALS_GPKG).to_crs(2326)
    pub_hospitals = hospitals[hospitals["is_public"] == True].reset_index(drop=True)
    pub_hospitals.to_file(OUT_DIR / "kowloon_hospitals_public_2020.gpkg", driver="GPKG")
    pub_hospitals.to_crs(4326).to_file(OUT_DIR / "kowloon_hospitals_public_2020.geojson", driver="GeoJSON")

    bldgs = gpd.read_file(BUILDINGS_GPKG).to_crs(2326)

    roads_giant, G_truck = clean_truck_network()
    grid = compute_hospital_accessibility(grid, pub_hospitals, bldgs)
    grid, weights_dict = compute_entropy_urgency(grid)
    build_obstacle_raster_and_od(grid, bldgs, G_truck, pub_hospitals)
    save_hk_params(weights_dict)
    print("ALL PREREQUISITES READY!")

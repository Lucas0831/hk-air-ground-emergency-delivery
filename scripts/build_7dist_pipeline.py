import io
import json
import re
import zipfile
from pathlib import Path

import geopandas as gpd
import mapclassify
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.mask import mask
from rasterio.transform import from_origin
from shapely import make_valid
from shapely.geometry import Point, box
from skimage.graph import MCP_Geometric

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
PBF_PATH = BASE_DIR / "data" / "raw" / "hong-kong-latest.osm.pbf"
CASES_GEOJSON = BASE_DIR / "CHP_HK_COVID19_V1_20221208_CHP_HK_COVID19_V1_converted.geojson"
POP_TIF = BASE_DIR / "hkg_pop_2020_CN_100m_R2025A_v1.tif"
POI_ZIP = BASE_DIR / "2020.zip"
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Kowloon 5 + Kwai Tsing + Sha Tin
DISTRICT_IDS = {"2670978", "2800200", "2800201", "2800276", "2800277", "7351646", "8477820"}

TRUCK_HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link",
    "primary", "primary_link", "secondary", "secondary_link",
}
NON_DRIVABLE_HIGHWAYS = {
    "footway", "path", "steps", "cycleway", "pedestrian", "corridor",
    "elevator", "escalator", "proposed", "construction", "bridleway",
    "track", "raceway", "platform", "via_ferrata",
}

TRUCK_SPEED_DEFAULTS = {
    "motorway": 80.0, "motorway_link": 50.0,
    "trunk": 70.0, "trunk_link": 50.0,
    "primary": 50.0, "primary_link": 50.0,
    "secondary": 50.0, "secondary_link": 50.0,
}
DRIVABLE_SPEED_DEFAULTS = {
    **TRUCK_SPEED_DEFAULTS,
    "tertiary": 40.0, "tertiary_link": 35.0,
    "unclassified": 30.0, "residential": 25.0,
    "living_street": 20.0, "service": 20.0,
    "junction": 30.0, "traffic_island": 30.0,
}

CROWD_CAT_MAP = {
    "交通设施服务": "transport",
    "公司企业": "enterprise",
    "体育休闲服务": "leisure",
    "购物服务": "shopping",
    "餐饮服务": "catering",
}

PUBLIC_HOSPITALS_SPEC = [
    {"name": "伊利沙伯醫院", "cat_mid": "综合医院", "name_en": "Queen Elizabeth Hospital", "tier": "Public Acute (A&E)", "has_ae": True},
    {"name": "香港中文大學東華三院廣華醫院", "cat_mid": "综合医院", "name_en": "Kwong Wah Hospital", "tier": "Public Acute (A&E)", "has_ae": True},
    {"name": "明愛醫院", "cat_mid": "综合医院", "name_en": "Caritas Medical Centre", "tier": "Public Acute (A&E)", "has_ae": True},
    {"name": "基督教聯合醫院", "cat_mid": "综合医院", "name_en": "United Christian Hospital", "tier": "Public Acute (A&E)", "has_ae": True},
    {"name": "瑪嘉烈醫院", "cat_mid": "综合医院", "name_en": "Princess Margaret Hospital", "tier": "Public Acute (A&E)", "has_ae": True},
    {"name": "威爾斯親王醫院", "cat_mid": "综合医院", "name_en": "Prince of Wales Hospital", "tier": "Public Acute (A&E)", "has_ae": True},
    {"name": "九龍醫院", "cat_mid": "综合医院", "name_en": "Kowloon Hospital", "tier": "Public General/Rehab", "has_ae": False},
    {"name": "Hong Kong Children's Hospital", "cat_mid": "综合医院", "name_en": "Hong Kong Children's Hospital", "tier": "Public Specialty", "has_ae": False},
    {"name": "東華三院黃大仙醫院勞何淑媛紀念老人日间醫院", "cat_mid": "综合医院", "name_en": "TWGHs Wong Tai Sin Hospital", "tier": "Public Rehab/Convalescent", "has_ae": False},
    {"name": "香港佛教醫院", "cat_mid": "综合医院", "name_en": "Hong Kong Buddhist Hospital", "tier": "Public General", "has_ae": False},
    {"name": "聖母醫院", "cat_mid": "综合医院", "name_en": "Our Lady of Maryknoll Hospital", "tier": "Public General", "has_ae": False},
    {"name": "香港眼科醫院", "cat_mid": "专科医院", "name_en": "Hong Kong Eye Hospital", "tier": "Public Specialty", "has_ae": False},
    {"name": "葵涌醫院", "cat_mid": "综合医院", "name_en": "Kwai Chung Hospital", "tier": "Public Psychiatric", "has_ae": False},
    {"name": "沙田醫院", "cat_mid": "综合医院", "name_en": "Shatin Hospital", "tier": "Public Rehab/Convalescent", "has_ae": False},
]


def parse_other_tags(tag_str: str, keys: list[str]) -> dict:
    res = {k: None for k in keys}
    if not isinstance(tag_str, str) or not tag_str:
        return res
    for k in keys:
        m = re.search(rf'"{re.escape(k)}"=>"([^"]*)"', tag_str)
        if m:
            res[k] = m.group(1)
    return res


def parse_speed(val, highway: str, defaults: dict) -> float:
    if pd.notna(val):
        m = re.search(r"(\d+(?:\.\d+)?)", str(val))
        if m:
            spd = float(m.group(1))
            if 10.0 <= spd <= 120.0:
                return spd
    return defaults.get(str(highway), 25.0)


def step1_boundaries():
    print("1. Extracting 7-district boundaries (Kowloon 5 + Kwai Tsing + Sha Tin)...")
    mp = gpd.read_file(PBF_PATH, layer="multipolygons", where="boundary = 'administrative' AND admin_level = '6'")
    districts = mp[mp["osm_id"].astype(str).isin(DISTRICT_IDS)].copy()
    districts = districts[["osm_id", "name", "admin_level", "boundary", "geometry"]].reset_index(drop=True)
    districts["geometry"] = make_valid(districts.geometry)
    districts["area_km2"] = districts.to_crs(2326).geometry.area / 1e6

    union_raw = make_valid(districts.geometry.union_all())
    area_km2 = float(gpd.GeoSeries([union_raw], crs=districts.crs).to_crs(2326).area.iloc[0] / 1e6)
    boundary = gpd.GeoDataFrame([{"name": "Kowloon + Kwai Tsing + Sha Tin", "area_km2": area_km2}], geometry=[union_raw], crs=districts.crs)

    districts.to_file(OUT_DIR / "study_districts.gpkg", driver="GPKG")
    districts.to_file(OUT_DIR / "study_districts.geojson", driver="GeoJSON")
    boundary.to_file(OUT_DIR / "study_boundary.gpkg", driver="GPKG")
    boundary.to_file(OUT_DIR / "study_boundary.geojson", driver="GeoJSON")
    print(f"   Saved {len(districts)} districts, total boundary area = {area_km2:.2f} km2")
    return districts, boundary


def step2_roads(boundary: gpd.GeoDataFrame):
    print("2. Extracting & cleaning road networks...")
    minx, miny, maxx, maxy = boundary.total_bounds
    lines = gpd.read_file(PBF_PATH, layer="lines", bbox=(minx, miny, maxx, maxy), where="highway IS NOT NULL")
    lines = gpd.clip(lines, boundary).reset_index(drop=True)
    lines = lines[~lines.geometry.is_empty].copy()
    lines = lines[~lines["highway"].isin(["proposed", "construction"])].copy()

    tag_keys = ["oneway", "maxspeed", "lanes", "bridge", "tunnel", "surface", "access", "start_date"]
    parsed = lines["other_tags"].apply(lambda s: parse_other_tags(s, tag_keys)).apply(pd.Series)
    for k in tag_keys:
        lines[k] = parsed[k]

    lines["length_m"] = lines.to_crs(2326).geometry.length
    keep_cols = ["osm_id", "name", "highway", "oneway", "maxspeed", "lanes", "bridge", "tunnel", "surface", "access", "start_date", "length_m", "geometry"]
    lines = lines[keep_cols].copy()

    drivable = lines[~lines["highway"].isin(NON_DRIVABLE_HIGHWAYS)].copy()
    truck = lines[lines["highway"].isin(TRUCK_HIGHWAYS)].copy()

    lines.to_file(OUT_DIR / "study_roads_all.gpkg", driver="GPKG")
    drivable.to_file(OUT_DIR / "study_roads_drivable.gpkg", driver="GPKG")
    truck.to_file(OUT_DIR / "study_roads_truck.gpkg", driver="GPKG")

    # Clean giant connected truck graph in EPSG:2326
    r2326 = truck.to_crs(2326)
    r2326["speed_kmh"] = [parse_speed(ms, hw, TRUCK_SPEED_DEFAULTS) for ms, hw in zip(r2326["maxspeed"], r2326["highway"])]
    r2326 = r2326.explode(index_parts=False).reset_index(drop=True)
    r2326["length_m"] = r2326.geometry.length
    r2326 = r2326[r2326["length_m"] > 0.1].copy()
    r2326["time_h"] = (r2326["length_m"] / 1000.0) / r2326["speed_kmh"]

    G = nx.Graph()
    for idx, row in r2326.iterrows():
        coords = list(row.geometry.coords)
        u = (round(coords[0][0], 1), round(coords[0][1], 1))
        v = (round(coords[-1][0], 1), round(coords[-1][1], 1))
        if u == v:
            continue
        if G.has_edge(u, v):
            if row["time_h"] < G[u][v]["time_h"]:
                G[u][v].update(length_m=float(row["length_m"]), time_h=float(row["time_h"]), speed_kmh=float(row["speed_kmh"]), highway=str(row["highway"]))
        else:
            G.add_edge(u, v, length_m=float(row["length_m"]), time_h=float(row["time_h"]), speed_kmh=float(row["speed_kmh"]), highway=str(row["highway"]))

    giant_nodes = max(nx.connected_components(G), key=len)
    G_giant = G.subgraph(giant_nodes).copy()
    roads_giant = r2326[r2326.geometry.apply(lambda g: (round(g.coords[0][0], 1), round(g.coords[0][1], 1)) in giant_nodes)].reset_index(drop=True)
    roads_giant.to_file(OUT_DIR / "study_roads_truck_topo.gpkg", driver="GPKG")
    roads_giant.to_crs(4326).to_file(OUT_DIR / "study_roads_truck_topo.geojson", driver="GeoJSON")
    print(f"   Drivable: {len(drivable)} ({drivable['length_m'].sum()/1000:.1f} km)")
    print(f"   Truck giant connected: {len(roads_giant)} edges, {G_giant.number_of_nodes()} nodes, {roads_giant['length_m'].sum()/1000:.1f} km")
    return drivable, roads_giant, G_giant


def step3_buildings(boundary: gpd.GeoDataFrame):
    print("3. Extracting 2020 building footprints...")
    minx, miny, maxx, maxy = boundary.total_bounds
    bldgs = gpd.read_file(PBF_PATH, layer="multipolygons", bbox=(minx, miny, maxx, maxy), where="building IS NOT NULL")
    bldgs["geometry"] = make_valid(bldgs.geometry)
    bldgs = bldgs[bldgs.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    bldgs = gpd.clip(bldgs, boundary).reset_index(drop=True)
    bldgs = bldgs[~bldgs.geometry.is_empty].copy()
    bldgs["geometry"] = bldgs.geometry.apply(lambda g: g if g.geom_type in ("Polygon", "MultiPolygon") else None)
    bldgs = bldgs.dropna(subset=["geometry"]).copy()
    bldgs = bldgs[~bldgs["building"].isin(["construction", "proposed"])].copy()

    tag_keys = ["height", "building:levels", "start_date"]
    parsed = bldgs["other_tags"].apply(lambda s: parse_other_tags(s, tag_keys)).apply(pd.Series)
    for k in tag_keys:
        bldgs[k.replace(":", "_")] = parsed[k]

    post_2020 = bldgs["start_date"].dropna().apply(lambda x: bool(re.match(r"^(202[1-9]|203\d)", str(x).strip())))
    if post_2020.any():
        bldgs = bldgs.drop(index=post_2020[post_2020].index).copy()

    bldgs["area_m2"] = bldgs.to_crs(2326).geometry.area
    bldgs = bldgs[["osm_id", "osm_way_id", "name", "building", "height", "building_levels", "start_date", "area_m2", "geometry"]].copy()
    bldgs.to_file(OUT_DIR / "study_buildings.gpkg", driver="GPKG")
    bldgs.to_file(OUT_DIR / "study_buildings.geojson", driver="GeoJSON")
    print(f"   Saved {len(bldgs)} buildings")
    return bldgs


def step4_cases_and_grid(boundary: gpd.GeoDataFrame, truck: gpd.GeoDataFrame, bldgs: gpd.GeoDataFrame):
    print("4. Cleaning 2020 cases & building 500m grid...")
    with open(CASES_GEOJSON, encoding="utf-8") as f:
        raw = json.load(f)

    records = []
    for ft in raw["features"]:
        p, g = ft["properties"], ft["geometry"]
        rd = p.get("REPORTDATE") or ""
        bldg_name = p.get("BLDGNAME_EN") or ""
        cls = p.get("CLASSIFICATION") or ""
        if not rd.startswith("2020-") or (p.get("TYPE") or "") != "Confirmed":
            continue
        if not bldg_name or "non-residential" in bldg_name.lower() or "imported" in cls.lower():
            continue
        if not g or not g.get("coordinates"):
            continue
        records.append({**p, "lon": g["coordinates"][0], "lat": g["coordinates"][1]})

    df = pd.DataFrame(records).drop_duplicates(subset=["CASENO"]).reset_index(drop=True)
    gdf_cases = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326")
    gdf_cases = gpd.clip(gdf_cases, boundary).reset_index(drop=True)
    gdf_cases.to_file(OUT_DIR / "study_cases_2020.gpkg", driver="GPKG")
    gdf_cases.to_file(OUT_DIR / "study_cases_2020.geojson", driver="GeoJSON")
    print(f"   Clean 2020 cases in 7 districts: {len(gdf_cases)}")

    b_2326 = boundary.to_crs(2326)
    minx, miny, maxx, maxy = b_2326.total_bounds
    step = 500.0
    x0 = np.floor(minx / step) * step
    y0 = np.floor(miny / step) * step
    xs = np.arange(x0, maxx, step)
    ys = np.arange(y0, maxy, step)
    cells = [box(x, y, x + step, y + step) for x in xs for y in ys]
    grid = gpd.GeoDataFrame({"grid_id": range(len(cells))}, geometry=cells, crs="EPSG:2326")
    grid = grid[grid.intersects(b_2326.geometry.iloc[0])].copy()

    cases_2326 = gdf_cases.to_crs(2326)
    bldgs_2326 = bldgs.to_crs(2326)
    truck_2326 = truck.to_crs(2326)

    case_counts = gpd.sjoin(cases_2326[["CASENO", "geometry"]], grid[["grid_id", "geometry"]], how="inner", predicate="within").groupby("grid_id").size().rename("case_count")
    bldg_counts = gpd.sjoin(bldgs_2326[["osm_id", "geometry"]].assign(geometry=bldgs_2326.centroid), grid[["grid_id", "geometry"]], how="inner", predicate="within").groupby("grid_id").size().rename("building_count")
    road_counts = gpd.sjoin(truck_2326[["osm_id", "geometry"]], grid[["grid_id", "geometry"]], how="inner", predicate="intersects").groupby("grid_id").size().rename("truck_road_segs")

    grid = grid.merge(case_counts, on="grid_id", how="left").merge(bldg_counts, on="grid_id", how="left").merge(road_counts, on="grid_id", how="left")
    grid[["case_count", "building_count", "truck_road_segs"]] = grid[["case_count", "building_count", "truck_road_segs"]].fillna(0).astype(int)
    grid["has_urban_feature"] = (grid["building_count"] > 0) | (grid["truck_road_segs"] > 0) | (grid["case_count"] > 0)
    grid_land = grid[grid["has_urban_feature"]].reset_index(drop=True)
    print(f"   500m grid cells intersecting boundary: {len(grid)}, urban-feature cells: {len(grid_land)}")
    return grid_land


def step5_population(boundary: gpd.GeoDataFrame, grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    print("5. Clipping 2020 100m population raster & aggregating to 500m grid...")
    with rasterio.open(POP_TIF) as src:
        b_ras = boundary.to_crs(src.crs)
        out_img, out_transform = mask(src, b_ras.geometry, crop=True, filled=True, nodata=src.nodata)
        meta = src.meta.copy()
        meta.update({"driver": "GTiff", "height": out_img.shape[1], "width": out_img.shape[2], "transform": out_transform, "compress": "lzw"})
        with rasterio.open(OUT_DIR / "study_pop_2020_100m.tif", "w", **meta) as dst:
            dst.write(out_img)

        minx, miny, maxx, maxy = b_ras.total_bounds
        win = rasterio.windows.from_bounds(minx, miny, maxx, maxy, transform=src.transform).round_offsets().round_lengths()
        arr = src.read(1, window=win)
        w_transform = src.window_transform(win)
        nodata = src.nodata

    rows, cols = np.where((arr != nodata) & (~np.isnan(arr)) & (arr > 0))
    pix_geoms, pix_vals = [], []
    for r, c in zip(rows, cols):
        xl, yt = w_transform * (c, r)
        xr, yb = w_transform * (c + 1, r + 1)
        pix_geoms.append(box(xl, yb, xr, yt))
        pix_vals.append(float(arr[r, c]))

    pix_gdf = gpd.GeoDataFrame({"pop": pix_vals}, geometry=pix_geoms, crs="EPSG:4326").to_crs(2326)
    pix_gdf["pix_area"] = pix_gdf.geometry.area
    b_2326 = boundary.to_crs(2326)
    pix_in_b = gpd.overlay(pix_gdf, b_2326[["geometry"]], how="intersection")
    pix_in_b["pop_in_b"] = pix_in_b["pop"] * (pix_in_b.geometry.area / pix_in_b["pix_area"])
    pix_in_b["b_pix_area"] = pix_in_b.geometry.area

    pix_grid = gpd.overlay(pix_in_b[["pop_in_b", "b_pix_area", "geometry"]], grid[["grid_id", "geometry"]], how="intersection")
    pix_grid["pop_contrib"] = pix_grid["pop_in_b"] * (pix_grid.geometry.area / pix_grid["b_pix_area"])
    pop_by_grid = pix_grid.groupby("grid_id")["pop_contrib"].sum().rename("pop_2020")

    grid = grid.merge(pop_by_grid, on="grid_id", how="left")
    grid["pop_2020"] = grid["pop_2020"].fillna(0.0).round(2)
    grid["pop_density_km2"] = (grid["pop_2020"] / 0.25).round(2)
    print(f"   7-district pop in boundary: {pix_in_b['pop_in_b'].sum():,.1f}, aggregated in grid: {grid['pop_2020'].sum():,.1f}")
    return grid


def step6_pois(boundary: gpd.GeoDataFrame, grid: gpd.GeoDataFrame):
    print("6. Extracting 14 public hospitals + 5 crowd POI categories...")
    with zipfile.ZipFile(POI_ZIP, "r") as zf:
        csv_member = None
        for info in zf.infolist():
            try:
                decoded = info.filename.encode("cp437").decode("gbk")
            except Exception:
                decoded = info.filename
            if "香港特别行政区.csv" in decoded:
                csv_member = info.filename
                break
        df = pd.read_csv(io.BytesIO(zf.read(csv_member)), encoding="utf-8-sig")

    df = df.dropna(subset=["经度_WGS84", "纬度_WGS84"]).copy()
    gdf_hk = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["经度_WGS84"], df["纬度_WGS84"]), crs="EPSG:4326")
    p7 = gpd.clip(gdf_hk, boundary.to_crs("EPSG:4326")).reset_index(drop=True)
    p7 = p7.rename(columns={
        "名称": "name", "类型码": "typecode", "大类": "cat_big", "中类": "cat_mid",
        "小类": "cat_small", "区县": "district", "地址": "address",
        "经度_WGS84": "lon_wgs84", "纬度_WGS84": "lat_wgs84",
    })[["name", "typecode", "cat_big", "cat_mid", "cat_small", "district", "address", "lon_wgs84", "lat_wgs84", "geometry"]].copy()
    p7["typecode"] = p7["typecode"].astype(str)

    crowd = p7[p7["cat_big"].isin(CROWD_CAT_MAP.keys())].drop_duplicates(subset=["name", "cat_big", "lon_wgs84", "lat_wgs84"]).reset_index(drop=True)
    crowd["poi_group"] = crowd["cat_big"].map(CROWD_CAT_MAP)
    crowd_2326 = crowd.to_crs(2326)
    crowd_2326.to_file(OUT_DIR / "study_crowd_pois_2020.gpkg", driver="GPKG")
    crowd.to_file(OUT_DIR / "study_crowd_pois_2020.geojson", driver="GeoJSON")
    for cn, en in CROWD_CAT_MAP.items():
        sub = crowd_2326[crowd_2326["poi_group"] == en].reset_index(drop=True)
        sub.to_file(OUT_DIR / f"study_poi_{en}_2020.gpkg", driver="GPKG")
        print(f"     - {cn} ({en}): {len(sub)}")

    pub_rows = []
    for spec in PUBLIC_HOSPITALS_SPEC:
        m = p7[(p7["name"] == spec["name"]) & (p7["cat_mid"] == spec["cat_mid"])]
        if len(m) != 1:
            raise ValueError(f"Expected 1 match for {spec['name']}, got {len(m)}")
        row = m.iloc[0].to_dict()
        row.update({"name_en": spec["name_en"], "hospital_tier": spec["tier"], "is_public": True, "has_ae": spec["has_ae"]})
        pub_rows.append(row)

    pub_hosp = gpd.GeoDataFrame(pub_rows, crs="EPSG:4326").to_crs(2326)
    pub_hosp.to_file(OUT_DIR / "study_hospitals_public_2020.gpkg", driver="GPKG")
    pub_hosp.to_crs(4326).to_file(OUT_DIR / "study_hospitals_public_2020.geojson", driver="GeoJSON")
    print(f"   Saved {len(pub_hosp)} public hospitals (A&E: {int(pub_hosp['has_ae'].sum())})")

    crowd_join = gpd.sjoin(crowd_2326[["poi_group", "geometry"]], grid[["grid_id", "geometry"]], how="inner", predicate="within")
    pivot = crowd_join.groupby(["grid_id", "poi_group"]).size().unstack(fill_value=0)
    for en in CROWD_CAT_MAP.values():
        col = f"poi_{en}"
        grid[col] = grid["grid_id"].map(pivot[en] if en in pivot.columns else pd.Series(dtype=int)).fillna(0).astype(int)
    grid["poi_crowd_total"] = grid[[f"poi_{v}" for v in CROWD_CAT_MAP.values()]].sum(axis=1).astype(int)

    hosp_join = gpd.sjoin(pub_hosp[["name_en", "geometry"]], grid[["grid_id", "geometry"]], how="inner", predicate="within")
    grid["hospital_public_count"] = grid["grid_id"].map(hosp_join.groupby("grid_id").size()).fillna(0).astype(int)
    return grid, pub_hosp


def step7_accessibility_and_urgency(grid: gpd.GeoDataFrame, drivable: gpd.GeoDataFrame, pub_hosp: gpd.GeoDataFrame, bldgs: gpd.GeoDataFrame):
    print("7. Computing 14-public-hospital 50m cost accessibility & entropy urgency...")
    driv_2326 = drivable.to_crs(2326)
    driv_2326["speed_kmh"] = [parse_speed(ms, hw, DRIVABLE_SPEED_DEFAULTS) for ms, hw in zip(driv_2326["maxspeed"], driv_2326["highway"])]
    driv_2326 = driv_2326.sort_values("speed_kmh", ascending=True).reset_index(drop=True)
    bldgs_2326 = bldgs.to_crs(2326)

    minx, miny, maxx, maxy = grid.total_bounds
    res = 50.0
    width = int(np.ceil((maxx - minx) / res)) + 2
    height = int(np.ceil((maxy - miny) / res)) + 2
    x0, y1 = minx - res, maxy + res
    transform = from_origin(x0, y1, res, res)

    land_shapes = (
        [(g, 1) for g in bldgs_2326.geometry.buffer(150.0)]
        + [(g, 1) for g in driv_2326.geometry.buffer(75.0)]
        + [(g, 1) for g in grid[grid["pop_2020"] > 0].geometry]
    )
    land_mask = rasterize(land_shapes, out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)
    speed_grid = np.where(land_mask == 1, 5.0, 0.0).astype(np.float32)

    road_speed = rasterize(
        [(g, float(s)) for g, s in zip(driv_2326.geometry, driv_2326["speed_kmh"])],
        out_shape=(height, width), transform=transform, fill=0.0, all_touched=True, dtype=np.float32,
    )
    speed_grid = np.where(road_speed > 0, np.maximum(speed_grid, road_speed), speed_grid)

    with np.errstate(divide="ignore"):
        cost_per_m = np.where(speed_grid > 0, 1.0 / (speed_grid * 1000.0), np.inf).astype(np.float64)

    starts = []
    for pt in pub_hosp.geometry:
        col, row = ~transform * (pt.x, pt.y)
        r, c = int(np.floor(row)), int(np.floor(col))
        if 0 <= r < height and 0 <= c < width:
            if not np.isfinite(cost_per_m[r, c]):
                cost_per_m[r, c] = 1.0 / (25.0 * 1000.0)
            starts.append((r, c))

    mcp = MCP_Geometric(cost_per_m, sampling=(res, res))
    cum_cost, _ = mcp.find_costs(starts)

    acc_tif = OUT_DIR / "study_hosp_access_50m.tif"
    out_acc = np.where(np.isfinite(cum_cost), cum_cost, -9999.0).astype(np.float32)
    with rasterio.open(acc_tif, "w", driver="GTiff", height=height, width=width, count=1, dtype="float32", crs="EPSG:2326", transform=transform, nodata=-9999.0, compress="lzw") as dst:
        dst.write(out_acc, 1)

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
            cc, rr = ~transform * (geom.centroid.x, geom.centroid.y)
            v = cum_cost[int(np.clip(rr, 0, height - 1)), int(np.clip(cc, 0, width - 1))]
            grid_vals.append(float(v) if np.isfinite(v) else np.nan)

    grid["hosp_access_h"] = np.round(grid_vals, 5)
    grid["is_core_cell"] = (grid["pop_2020"] > 0) & grid["hosp_access_h"].notna()
    core_idx = grid.index[grid["is_core_cell"]]

    indicators = ["hosp_access_h", "case_count", "pop_density_km2", "poi_transport", "poi_enterprise", "poi_leisure", "poi_shopping", "poi_catering"]
    X = grid.loc[core_idx, indicators].astype(float).values
    n = X.shape[0]
    x_min, x_max = X.min(axis=0), X.max(axis=0)
    span = np.where(x_max > x_min, x_max - x_min, 1.0)
    R = (X - x_min) / span
    R_eps = R + 1e-6
    P = R_eps / R_eps.sum(axis=0, keepdims=True)
    E = -(1.0 / np.log(n)) * np.sum(P * np.log(P), axis=0)
    d = 1.0 - E
    w = d / d.sum()
    u0 = R @ w

    grid["urgency_u0"] = np.nan
    grid.loc[core_idx, "urgency_u0"] = np.round(u0, 6)

    fj = mapclassify.FisherJenks(u0, k=4)
    tier_names = ["常规紧迫", "中度紧迫", "高度紧迫", "极度紧迫"]
    grid["urgency_tier"] = "非核心边缘"
    grid.loc[core_idx, "urgency_tier"] = [tier_names[int(i)] for i in fj.yb]
    grid["urgency_rank"] = np.nan
    grid.loc[core_idx, "urgency_rank"] = pd.Series(u0, index=core_idx).rank(ascending=False, method="min").astype(int)

    weights_dict = {col: round(float(wt), 6) for col, wt in zip(indicators, w)}
    core = grid.loc[core_idx]
    print(f"   Core cells: {len(core)} / {len(grid)}; hosp_access_h: min={core['hosp_access_h'].min()*60:.1f} min, median={core['hosp_access_h'].median()*60:.1f} min, max={core['hosp_access_h'].max()*60:.1f} min")
    print("   Entropy weights:", weights_dict)
    print("   Tier counts:", grid["urgency_tier"].value_counts().to_dict())

    grid.to_file(OUT_DIR / "study_grid_500m.gpkg", driver="GPKG")
    grid.to_crs(4326).to_file(OUT_DIR / "study_grid_500m.geojson", driver="GeoJSON")
    return grid, weights_dict


def step8_obstacles_od_and_params(grid: gpd.GeoDataFrame, bldgs: gpd.GeoDataFrame, G_truck: nx.Graph, pub_hosp: gpd.GeoDataFrame, weights_dict: dict):
    print("8. Building 3.0m obstacle raster, snapping drone landing pads, computing OD & HKD params...")
    bldgs_2326 = bldgs.to_crs(2326)
    bldgs_buf = bldgs_2326.copy()
    bldgs_buf["geometry"] = bldgs_2326.geometry.buffer(3.0)
    bldgs_buf.to_file(OUT_DIR / "study_buildings_buf3m.gpkg", driver="GPKG")

    minx, miny, maxx, maxy = grid.total_bounds
    res = 5.0
    width = int(np.ceil((maxx - minx) / res))
    height = int(np.ceil((maxy - miny) / res))
    transform = from_origin(minx, maxy, res, res)

    obs_arr = rasterize([(g, 1) for g in bldgs_buf.geometry], out_shape=(height, width), transform=transform, fill=0, all_touched=True, dtype=np.uint8)
    obs_tif = OUT_DIR / "study_obstacle_5m.tif"
    with rasterio.open(obs_tif, "w", driver="GTiff", height=height, width=width, count=1, dtype="uint8", crs="EPSG:2326", transform=transform, nodata=255, compress="lzw") as dst:
        dst.write(obs_arr, 1)
    print(f"   Saved 5m static obstacle raster: {obs_tif} ({width}x{height}, occupancy={100.0*(obs_arr==1).sum()/obs_arr.size:.2f}%)")

    def snap_to_open_pad(pt: Point, max_radius_px: int = 40):
        c0, r0 = ~transform * (pt.x, pt.y)
        r0, c0 = int(np.clip(r0, 0, height - 1)), int(np.clip(c0, 0, width - 1))
        if obs_arr[r0, c0] == 0:
            return pt.x, pt.y, 0.0
        best = None
        best_d2 = 1e18
        for dr in range(-max_radius_px, max_radius_px + 1):
            rr = r0 + dr
            if rr < 0 or rr >= height:
                continue
            for dc in range(-max_radius_px, max_radius_px + 1):
                cc = c0 + dc
                if cc < 0 or cc >= width:
                    continue
                if obs_arr[rr, cc] == 0:
                    d2 = dr * dr + dc * dc
                    if d2 < best_d2:
                        best_d2 = d2
                        best = (rr, cc)
        if best is None:
            return pt.x, pt.y, -1.0
        px, py = transform * (best[1] + 0.5, best[0] + 0.5)
        return float(px), float(py), float(np.hypot(px - pt.x, py - pt.y))

    kh = pub_hosp[pub_hosp["name_en"] == "Kowloon Hospital"].iloc[0]
    depot_pt = kh.geometry
    d_px, d_py, d_snap = snap_to_open_pad(depot_pt)
    depot_gdf = gpd.GeoDataFrame(
        [{"node_id": "DEPOT", "name": "Kowloon Hospital / HA HQ Central Emergency Depot", "x_2326": depot_pt.x, "y_2326": depot_pt.y, "pad_x_2326": d_px, "pad_y_2326": d_py, "pad_snap_m": round(d_snap, 2)}],
        geometry=[depot_pt], crs="EPSG:2326",
    )
    depot_gdf.to_file(OUT_DIR / "study_depot_2020.gpkg", driver="GPKG")
    depot_gdf.to_crs(4326).to_file(OUT_DIR / "study_depot_2020.geojson", driver="GeoJSON")

    top20 = grid[grid["is_core_cell"]].sort_values("urgency_u0", ascending=False).head(20).copy()
    top20_pts = top20.copy()
    top20_pts["geometry"] = top20.geometry.centroid
    top20_pts["node_id"] = [f"D{i+1:02d}" for i in range(len(top20_pts))]
    top20_pts["x_2326"] = top20_pts.geometry.x
    top20_pts["y_2326"] = top20_pts.geometry.y
    pads = [snap_to_open_pad(g) for g in top20_pts.geometry]
    top20_pts["pad_x_2326"] = [p[0] for p in pads]
    top20_pts["pad_y_2326"] = [p[1] for p in pads]
    top20_pts["pad_snap_m"] = [round(p[2], 2) for p in pads]
    top20_pts.to_file(OUT_DIR / "study_demand_top20_2020.gpkg", driver="GPKG")
    top20_pts.to_crs(4326).to_file(OUT_DIR / "study_demand_top20_2020.geojson", driver="GeoJSON")

    # Truck OD matrix
    graph_nodes = list(G_truck.nodes())
    gn_arr = np.array(graph_nodes)

    def snap_road(pt: Point):
        d2 = (gn_arr[:, 0] - pt.x) ** 2 + (gn_arr[:, 1] - pt.y) ** 2
        idx = int(np.argmin(d2))
        return graph_nodes[idx], float(np.sqrt(d2[idx]))

    all_nodes = [{"node_id": "DEPOT", "grid_id": -1, "urgency_u0": 0.0, "pt": depot_pt, "pad_2326": [d_px, d_py], "pad_snap_m": round(d_snap, 2)}]
    for _, r in top20_pts.iterrows():
        all_nodes.append({
            "node_id": r["node_id"], "grid_id": int(r["grid_id"]), "urgency_u0": float(r["urgency_u0"]),
            "pt": r.geometry, "pad_2326": [float(r["pad_x_2326"]), float(r["pad_y_2326"])], "pad_snap_m": float(r["pad_snap_m"]),
        })

    snapped = {}
    for item in all_nodes:
        nd, dist_m = snap_road(item["pt"])
        snapped[item["node_id"]] = {"graph_node": nd, "road_snap_m": round(dist_m, 2), **{k: v for k, v in item.items() if k != "pt"}}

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
            d_snap = snapped[src_id]["road_snap_m"] + snapped[dst_id]["road_snap_m"]
            t_snap = (d_snap / 1000.0) / 20.0
            time_mat.loc[src_id, dst_id] = round(t_road + t_snap, 6)
            dist_mat.loc[src_id, dst_id] = round((d_road + d_snap) / 1000.0, 5)

    od_payload = {
        "nodes": {k: {"grid_id": v["grid_id"], "urgency_u0": v["urgency_u0"], "road_snap_m": v["road_snap_m"], "graph_node_2326": list(v["graph_node"]), "pad_2326": v["pad_2326"], "pad_snap_m": v["pad_snap_m"]} for k, v in snapped.items()},
        "time_hours": time_mat.to_dict(),
        "distance_km": dist_mat.to_dict(),
    }
    with open(OUT_DIR / "study_truck_od_top20.json", "w", encoding="utf-8") as f:
        json.dump(od_payload, f, ensure_ascii=False, indent=2)
    time_mat.to_csv(OUT_DIR / "study_truck_od_time_h_top20.csv")
    dist_mat.to_csv(OUT_DIR / "study_truck_od_dist_km_top20.csv")

    # Quick greedy tour preview
    for k in [10, 15, 20]:
        rem = [f"D{i:02d}" for i in range(1, k + 1)]
        cur, tt, td = "DEPOT", 0.0, 0.0
        while rem:
            nxt = min(rem, key=lambda x: time_mat.loc[cur, x])
            tt += time_mat.loc[cur, nxt]
            td += dist_mat.loc[cur, nxt]
            cur = nxt
            rem.remove(nxt)
        tt += time_mat.loc[cur, "DEPOT"]
        td += dist_mat.loc[cur, "DEPOT"]
        print(f"   Greedy pure-truck free-flow tour n={k}: {tt:.3f} h ({tt*60:.1f} min), {td:.2f} km")

    fx = 1.125
    params = {
        "scenario": "Hong Kong 7 Contiguous Districts (Kowloon 5 + Kwai Tsing + Sha Tin, 2020)",
        "currency": "HKD",
        "fx_reference": {"2020_avg_hkd_per_cny": fx},
        "hospitals": {"scope": "14 Public Hospitals (Hospital Authority, 2020)", "file": "data/processed/study_hospitals_public_2020.gpkg"},
        "entropy_weights": weights_dict,
        "physical_parameters": {
            "w_d_kg": 20.0, "B_Wh": 1000.0, "v_d_kmh": 45.0, "g_ms2": 9.81, "rho_kgm3": 1.225,
            "zeta_m2": 0.44, "n_rotors": 6, "alpha_L_per_km": 0.10, "beta_L_per_km_kg": 0.0003,
            "drone_obstacle_buffer_m": 3.0, "T_ei_hours": 0.5, "T_li_hours_choices": [1.5, 2.0],
            "a1": 2.0, "a2": 1.5, "Q_drone_kg_recommended": 5.0, "Q_trunk_kg_recommended": 1000.0,
        },
        "economic_parameters_hkd_2020": {
            "y_t_HKD_per_L": 13.50,
            "y_t_source": "2020 Hong Kong Euro V road diesel retail reference (C&SD/LegCo, ~HK$13.50/L; zero fuel duty)",
            "y_d_HKD_per_kWh": 1.218,
            "y_d_source": "CLP Power Hong Kong 2020 Average Net Tariff = 121.8 HK cents/kWh",
            "y_t_prime_HKD_per_km": round(1.2 * fx, 2),
            "y_d_prime_HKD_per_km": round(0.7 * fx, 2),
            "lambda_soft_penalty_HKD_per_h": round(20.0 * fx, 2),
            "M_hard_penalty_HKD": round(1000.0 * fx, 2),
        },
        "algorithm_parameters": {
            "max_generations": 250, "pop_size": 200, "crossover_prob": 0.7,
            "mutation_probs": {"swap_or_invert": 0.5, "guided_metropolis": 0.4, "boundary_flip": 0.1},
            "archive_backtrack_prob": 0.1,
        },
    }
    with open(OUT_DIR / "study_hk_2020_model_params.json", "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    districts, boundary = step1_boundaries()
    drivable, truck_topo, G_truck = step2_roads(boundary)
    bldgs = step3_buildings(boundary)
    grid = step4_cases_and_grid(boundary, truck_topo, bldgs)
    grid = step5_population(boundary, grid)
    grid, pub_hosp = step6_pois(boundary, grid)
    grid, weights_dict = step7_accessibility_and_urgency(grid, drivable, pub_hosp, bldgs)
    step8_obstacles_od_and_params(grid, bldgs, G_truck, pub_hosp, weights_dict)
    print("7-DISTRICT PIPELINE ALL DONE!")

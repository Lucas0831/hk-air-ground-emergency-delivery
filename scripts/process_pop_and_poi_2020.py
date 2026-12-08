import io
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from shapely.geometry import box

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

POP_TIF = BASE_DIR / "hkg_pop_2020_CN_100m_R2025A_v1.tif"
POI_ZIP = BASE_DIR / "2020.zip"
BOUNDARY_GPKG = OUT_DIR / "kowloon_boundary.gpkg"
GRID_GPKG = OUT_DIR / "kowloon_grid_500m.gpkg"
GRID_GEOJSON = OUT_DIR / "kowloon_grid_500m.geojson"

CROWD_CAT_MAP = {
    "交通设施服务": "transport",
    "公司企业": "enterprise",
    "体育休闲服务": "leisure",
    "购物服务": "shopping",
    "餐饮服务": "catering",
}

CORE_HOSPITALS_SPEC = [
    {"name": "伊利沙伯醫院", "cat_mid": "综合医院", "name_en": "Queen Elizabeth Hospital", "tier": "Public Acute (A&E)", "is_public": True, "has_ae": True},
    {"name": "香港中文大學東華三院廣華醫院", "cat_mid": "综合医院", "name_en": "Kwong Wah Hospital", "tier": "Public Acute (A&E)", "is_public": True, "has_ae": True},
    {"name": "明愛醫院", "cat_mid": "综合医院", "name_en": "Caritas Medical Centre", "tier": "Public Acute (A&E)", "is_public": True, "has_ae": True},
    {"name": "基督教聯合醫院", "cat_mid": "综合医院", "name_en": "United Christian Hospital", "tier": "Public Acute (A&E)", "is_public": True, "has_ae": True},
    {"name": "九龍醫院", "cat_mid": "综合医院", "name_en": "Kowloon Hospital", "tier": "Public General/Rehab", "is_public": True, "has_ae": False},
    {"name": "Hong Kong Children's Hospital", "cat_mid": "综合医院", "name_en": "Hong Kong Children's Hospital", "tier": "Public Specialty", "is_public": True, "has_ae": False},
    {"name": "東華三院黃大仙醫院勞何淑媛紀念老人日间醫院", "cat_mid": "综合医院", "name_en": "TWGHs Wong Tai Sin Hospital", "tier": "Public Rehab/Convalescent", "is_public": True, "has_ae": False},
    {"name": "香港佛教醫院", "cat_mid": "综合医院", "name_en": "Hong Kong Buddhist Hospital", "tier": "Public General", "is_public": True, "has_ae": False},
    {"name": "聖母醫院", "cat_mid": "综合医院", "name_en": "Our Lady of Maryknoll Hospital", "tier": "Public General", "is_public": True, "has_ae": False},
    {"name": "香港眼科醫院", "cat_mid": "专科医院", "name_en": "Hong Kong Eye Hospital", "tier": "Public Specialty", "is_public": True, "has_ae": False},
    {"name": "聖德肋撒醫院", "cat_mid": "综合医院", "name_en": "St. Teresa's Hospital", "tier": "Private General", "is_public": False, "has_ae": False},
    {"name": "香港浸信會醫院(金城道)", "cat_mid": "综合医院", "name_en": "Hong Kong Baptist Hospital", "tier": "Private General", "is_public": False, "has_ae": False},
    {"name": "播道醫院", "cat_mid": "综合医院", "name_en": "Evangel Hospital", "tier": "Private General", "is_public": False, "has_ae": False},
    {"name": "宝血医院", "cat_mid": "综合医院", "name_en": "Precious Blood Hospital (Caritas)", "tier": "Private General", "is_public": False, "has_ae": False},
]


def process_population(boundary: gpd.GeoDataFrame, grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    print("1. Clipping 2020 100m population raster and aggregating to 500m grid...")
    with rasterio.open(POP_TIF) as src:
        b_ras = boundary.to_crs(src.crs)
        out_img, out_transform = mask(src, b_ras.geometry, crop=True, filled=True, nodata=src.nodata)
        meta = src.meta.copy()
        meta.update(
            {
                "driver": "GTiff",
                "height": out_img.shape[1],
                "width": out_img.shape[2],
                "transform": out_transform,
                "compress": "lzw",
            }
        )
        pop_clip_tif = OUT_DIR / "kowloon_pop_2020_100m.tif"
        with rasterio.open(pop_clip_tif, "w", **meta) as dst:
            dst.write(out_img)

        # Build exact pixel polygons from unclipped Kowloon bbox window, then weight by Kowloon boundary & 500m grid
        minx, miny, maxx, maxy = b_ras.total_bounds
        win = rasterio.windows.from_bounds(minx, miny, maxx, maxy, transform=src.transform)
        win = win.round_offsets().round_lengths()
        arr = src.read(1, window=win)
        w_transform = src.window_transform(win)
        nodata = src.nodata

    rows, cols = np.where((arr != nodata) & (~np.isnan(arr)) & (arr > 0))
    pixel_geoms = []
    pixel_vals = []
    for r, c in zip(rows, cols):
        x_left, y_top = w_transform * (c, r)
        x_right, y_bot = w_transform * (c + 1, r + 1)
        pixel_geoms.append(box(x_left, y_bot, x_right, y_top))
        pixel_vals.append(float(arr[r, c]))

    pix_gdf = gpd.GeoDataFrame({"pop": pixel_vals}, geometry=pixel_geoms, crs="EPSG:4326").to_crs(2326)
    pix_gdf["pix_area"] = pix_gdf.geometry.area

    # Clip pixel polygons to Kowloon 5-district boundary (mass-preserving proportional split at border)
    b_2326 = boundary.to_crs(2326)
    pix_in_b = gpd.overlay(pix_gdf, b_2326[["geometry"]], how="intersection")
    pix_in_b["pop_in_b"] = pix_in_b["pop"] * (pix_in_b.geometry.area / pix_in_b["pix_area"])

    # Intersect with 500m grid cells
    pix_in_b["b_pix_area"] = pix_in_b.geometry.area
    pix_grid = gpd.overlay(
        pix_in_b[["pop_in_b", "b_pix_area", "geometry"]],
        grid[["grid_id", "geometry"]],
        how="intersection",
    )
    pix_grid["pop_contrib"] = pix_grid["pop_in_b"] * (pix_grid.geometry.area / pix_grid["b_pix_area"])
    pop_by_grid = pix_grid.groupby("grid_id")["pop_contrib"].sum().rename("pop_2020")

    grid = grid.drop(columns=[c for c in ["pop_2020", "pop_density_km2"] if c in grid.columns])
    grid = grid.merge(pop_by_grid, on="grid_id", how="left")
    grid["pop_2020"] = grid["pop_2020"].fillna(0.0).round(2)
    grid["pop_density_km2"] = (grid["pop_2020"] / 0.25).round(2)

    print(f"   Saved clipped 100m raster: {pop_clip_tif}")
    print(f"   Clipped pixel sum in Kowloon boundary: {pix_in_b['pop_in_b'].sum():,.1f}")
    print(f"   Aggregated sum across 230 500m grid cells: {grid['pop_2020'].sum():,.1f}")
    print(f"   500m grid pop_density_km2 min={grid['pop_density_km2'].min():.1f}, median={grid['pop_density_km2'].median():.1f}, max={grid['pop_density_km2'].max():.1f}")
    return grid


def extract_pois(boundary: gpd.GeoDataFrame, grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    print("2. Extracting Hong Kong 2020 POIs from 2020.zip and clipping to Kowloon...")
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
        if not csv_member:
            raise FileNotFoundError("Could not find 香港特别行政区.csv in 2020.zip")
        df = pd.read_csv(io.BytesIO(zf.read(csv_member)), encoding="utf-8-sig")

    df = df.dropna(subset=["经度_WGS84", "纬度_WGS84"]).copy()
    gdf_hk = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["经度_WGS84"], df["纬度_WGS84"]),
        crs="EPSG:4326",
    )
    kw = gpd.clip(gdf_hk, boundary.to_crs("EPSG:4326")).reset_index(drop=True)
    kw = kw.rename(
        columns={
            "名称": "name",
            "类型码": "typecode",
            "大类": "cat_big",
            "中类": "cat_mid",
            "小类": "cat_small",
            "省份": "province",
            "城市": "city",
            "区县": "district",
            "经度_WGS84": "lon_wgs84",
            "纬度_WGS84": "lat_wgs84",
            "电话": "tel",
            "地址": "address",
        }
    )
    keep_cols = ["name", "typecode", "cat_big", "cat_mid", "cat_small", "district", "address", "lon_wgs84", "lat_wgs84", "geometry"]
    kw = kw[keep_cols].copy()
    kw["typecode"] = kw["typecode"].astype(str)

    # 2a. 5 crowd-dense POI categories
    crowd = kw[kw["cat_big"].isin(CROWD_CAT_MAP.keys())].copy()
    before_dedup = len(crowd)
    crowd = crowd.drop_duplicates(subset=["name", "cat_big", "lon_wgs84", "lat_wgs84"]).reset_index(drop=True)
    crowd["poi_group"] = crowd["cat_big"].map(CROWD_CAT_MAP)
    print(f"   Crowd-dense POIs (5 categories): {before_dedup} raw -> {len(crowd)} deduplicated")
    for cn_name, en_name in CROWD_CAT_MAP.items():
        sub = crowd[crowd["poi_group"] == en_name].reset_index(drop=True)
        sub_2326 = sub.to_crs(2326)
        sub_2326.to_file(OUT_DIR / f"kowloon_poi_{en_name}_2020.gpkg", driver="GPKG")
        print(f"     - {cn_name} ({en_name}): {len(sub)}")

    crowd_2326 = crowd.to_crs(2326)
    crowd_2326.to_file(OUT_DIR / "kowloon_crowd_pois_2020.gpkg", driver="GPKG")
    crowd.to_file(OUT_DIR / "kowloon_crowd_pois_2020.geojson", driver="GeoJSON")

    # 2b. Hospitals (Raw Gaode subset + Curated 14 Core Hospitals)
    hosp_raw = kw[kw["cat_mid"].isin(["综合医院", "急救中心"])].copy().drop_duplicates(
        subset=["name", "cat_mid", "lon_wgs84", "lat_wgs84"]
    ).reset_index(drop=True)
    hosp_raw.to_crs(2326).to_file(OUT_DIR / "kowloon_hospitals_raw_2020.gpkg", driver="GPKG")
    print(f"   Raw Gaode '综合医院' + '急救中心' POIs: {len(hosp_raw)}")

    core_rows = []
    for spec in CORE_HOSPITALS_SPEC:
        m = kw[(kw["name"] == spec["name"]) & (kw["cat_mid"] == spec["cat_mid"])]
        if len(m) != 1:
            raise ValueError(f"Expected 1 match for {spec['name']}, got {len(m)}")
        row = m.iloc[0].to_dict()
        row["name_en"] = spec["name_en"]
        row["hospital_tier"] = spec["tier"]
        row["is_public"] = spec["is_public"]
        row["has_ae"] = spec["has_ae"]
        core_rows.append(row)

    hosp_core = gpd.GeoDataFrame(core_rows, crs="EPSG:4326")
    hosp_core_2326 = hosp_core.to_crs(2326)
    hosp_core_2326.to_file(OUT_DIR / "kowloon_hospitals_core_2020.gpkg", driver="GPKG")
    hosp_core.to_file(OUT_DIR / "kowloon_hospitals_core_2020.geojson", driver="GeoJSON")
    print(f"   Curated core hospitals (2020): {len(hosp_core)} (Public A&E: {int(hosp_core['has_ae'].sum())}, Public Total: {int(hosp_core['is_public'].sum())}, Private: {int((~hosp_core['is_public']).sum())})")

    # 2c. Aggregate POI counts into 500m grid
    poi_cols = [f"poi_{v}" for v in CROWD_CAT_MAP.values()] + ["poi_crowd_total", "hospital_core_count"]
    grid = grid.drop(columns=[c for c in poi_cols if c in grid.columns])

    crowd_join = gpd.sjoin(crowd_2326[["poi_group", "geometry"]], grid[["grid_id", "geometry"]], how="inner", predicate="within")
    pivot = crowd_join.groupby(["grid_id", "poi_group"]).size().unstack(fill_value=0)
    for en_name in CROWD_CAT_MAP.values():
        col = f"poi_{en_name}"
        series = pivot[en_name] if en_name in pivot.columns else pd.Series(dtype=int)
        grid[col] = grid["grid_id"].map(series).fillna(0).astype(int)

    grid["poi_crowd_total"] = grid[[f"poi_{v}" for v in CROWD_CAT_MAP.values()]].sum(axis=1).astype(int)

    hosp_join = gpd.sjoin(hosp_core_2326[["name_en", "geometry"]], grid[["grid_id", "geometry"]], how="inner", predicate="within")
    hosp_counts = hosp_join.groupby("grid_id").size()
    grid["hospital_core_count"] = grid["grid_id"].map(hosp_counts).fillna(0).astype(int)

    grid.to_file(GRID_GPKG, driver="GPKG")
    grid.to_crs(4326).to_file(GRID_GEOJSON, driver="GeoJSON")
    print(f"   Updated {GRID_GPKG} and {GRID_GEOJSON} with population + POI counts.")
    return grid


if __name__ == "__main__":
    boundary = gpd.read_file(BOUNDARY_GPKG)
    grid = gpd.read_file(GRID_GPKG)
    grid = process_population(boundary, grid)
    grid = extract_pois(boundary, grid)
    print("DONE!")

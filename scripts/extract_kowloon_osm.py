import json
import re
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import make_valid
from shapely.geometry import box

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
PBF_PATH = BASE_DIR / "data" / "raw" / "hong-kong-latest.osm.pbf"
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CASES_GEOJSON = BASE_DIR / "CHP_HK_COVID19_V1_20221208_CHP_HK_COVID19_V1_converted.geojson"

KOWLOON_IDS = {"2670978", "2800200", "2800201", "2800276", "2800277"}
TRUCK_HIGHWAYS = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
}
NON_DRIVABLE_HIGHWAYS = {
    "footway",
    "path",
    "steps",
    "cycleway",
    "pedestrian",
    "corridor",
    "elevator",
    "escalator",
    "proposed",
    "construction",
    "bridleway",
    "track",
    "raceway",
    "platform",
    "via_ferrata",
}


def parse_other_tags(tag_str: str, keys: list[str]) -> dict:
    res = {k: None for k in keys}
    if not isinstance(tag_str, str) or not tag_str:
        return res
    for k in keys:
        # Match hstore-like "key"=>"value"
        m = re.search(rf'"{re.escape(k)}"=>"([^"]*)"', tag_str)
        if m:
            res[k] = m.group(1)
    return res


def extract_boundaries():
    print("1. Extracting Kowloon 5-district boundaries...")
    mp = gpd.read_file(
        PBF_PATH,
        layer="multipolygons",
        where="boundary = 'administrative' AND admin_level = '6'",
    )
    districts = mp[mp["osm_id"].astype(str).isin(KOWLOON_IDS)].copy()
    districts = districts[["osm_id", "name", "admin_level", "boundary", "geometry"]].reset_index(drop=True)
    districts["area_km2"] = districts.to_crs(2326).geometry.area / 1e6

    districts["geometry"] = make_valid(districts.geometry)
    union_raw = make_valid(districts.geometry.union_all())
    boundary = gpd.GeoDataFrame(
        [{"name": "Kowloon 5 Districts", "area_km2": float(gpd.GeoSeries([union_raw], crs=districts.crs).to_crs(2326).area.iloc[0] / 1e6)}],
        geometry=[union_raw],
        crs=districts.crs,
    )

    districts.to_file(OUT_DIR / "kowloon_districts.gpkg", driver="GPKG")
    districts.to_file(OUT_DIR / "kowloon_districts.geojson", driver="GeoJSON")
    boundary.to_file(OUT_DIR / "kowloon_boundary.gpkg", driver="GPKG")
    boundary.to_file(OUT_DIR / "kowloon_boundary.geojson", driver="GeoJSON")
    print(f"   Saved {len(districts)} districts, total area (incl. harbor) = {boundary['area_km2'].iloc[0]:.2f} km2")
    return districts, boundary


def extract_roads(boundary: gpd.GeoDataFrame):
    print("2. Extracting Kowloon road network...")
    minx, miny, maxx, maxy = boundary.total_bounds
    lines = gpd.read_file(
        PBF_PATH,
        layer="lines",
        bbox=(minx, miny, maxx, maxy),
        where="highway IS NOT NULL",
    )
    print(f"   Raw highway lines in bbox: {len(lines)}")
    lines = gpd.clip(lines, boundary).reset_index(drop=True)
    lines = lines[~lines.geometry.is_empty].copy()

    # Exclude proposed / construction
    lines = lines[~lines["highway"].isin(["proposed", "construction"])].copy()

    # Parse key attributes from other_tags
    tag_keys = ["oneway", "maxspeed", "lanes", "bridge", "tunnel", "surface", "access", "start_date"]
    parsed = lines["other_tags"].apply(lambda s: parse_other_tags(s, tag_keys)).apply(pd.Series)
    for k in tag_keys:
        lines[k] = parsed[k]

    lines["length_m"] = lines.to_crs(2326).geometry.length
    keep_cols = ["osm_id", "name", "highway", "oneway", "maxspeed", "lanes", "bridge", "tunnel", "surface", "access", "start_date", "length_m", "geometry"]
    lines = lines[keep_cols].copy()

    drivable = lines[~lines["highway"].isin(NON_DRIVABLE_HIGHWAYS)].copy()
    truck = lines[lines["highway"].isin(TRUCK_HIGHWAYS)].copy()

    lines.to_file(OUT_DIR / "kowloon_roads_all.gpkg", driver="GPKG")
    drivable.to_file(OUT_DIR / "kowloon_roads_drivable.gpkg", driver="GPKG")
    truck.to_file(OUT_DIR / "kowloon_roads_truck.gpkg", driver="GPKG")
    truck.to_file(OUT_DIR / "kowloon_roads_truck.geojson", driver="GeoJSON")

    print(f"   Roads all: {len(lines)} ({lines['length_m'].sum()/1000:.1f} km)")
    print(f"   Roads drivable: {len(drivable)} ({drivable['length_m'].sum()/1000:.1f} km)")
    print(f"   Roads truck (motorway/trunk/primary/secondary): {len(truck)} ({truck['length_m'].sum()/1000:.1f} km)")
    print("   Truck breakdown:", truck["highway"].value_counts().to_dict())
    return lines, drivable, truck


def extract_buildings(boundary: gpd.GeoDataFrame):
    print("3. Extracting Kowloon building footprints...")
    minx, miny, maxx, maxy = boundary.total_bounds
    bldgs = gpd.read_file(
        PBF_PATH,
        layer="multipolygons",
        bbox=(minx, miny, maxx, maxy),
        where="building IS NOT NULL",
    )
    print(f"   Raw buildings in bbox: {len(bldgs)}")
    bldgs["geometry"] = make_valid(bldgs.geometry)
    bldgs = bldgs[bldgs.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    bldgs = gpd.clip(bldgs, boundary).reset_index(drop=True)
    bldgs = bldgs[~bldgs.geometry.is_empty].copy()
    bldgs["geometry"] = bldgs.geometry.apply(
        lambda g: g if g.geom_type in ("Polygon", "MultiPolygon") else None
    )
    bldgs = bldgs.dropna(subset=["geometry"]).copy()
    bldgs = bldgs[~bldgs["building"].isin(["construction", "proposed"])].copy()

    tag_keys = ["height", "building:levels", "start_date"]
    parsed = bldgs["other_tags"].apply(lambda s: parse_other_tags(s, tag_keys)).apply(pd.Series)
    for k in tag_keys:
        bldgs[k.replace(":", "_")] = parsed[k]

    # Filter out clearly post-2020 buildings if start_date is explicitly > 2020
    post_2020 = bldgs["start_date"].dropna().apply(lambda x: bool(re.match(r"^(202[1-9]|203\d)", str(x).strip())))
    if post_2020.any():
        drop_idx = post_2020[post_2020].index
        print(f"   Dropping {len(drop_idx)} buildings with start_date > 2020")
        bldgs = bldgs.drop(index=drop_idx).copy()

    bldgs["area_m2"] = bldgs.to_crs(2326).geometry.area
    keep_cols = ["osm_id", "osm_way_id", "name", "building", "height", "building_levels", "start_date", "area_m2", "geometry"]
    bldgs = bldgs[keep_cols].copy()

    bldgs.to_file(OUT_DIR / "kowloon_buildings.gpkg", driver="GPKG")
    bldgs.to_file(OUT_DIR / "kowloon_buildings.geojson", driver="GeoJSON")
    has_h = bldgs["height"].notna().sum()
    has_lvl = bldgs["building_levels"].notna().sum()
    print(f"   Saved {len(bldgs)} buildings (height tagged: {has_h}, levels tagged: {has_lvl})")
    return bldgs


def clean_cases_and_grid(boundary: gpd.GeoDataFrame, truck: gpd.GeoDataFrame, bldgs: gpd.GeoDataFrame):
    print("4. Cleaning 2020 cases and generating 500m x 500m grid...")
    with open(CASES_GEOJSON, encoding="utf-8") as f:
        raw = json.load(f)

    records = []
    for ft in raw["features"]:
        p = ft["properties"]
        g = ft["geometry"]
        rd = p.get("REPORTDATE") or ""
        bldg_name = p.get("BLDGNAME_EN") or ""
        cls = p.get("CLASSIFICATION") or ""
        typ = p.get("TYPE") or ""
        if not rd.startswith("2020-"):
            continue
        if typ != "Confirmed":
            continue
        if not bldg_name or "non-residential" in bldg_name.lower():
            continue
        if "imported" in cls.lower():
            continue
        if not g or not g.get("coordinates"):
            continue
        records.append({**p, "lon": g["coordinates"][0], "lat": g["coordinates"][1]})

    df = pd.DataFrame(records).drop_duplicates(subset=["CASENO"]).reset_index(drop=True)
    gdf_cases = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326")
    gdf_cases = gpd.clip(gdf_cases, boundary).reset_index(drop=True)
    gdf_cases.to_file(OUT_DIR / "kowloon_cases_2020.gpkg", driver="GPKG")
    gdf_cases.to_file(OUT_DIR / "kowloon_cases_2020.geojson", driver="GeoJSON")
    print(f"   Clean 2020 Kowloon confirmed residential cases: {len(gdf_cases)}")

    # Build 500m x 500m grid in EPSG:2326 (HK1980 Grid)
    b_2326 = boundary.to_crs(2326)
    minx, miny, maxx, maxy = b_2326.total_bounds
    step = 500.0
    x0 = np.floor(minx / step) * step
    y0 = np.floor(miny / step) * step
    xs = np.arange(x0, maxx, step)
    ys = np.arange(y0, maxy, step)
    cells = []
    for x in xs:
        for y in ys:
            cells.append(box(x, y, x + step, y + step))
    grid = gpd.GeoDataFrame({"grid_id": range(len(cells))}, geometry=cells, crs="EPSG:2326")
    # Keep grid cells intersecting Kowloon boundary AND containing land features (buildings or roads or cases)
    grid = grid[grid.intersects(b_2326.geometry.iloc[0])].copy()

    cases_2326 = gdf_cases.to_crs(2326)
    bldgs_2326 = bldgs.to_crs(2326)
    truck_2326 = truck.to_crs(2326)

    case_join = gpd.sjoin(cases_2326[["CASENO", "geometry"]], grid[["grid_id", "geometry"]], how="inner", predicate="within")
    case_counts = case_join.groupby("grid_id").size().rename("case_count")

    bldg_join = gpd.sjoin(bldgs_2326[["osm_id", "geometry"]].assign(geometry=bldgs_2326.centroid), grid[["grid_id", "geometry"]], how="inner", predicate="within")
    bldg_counts = bldg_join.groupby("grid_id").size().rename("building_count")

    road_join = gpd.sjoin(truck_2326[["osm_id", "geometry"]], grid[["grid_id", "geometry"]], how="inner", predicate="intersects")
    road_counts = road_join.groupby("grid_id").size().rename("truck_road_segs")

    grid = grid.merge(case_counts, on="grid_id", how="left")
    grid = grid.merge(bldg_counts, on="grid_id", how="left")
    grid = grid.merge(road_counts, on="grid_id", how="left")
    grid[["case_count", "building_count", "truck_road_segs"]] = grid[["case_count", "building_count", "truck_road_segs"]].fillna(0).astype(int)

    # Mark land-active cells (have buildings or roads or cases) vs pure harbor cells
    grid["has_urban_feature"] = (grid["building_count"] > 0) | (grid["truck_road_segs"] > 0) | (grid["case_count"] > 0)
    grid_land = grid[grid["has_urban_feature"]].reset_index(drop=True)

    grid_land.to_file(OUT_DIR / "kowloon_grid_500m.gpkg", driver="GPKG")
    grid_land.to_crs(4326).to_file(OUT_DIR / "kowloon_grid_500m.geojson", driver="GeoJSON")
    print(f"   500m grid cells intersecting boundary: {len(grid)}, urban land cells: {len(grid_land)}")
    print(f"   Grid cells with >=1 case: {(grid_land['case_count'] > 0).sum()}, max cases in a cell: {grid_land['case_count'].max()}")


if __name__ == "__main__":
    districts, boundary = extract_boundaries()
    _, _, truck = extract_roads(boundary)
    bldgs = extract_buildings(boundary)
    clean_cases_and_grid(boundary, truck, bldgs)
    print("ALL DONE!")

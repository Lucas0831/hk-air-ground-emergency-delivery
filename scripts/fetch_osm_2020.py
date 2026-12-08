import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from shapely.geometry import LineString, mapping
from shapely.ops import polygonize, unary_union

ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

RAW_DIR = Path(r"D:\workspace\GIS_HONGKONG\data\raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

REL_IDS = [2670978, 2800200, 2800201, 2800276, 2800277]


def overpass_query(ql: str, endpoints=ENDPOINTS, retries=3, timeout=120) -> dict:
    last_err = None
    for attempt in range(retries):
        for ep in endpoints:
            try:
                req = urllib.request.Request(
                    ep,
                    data=urllib.parse.urlencode({"data": ql}).encode("utf-8"),
                    headers={"User-Agent": "kowloon-emergency-gis/1.0"},
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
                last_err = f"{ep} -> {e}"
                print(f"[Attempt {attempt + 1}] {last_err}")
                time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"All Overpass attempts failed: {last_err}")


def assemble_relation_polygon(rel: dict):
    outers, inners = [], []
    for m in rel.get("members", []):
        if m.get("type") == "way" and m.get("geometry"):
            coords = [(pt["lon"], pt["lat"]) for pt in m["geometry"]]
            if len(coords) >= 2:
                ls = LineString(coords)
                if m.get("role") == "inner":
                    inners.append(ls)
                else:
                    outers.append(ls)
    outer_polys = list(polygonize(outers))
    inner_polys = list(polygonize(inners))
    if not outer_polys:
        return None
    outer_union = unary_union(outer_polys)
    if inner_polys:
        return outer_union.difference(unary_union(inner_polys))
    return outer_union


def fetch_boundaries(date_directive='[date:"2020-12-31T23:59:59Z"]'):
    ql = f"""
[out:json][timeout:90]{date_directive};
relation(id:{",".join(map(str, REL_IDS))});
out geom;
"""
    data = overpass_query(ql)
    elements = data.get("elements", [])
    print(f"Boundaries elements: {len(elements)}")
    if not elements and date_directive:
        print("Empty result with attic date, retrying without date...")
        return fetch_boundaries(date_directive="")

    features = []
    geoms = []
    for el in elements:
        geom = assemble_relation_polygon(el)
        tags = el.get("tags", {})
        if geom is not None:
            geoms.append(geom)
            features.append({
                "type": "Feature",
                "properties": {
                    "osm_id": el["id"],
                    "name": tags.get("name"),
                    "name_en": tags.get("name:en"),
                    "name_zh": tags.get("name:zh"),
                    "admin_level": tags.get("admin_level"),
                },
                "geometry": mapping(geom),
            })
            print("  District:", el["id"], tags.get("name:en"), tags.get("name:zh"))

    with open(RAW_DIR / "kowloon_districts_2020.geojson", "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f, ensure_ascii=False)

    union_geom = unary_union(geoms)
    with open(RAW_DIR / "kowloon_boundary_2020.geojson", "w", encoding="utf-8") as f:
        json.dump({
            "type": "FeatureCollection",
            "features": [{"type": "Feature", "properties": {"name": "Kowloon 5 Districts (2020)"}, "geometry": mapping(union_geom)}],
        }, f, ensure_ascii=False)
    print("Saved boundaries. BBox:", union_geom.bounds)


if __name__ == "__main__":
    fetch_boundaries()

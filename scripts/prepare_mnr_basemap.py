import json
import subprocess
from pathlib import Path

GS_EXE = r"D:\software\bin\gswin64c.exe"
GDAL_TRANSLATE = r"D:\software\bin\gdal_translate.exe"
GDALWARP = r"D:\software\bin\gdalwarp.exe"

LLX, LLY, URX, URY = 966.0, 737.0, 2193.0, 1577.0
DPI = 900.0

GCPS_PT = [
    (111.0, 22.0, 994.65591, 919.69002),
    (112.0, 22.0, 1233.88186, 916.78422),
    (113.0, 22.0, 1473.10809, 915.52734),
    (114.0, 22.0, 1712.33433, 915.76318),
    (115.0, 22.0, 1951.56028, 917.56970),
    (111.0, 23.0, 998.50422, 1176.19455),
    (112.0, 23.0, 1236.08098, 1173.36728),
    (113.0, 23.0, 1473.65773, 1172.03216),
    (114.0, 23.0, 1711.23477, 1172.34624),
    (115.0, 23.0, 1948.73301, 1174.15276),
    (111.0, 24.0, 1002.43106, 1432.85613),
    (112.0, 24.0, 1238.28009, 1430.02885),
    (113.0, 24.0, 1474.20765, 1428.77197),
    (114.0, 24.0, 1710.05641, 1429.00781),
    (115.0, 24.0, 1945.98425, 1430.81405),
]

EPS_MAP = {
    "4343": {
        "eps": Path(r"D:\workspace\GIS_HONGKONG\data\raw\mnr_standard_maps\4o28b0625501ad13015501ad2bfc0417b\4o28b0625501ad13015501ad2bfc0417.eps"),
        "title": "粤港澳大湾区区域图（一） 1:120万",
        "approval_no": "GS(2019)4343号",
    },
    "4342": {
        "eps": Path(r"D:\workspace\GIS_HONGKONG\data\raw\mnr_standard_maps\4o28b0625501ad13015501ad2bfc0418b\4o28b0625501ad13015501ad2bfc0418.EPS"),
        "title": "粤港澳大湾区区域图（二） 1:120万",
        "approval_no": "GS(2019)4342号",
    },
}

out_dir = Path(r"D:\workspace\GIS_HONGKONG\data\processed")
raw_dir = Path(r"D:\workspace\GIS_HONGKONG\data\raw\mnr_standard_maps")

meta = {
    "source_url": "http://bzdt.ch.mnr.gov.cn/index.html",
    "boundary_modified": False,
    "scale_bar_policy": "linear_scale_bar_only",
    "crs_target": "EPSG:2326",
    "maps": {},
}

for tag, info in EPS_MAP.items():
    png_900 = raw_dir / f"mnr_gs2019_{tag}_900dpi.png"
    subprocess.run([
        GS_EXE, "-dNOPAUSE", "-dBATCH", "-dSAFER", "-dEPSCrop",
        "-sDEVICE=png16m", f"-r{int(DPI)}",
        f"-sOutputFile={png_900}", str(info["eps"])
    ], check=True)

    gcp_tif = out_dir / f"_tmp_mnr_{tag}_gcp.tif"
    hk_tif = out_dir / f"study_mnr_gs2019_{tag}_hk_2326.tif"
    gba_tif = out_dir / f"study_mnr_gs2019_{tag}_gba_2326.tif"

    cmd = [GDAL_TRANSLATE, "-of", "GTiff", "-a_srs", "EPSG:4490"]
    for lon, lat, ps_x, ps_y in GCPS_PT:
        px = (ps_x - LLX) * DPI / 72.0
        py = (URY - ps_y) * DPI / 72.0
        cmd.extend(["-gcp", f"{px:.4f}", f"{py:.4f}", f"{lon:.6f}", f"{lat:.6f}"])
    cmd.extend([str(png_900), str(gcp_tif)])
    subprocess.run(cmd, check=True)

    subprocess.run([
        GDALWARP, "-overwrite", "-order", "2",
        "-s_srs", "EPSG:4490", "-t_srs", "EPSG:2326",
        "-r", "cubic", "-tr", "80", "80",
        "-co", "COMPRESS=LZW", "-co", "TILED=YES",
        str(gcp_tif), str(gba_tif)
    ], check=True)

    # Full unmodified Hong Kong SAR extent (E 795000..872000, N 796000..856000) at 10 m pixel grid
    subprocess.run([
        GDALWARP, "-overwrite", "-order", "2",
        "-s_srs", "EPSG:4490", "-t_srs", "EPSG:2326",
        "-r", "cubic", "-tr", "10", "10",
        "-te", "795000", "796000", "872000", "856000",
        "-co", "COMPRESS=LZW", "-co", "TILED=YES",
        str(gcp_tif), str(hk_tif)
    ], check=True)
    gcp_tif.unlink(missing_ok=True)
    meta["maps"][tag] = {
        "title": info["title"],
        "approval_no": info["approval_no"],
        "eps": str(info["eps"]),
        "png_900dpi": str(png_900),
        "hk_geotiff_2326": str(hk_tif),
        "gba_geotiff_2326": str(gba_tif),
    }

(out_dir / "study_mnr_basemap_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print("Done! Saved metadata and high-res georeferenced MNR GeoTIFFs.")

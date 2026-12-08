import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from skimage.graph import MCP_Geometric

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
OUT_DIR = BASE_DIR / "data" / "processed"


def main():
    with open(OUT_DIR / "study_truck_od_top21.json", encoding="utf-8") as f:
        od = json.load(f)

    with rasterio.open(OUT_DIR / "study_obstacle_5m.tif") as src:
        obs = src.read(1)
        tr = src.transform
        res_m = abs(tr.a)  # 5.0 m

    # Cost array: 1.0 meter per meter on free pixels (obs==0), inf on building-buffer obstacles (obs==1)
    costs = np.where(obs == 0, 1.0, np.inf).astype(np.float64)
    mcp = MCP_Geometric(costs, sampling=(res_m, res_m))

    labels = list(od["nodes"].keys())
    rc = {}
    for nid in labels:
        px, py = od["nodes"][nid]["pad_2326"]
        c, r = ~tr * (px, py)
        ri, ci = int(r), int(c)
        assert obs[ri, ci] == 0, f"Pad {nid} is blocked at ({ri}, {ci})"
        rc[nid] = (ri, ci)

    dist_km = pd.DataFrame(0.0, index=labels, columns=labels)
    euclid_km = pd.DataFrame(0.0, index=labels, columns=labels)
    max_detour_ratio = 1.0

    for i, src_id in enumerate(labels):
        cum_m, _ = mcp.find_costs([rc[src_id]])
        sx, sy = od["nodes"][src_id]["pad_2326"]
        for j, dst_id in enumerate(labels):
            if i == j:
                continue
            d_m = float(cum_m[rc[dst_id]])
            assert np.isfinite(d_m), f"No obstacle-free path from {src_id} to {dst_id}!"
            dx, dy = od["nodes"][dst_id]["pad_2326"]
            e_m = float(np.hypot(dx - sx, dy - sy))
            dist_km.loc[src_id, dst_id] = round(d_m / 1000.0, 5)
            euclid_km.loc[src_id, dst_id] = round(e_m / 1000.0, 5)
            if e_m > 0:
                max_detour_ratio = max(max_detour_ratio, d_m / e_m)

    payload = {
        "grid_resolution_m": res_m,
        "buffer_m": 3.0,
        "nodes_pad_rc": {k: list(v) for k, v in rc.items()},
        "static_astar_distance_km": dist_km.to_dict(),
        "euclidean_distance_km": euclid_km.to_dict(),
    }
    with open(OUT_DIR / "study_drone_astar_od_top21.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    dist_km.to_csv(OUT_DIR / "study_drone_astar_dist_km_top21.csv")

    print(f"All {len(labels)}x{len(labels)-1} = {len(labels)*(len(labels)-1)} pairs connected!")
    print(f"Max static avoidance detour ratio (A*/Euclid): {max_detour_ratio:.4f}")
    # Sample S01->S08, DEPOT->S06, DEPOT->S01
    for a, b in [("DEPOT", "S01"), ("DEPOT", "S06"), ("S01", "S08"), ("S06", "S17"), ("S07", "S19")]:
        print(f"  {a} -> {b}: A*={dist_km.loc[a,b]:.3f} km (Euclid={euclid_km.loc[a,b]:.3f} km, Truck={od['distance_km'][a][b]:.3f} km)")


if __name__ == "__main__":
    main()

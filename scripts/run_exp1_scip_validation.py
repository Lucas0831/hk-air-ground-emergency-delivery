"""Experiment 1 (Section 3.4.1): SCIP Exact Pareto Front vs Improved NSGA-II on HK 2020 n=6 (S01-S06)."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
sys.path.insert(0, str(BASE_DIR / "src"))

from air_ground.data_loader import load_instance
from air_ground.model_core import (
    compute_gd,
    compute_hv_3d,
    compute_igd,
    compute_spacing,
    filter_nondominated,
)
from air_ground.nsga2_improved import NSGA2Config, run_nsga2
from air_ground.scip_exact import generate_exact_pareto_front_scip

OUT_DIR = BASE_DIR / "results" / "exp1_scip_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False


def main():
    inst = load_instance(n=6)
    print(f"Loaded HK 2020 n={inst.n} instance: {inst.node_ids[1:]}")
    print(f"  Heavy (truck-only) nodes: {[inst.node_ids[i] for i in range(1, inst.n + 1) if inst.is_heavy[i]]}")
    print(f"  Hard-TW nodes: {[inst.node_ids[i] for i in range(1, inst.n + 1) if inst.tw_is_soft[i] == 0]}")

    # 1. SCIP Exact Pareto Front (epsilon-constraint method)
    print("\n[1/3] Running SCIP exact epsilon-constraint solver (n=6, grid_steps=4)...", flush=True)
    t0 = time.perf_counter()
    scip_sols = generate_exact_pareto_front_scip(inst, grid_steps=4, time_limit_s=15.0)
    scip_elapsed = time.perf_counter() - t0
    print(f"SCIP finished in {scip_elapsed:.2f} s -> {len(scip_sols)} exact non-dominated solutions")

    max_diff = [0.0, 0.0, 0.0]
    scip_rows = []
    for idx, s in enumerate(scip_sols):
        ev = s.eval_res
        diffs = [abs(s.scip_objs[k] - ev.objectives[k]) for k in range(3)]
        for k in range(3):
            max_diff[k] = max(max_diff[k], diffs[k])
        scip_rows.append({
            "sol_id": f"SCIP_{idx+1:02d}",
            "f1_time_h": round(ev.f1_time_h, 6),
            "f2_cost_hkd": round(ev.f2_cost_hkd, 4),
            "f3_urgency": round(ev.f3_urgency, 6),
            "truck_dist_km": round(ev.truck_dist_km, 4),
            "drone_dist_km": round(ev.drone_dist_km, 4),
            "drone_sorties": str([(inst.node_ids[u], inst.node_ids[k], inst.node_ids[v]) for (u, k, v) in ev.drone_sorties]),
            "truck_route": "->".join(inst.node_ids[nd] for nd in ev.truck_route),
            "status": s.status,
            "scip_time_s": round(s.solve_time_s, 3),
        })
    print(f"SCIP vs Evaluator max abs discrepancy: d_time={max_diff[0]:.2e}, d_cost={max_diff[1]:.2e}, d_urg={max_diff[2]:.2e}")
    assert max_diff[0] < 1e-4 and max_diff[1] < 1e-2 and max_diff[2] < 1e-4, f"Discrepancy too large: {max_diff}"

    df_scip = pd.DataFrame(scip_rows).sort_values("f1_time_h").reset_index(drop=True)
    df_scip.to_csv(OUT_DIR / "scip_pareto_n6.csv", index=False, encoding="utf-8-sig")
    print(df_scip[["sol_id", "f1_time_h", "f2_cost_hkd", "f3_urgency", "drone_sorties", "status"]].to_string(index=False))

    scip_objs = df_scip[["f1_time_h", "f2_cost_hkd", "f3_urgency"]].to_numpy(dtype=np.float64)

    # 2. Improved NSGA-II (5 independent seeds to test both single-run and mean convergence)
    print("\n[2/3] Running Improved NSGA-II (pop=200, gen=250, 5 seeds) on n=6...")
    nsga_runs = []
    best_run_front = None
    best_igd = float("inf")
    t1 = time.perf_counter()
    for seed in [2020, 2021, 2022, 2023, 2024]:
        cfg = NSGA2Config(
            pop_size=200,
            max_generations=250,
            crossover_prob=0.7,
            prob_swap_invert=0.5,
            prob_guided_mutation=0.4,
            prob_boundary_flip=0.1,
            archive_backtrack_prob=0.1,
            use_archive=True,
            use_guided_mutation=True,
            allow_drone=True,
            seed=seed,
        )
        t_s = time.perf_counter()
        front = run_nsga2(inst, cfg)
        dt = time.perf_counter() - t_s
        f_objs = np.array([ind.objs for ind in front], dtype=np.float64)

        igd_norm = compute_igd(f_objs, scip_objs, normalize=True)
        gd_norm = compute_gd(f_objs, scip_objs, normalize=True)
        igd_raw = compute_igd(f_objs, scip_objs, normalize=False)
        gd_raw = compute_gd(f_objs, scip_objs, normalize=False)
        sp_norm = compute_spacing(f_objs, normalize=True)

        # Count how many SCIP exact points are matched within 1e-3 relative tolerance
        matched = 0
        for p_ref in scip_objs:
            rel_err = np.max(np.abs(f_objs - p_ref) / np.maximum(np.abs(p_ref), 1e-6), axis=1)
            if np.min(rel_err) < 1e-3:
                matched += 1

        nsga_runs.append({
            "seed": seed,
            "n_solutions": len(front),
            "elapsed_s": round(dt, 2),
            "igd_norm": round(igd_norm, 6),
            "gd_norm": round(gd_norm, 6),
            "igd_raw": round(igd_raw, 6),
            "gd_raw": round(gd_raw, 6),
            "sp_norm": round(sp_norm, 6),
            "exact_matched": matched,
            "exact_total": len(scip_objs),
        })
        print(
            f"  seed={seed}: sols={len(front):2d}, IGD(norm)={igd_norm:.6f}, GD(norm)={gd_norm:.6f}, "
            f"IGD(raw)={igd_raw:.6f}, GD(raw)={gd_raw:.6f}, matched={matched}/{len(scip_objs)}, time={dt:.2f}s"
        )
        if igd_norm < best_igd:
            best_igd = igd_norm
            best_run_front = front

    nsga_elapsed = time.perf_counter() - t1

    # Save best run NSGA-II front
    nsga_rows = []
    for idx, ind in enumerate(best_run_front):
        ev = ind.eval_res
        nsga_rows.append({
            "sol_id": f"NSGA2_{idx+1:02d}",
            "f1_time_h": round(ev.f1_time_h, 6),
            "f2_cost_hkd": round(ev.f2_cost_hkd, 4),
            "f3_urgency": round(ev.f3_urgency, 6),
            "truck_dist_km": round(ev.truck_dist_km, 4),
            "drone_dist_km": round(ev.drone_dist_km, 4),
            "drone_sorties": str([(inst.node_ids[u], inst.node_ids[k], inst.node_ids[v]) for (u, k, v) in ev.drone_sorties]),
            "truck_route": "->".join(inst.node_ids[nd] for nd in ev.truck_route),
        })
    df_nsga = pd.DataFrame(nsga_rows).sort_values("f1_time_h").reset_index(drop=True)
    df_nsga.to_csv(OUT_DIR / "nsga2_pareto_n6.csv", index=False, encoding="utf-8-sig")
    nsga_objs = df_nsga[["f1_time_h", "f2_cost_hkd", "f3_urgency"]].to_numpy(dtype=np.float64)

    # Normalized HV comparison (ref_point = [1.1, 1.1, 1.1] on combined min-max normalization)
    all_pts = np.vstack([scip_objs, nsga_objs])
    mins = all_pts.min(axis=0)
    maxs = all_pts.max(axis=0)
    span = np.where(maxs - mins > 1e-12, maxs - mins, 1.0)
    scip_n = (scip_objs - mins) / span
    nsga_n = (nsga_objs - mins) / span
    ref_pt = np.array([1.1, 1.1, 1.1])
    hv_scip = compute_hv_3d(scip_n, ref_pt)
    hv_nsga = compute_hv_3d(nsga_n, ref_pt)

    summary = {
        "scenario": "HK 2020 7-District n=6 (S01-S06)",
        "scip_exact_count": len(scip_sols),
        "scip_total_elapsed_s": round(scip_elapsed, 2),
        "scip_vs_eval_max_diff": {"time_h": max_diff[0], "cost_hkd": max_diff[1], "urgency": max_diff[2]},
        "nsga2_5runs_elapsed_s": round(nsga_elapsed, 2),
        "nsga2_runs": nsga_runs,
        "nsga2_mean_igd_norm": round(float(np.mean([r["igd_norm"] for r in nsga_runs])), 6),
        "nsga2_mean_gd_norm": round(float(np.mean([r["gd_norm"] for r in nsga_runs])), 6),
        "nsga2_mean_igd_raw": round(float(np.mean([r["igd_raw"] for r in nsga_runs])), 6),
        "nsga2_mean_gd_raw": round(float(np.mean([r["gd_raw"] for r in nsga_runs])), 6),
        "hv_normalized_scip": round(hv_scip, 6),
        "hv_normalized_nsga2_best": round(hv_nsga, 6),
        "hv_ratio_nsga2_over_scip": round(hv_nsga / max(hv_scip, 1e-12), 6),
    }
    with open(OUT_DIR / "exp1_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    # 3. Plot 3D + 2D Pareto Front Comparison
    print("\n[3/3] Generating comparison plot...")
    fig = plt.figure(figsize=(14, 5.2), dpi=200)
    ax3d = fig.add_subplot(1, 3, 1, projection="3d")
    ax3d.scatter(scip_objs[:, 0], scip_objs[:, 1], scip_objs[:, 2], c="#d7191c", marker="^", s=70, label="SCIP 精确前沿", depthshade=False)
    ax3d.scatter(nsga_objs[:, 0], nsga_objs[:, 1], nsga_objs[:, 2], c="#2b83ba", marker="o", s=38, alpha=0.85, label="改进 NSGA-II", depthshade=False)
    ax3d.set_xlabel("配送时间 (h)")
    ax3d.set_ylabel("配送成本 (HKD)")
    ax3d.set_zlabel("总紧迫度")
    ax3d.set_title("(a) 三维帕累托前沿对比 (n=6)")
    ax3d.legend(loc="upper right", fontsize=8)

    ax1 = fig.add_subplot(1, 3, 2)
    ax1.scatter(scip_objs[:, 0], scip_objs[:, 1], c="#d7191c", marker="^", s=70, label="SCIP 精确前沿", zorder=4)
    ax1.scatter(nsga_objs[:, 0], nsga_objs[:, 1], c="#2b83ba", marker="o", s=38, alpha=0.85, label="改进 NSGA-II", zorder=3)
    ax1.set_xlabel("总配送时间 (h)")
    ax1.set_ylabel("总配送成本 (HKD)")
    ax1.set_title("(b) 时间–成本投影")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8)

    ax2 = fig.add_subplot(1, 3, 3)
    ax2.scatter(scip_objs[:, 0], scip_objs[:, 2], c="#d7191c", marker="^", s=70, label="SCIP 精确前沿", zorder=4)
    ax2.scatter(nsga_objs[:, 0], nsga_objs[:, 2], c="#2b83ba", marker="o", s=38, alpha=0.85, label="改进 NSGA-II", zorder=3)
    ax2.set_xlabel("总配送时间 (h)")
    ax2.set_ylabel("总需求紧迫度")
    ax2.set_title("(c) 时间–紧迫度投影")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8)

    fig.suptitle("香港 2020 场景 (n=6) SCIP 精确前沿与改进 NSGA-II 收敛性验证", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp1_scip_vs_nsga2_n6.png", dpi=200)
    plt.close(fig)
    print(f"Saved plot to {OUT_DIR / 'exp1_scip_vs_nsga2_n6.png'}")


if __name__ == "__main__":
    main()

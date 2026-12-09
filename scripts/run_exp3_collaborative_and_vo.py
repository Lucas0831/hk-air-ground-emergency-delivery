"""Experiment 3 (Section 3.4.4): Collaborative Delivery Modes & A*+VO Dynamic Avoidance on HK 2020 n=7, 14, 21."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
sys.path.insert(0, str(BASE_DIR / "src"))

from air_ground.data_loader import PROCESSED_DIR, load_instance
from air_ground.ga_single_obj import SingleGAConfig, run_single_ga
from air_ground.model_core import Chromosome, EvaluationResult, evaluate_solution, filter_nondominated
from air_ground.nsga2_improved import NSGA2Config, run_nsga2

OUT_DIR = BASE_DIR / "results" / "exp3_collaborative_and_vo"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCALES = [7, 14, 21]
N_RUNS = 25
SEEDS = [2020 + i for i in range(N_RUNS)]

OPT_MODES = [
    "纯卡车",
    "协同+静态避障",
    "单目标GA(时间)",
    "单目标GA(成本)",
    "单目标GA(紧迫度)",
]


def _pick_compromise(front) -> int:
    """Pick compromise solution closest to utopia [0,0,0] in normalized 3D objective space,
    preferring solutions with zero hard time-window violations."""
    if len(front) == 1:
        return 0
    # Prefer zero hard-TW-violation solutions if any exist
    valid_idx = [i for i, ind in enumerate(front) if ind.eval_res.hard_tw_violations == 0]
    pool_idx = valid_idx if valid_idx else list(range(len(front)))
    objs = np.array([front[i].objs for i in pool_idx], dtype=np.float64)
    mins = objs.min(axis=0)
    maxs = objs.max(axis=0)
    span = np.where(maxs - mins > 1e-12, maxs - mins, 1.0)
    norm = (objs - mins) / span
    dists = np.linalg.norm(norm, axis=1)
    return pool_idx[int(np.argmin(dists))]


def _worker_run(task: Tuple[int, str, int]) -> Dict:
    """Run one (scale, mode, seed) optimization job in a lean worker process."""
    n, mode, seed = task
    inst = load_instance(n)
    t0 = time.perf_counter()

    if mode == "纯卡车":
        front = run_nsga2(inst, NSGA2Config(use_archive=True, use_guided_mutation=True, allow_drone=False, seed=seed))
        rep_idx = _pick_compromise(front)
        rep = front[rep_idx]
        front_objs = [list(ind.objs) for ind in front]
        front_hv = [int(ind.eval_res.hard_tw_violations) for ind in front]
    elif mode == "协同+静态避障":
        front = run_nsga2(inst, NSGA2Config(use_archive=True, use_guided_mutation=True, allow_drone=True, seed=seed))
        rep_idx = _pick_compromise(front)
        rep = front[rep_idx]
        front_objs = [list(ind.objs) for ind in front]
        front_hv = [int(ind.eval_res.hard_tw_violations) for ind in front]
    elif mode == "单目标GA(时间)":
        rep = run_single_ga(inst, SingleGAConfig(target="time", allow_drone=True, seed=seed))
        front_objs = [list(rep.objs)]
        front_hv = [int(rep.eval_res.hard_tw_violations)]
    elif mode == "单目标GA(成本)":
        rep = run_single_ga(inst, SingleGAConfig(target="cost", allow_drone=True, seed=seed))
        front_objs = [list(rep.objs)]
        front_hv = [int(rep.eval_res.hard_tw_violations)]
    elif mode == "单目标GA(紧迫度)":
        rep = run_single_ga(inst, SingleGAConfig(target="urgency", allow_drone=True, seed=seed))
        front_objs = [list(rep.objs)]
        front_hv = [int(rep.eval_res.hard_tw_violations)]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    ev = rep.eval_res
    elapsed = time.perf_counter() - t0
    return {
        "scale": n,
        "mode": mode,
        "seed": seed,
        "elapsed_s": elapsed,
        "route": list(rep.chrom.route),
        "boundaries": list(rep.chrom.boundaries),
        "drone_flags": list(rep.chrom.drone_flags),
        "f1_time_h": float(ev.f1_time_h),
        "f2_cost_hkd": float(ev.f2_cost_hkd),
        "f3_urgency": float(ev.f3_urgency),
        "hard_tw_violations": int(ev.hard_tw_violations),
        "soft_tw_violations": int(ev.soft_tw_violations),
        "truck_dist_km": float(ev.truck_dist_km),
        "drone_dist_km": float(ev.drone_dist_km),
        "battery_swaps": int(ev.battery_swaps),
        "n_sorties": len(ev.drone_sorties),
        "front_objs": front_objs,
        "front_hv": front_hv,
    }


def _draw_linear_scalebar(ax, x0: float, y0: float, length_m: float, label_km: str):
    """Draw a compliant linear scale bar (线划比例尺) in EPSG:2326 meters."""
    half = length_m / 2.0
    h = length_m * 0.045
    import matplotlib.patches as patches
    ax.add_patch(patches.Rectangle((x0, y0), half, h, facecolor="#111111", edgecolor="#111111", lw=0.8, zorder=20))
    ax.add_patch(patches.Rectangle((x0 + half, y0), half, h, facecolor="#ffffff", edgecolor="#111111", lw=0.8, zorder=20))
    ax.text(x0, y0 + h * 1.45, "0", fontsize=7.5, ha="center", va="bottom", zorder=20,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.5))
    ax.text(x0 + half, y0 + h * 1.45, f"{float(label_km)/2:g}", fontsize=7.5, ha="center", va="bottom", zorder=20,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.5))
    ax.text(x0 + length_m, y0 + h * 1.45, f"{label_km} km", fontsize=7.5, ha="center", va="bottom", zorder=20,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.5))


def main():
    t_all = time.perf_counter()
    max_workers = min(6, max(1, (os.cpu_count() or 4) // 2))
    tasks = [(n, mode, seed) for n in SCALES for mode in OPT_MODES for seed in SEEDS]
    print(f"[1/4] Launching Exp3 optimization: {len(tasks)} runs ({SCALES} x {len(OPT_MODES)} modes x {N_RUNS} seeds) on {max_workers} workers...", flush=True)

    results_map: Dict[Tuple[int, str, int], Dict] = {}
    done = 0
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker_run, t) for t in tasks]
        for fut in as_completed(futs):
            res = fut.result()
            results_map[(res["scale"], res["mode"], res["seed"])] = res
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"  Opt progress: {done}/{len(tasks)} runs ({time.perf_counter() - t_all:.1f}s elapsed)", flush=True)

    # [2/4] Run VO Dynamic Obstacle Avoidance on every run of 协同+静态避障 across n=7, 14, 21
    print("\n[2/4] Running A* + VO dynamic obstacle avoidance simulation across n=7, 14, 21 (75 runs)...", flush=True)
    from air_ground.vo_avoidance import StaticObstacleGrid, evaluate_with_vo_dynamic_avoidance

    grid = StaticObstacleGrid(PROCESSED_DIR / "study_obstacle_5m.tif")
    vo_table6_rows = []
    comp_runs_map: Dict[Tuple[int, int], Dict] = {}
    best_vo_visual = None  # Store a clear triggered sortie for Fig. 7

    for n in SCALES:
        inst = load_instance(n)
        trig_runs = 0
        for run_idx, seed in enumerate(SEEDS, start=1):
            rec = results_map[(n, "协同+静态避障", seed)]
            chrom = Chromosome(rec["route"], rec["boundaries"], rec["drone_flags"])
            st_ev, cp_ev, n_trig, sortie_details = evaluate_with_vo_dynamic_avoidance(
                chrom, inst, grid, seed=seed, n_obs=5
            )
            comp_runs_map[(n, seed)] = {
                "scale": n,
                "mode": "协同+复合避障",
                "seed": seed,
                "f1_time_h": float(cp_ev.f1_time_h),
                "f2_cost_hkd": float(cp_ev.f2_cost_hkd),
                "f3_urgency": float(cp_ev.f3_urgency),
                "hard_tw_violations": int(cp_ev.hard_tw_violations),
                "soft_tw_violations": int(cp_ev.soft_tw_violations),
                "truck_dist_km": float(cp_ev.truck_dist_km),
                "drone_dist_km": float(cp_ev.drone_dist_km),
                "vo_triggers": int(n_trig),
            }
            if n_trig > 0:
                trig_runs += 1
                d_dist = cp_ev.drone_dist_km - st_ev.drone_dist_km
                d_cost = cp_ev.f2_cost_hkd - st_ev.f2_cost_hkd
                d_urg = cp_ev.f3_urgency - st_ev.f3_urgency
                vo_table6_rows.append({
                    "scale": n,
                    "run_id": f"run_{run_idx}",
                    "seed": seed,
                    "vo_triggers": n_trig,
                    "static_time_h": round(st_ev.f1_time_h, 4),
                    "comp_time_h": round(cp_ev.f1_time_h, 4),
                    "static_cost_hkd": round(st_ev.f2_cost_hkd, 4),
                    "comp_cost_hkd": round(cp_ev.f2_cost_hkd, 4),
                    "static_urgency": round(st_ev.f3_urgency, 4),
                    "comp_urgency": round(cp_ev.f3_urgency, 4),
                    "static_drone_km": round(st_ev.drone_dist_km, 4),
                    "comp_drone_km": round(cp_ev.drone_dist_km, 4),
                    "delta_drone_km": round(d_dist, 4),
                    "delta_cost_hkd": round(d_cost, 4),
                    "delta_urgency": round(d_urg, 4),
                })
                # Capture a clear triggered sortie for Fig. 7 visualization
                if best_vo_visual is None:
                    for sd in sortie_details:
                        if sd["go_triggers"] > 0 and sd["go_events"]:
                            best_vo_visual = ("go", n, inst, sd)
                            break
                        if sd["back_triggers"] > 0 and sd["back_events"]:
                            best_vo_visual = ("back", n, inst, sd)
                            break
        print(f"  VO sim n={n}: triggered in {trig_runs}/{N_RUNS} runs", flush=True)

    # [3/4] Aggregate Tables & Save CSV/JSON
    print("\n[3/4] Computing performance summary tables...", flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import rasterio

    plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False

    all_modes = ["纯卡车", "协同+静态避障", "协同+复合避障", "单目标GA(时间)", "单目标GA(成本)", "单目标GA(紧迫度)"]
    perf_rows = []
    raw_run_rows = []

    for n in SCALES:
        for mode in all_modes:
            recs = [
                comp_runs_map[(n, s)] if mode == "协同+复合避障" else results_map[(n, mode, s)]
                for s in SEEDS
            ]
            for r in recs:
                raw_run_rows.append({
                    "scale": n, "mode": mode, "seed": r["seed"],
                    "f1_time_h": r["f1_time_h"], "f2_cost_hkd": r["f2_cost_hkd"], "f3_urgency": r["f3_urgency"],
                    "hard_tw_violations": r["hard_tw_violations"], "soft_tw_violations": r["soft_tw_violations"],
                    "truck_dist_km": r["truck_dist_km"], "drone_dist_km": r["drone_dist_km"],
                    "vo_triggers": r.get("vo_triggers", 0),
                })

            succ = [r for r in recs if r["hard_tw_violations"] == 0 and r["f1_time_h"] < 1e5 and r["f2_cost_hkd"] < 1e5 and r["f3_urgency"] < 1e5]
            use = succ if succ else recs
            perf_rows.append({
                "scale": f"n={n}",
                "mode": mode,
                "success_rate_pct": round(100.0 * len(succ) / len(recs), 1),
                "mean_time_h": round(float(np.mean([r["f1_time_h"] for r in use])), 4),
                "sd_time_h": round(float(np.std([r["f1_time_h"] for r in use], ddof=1)), 4),
                "mean_cost_hkd": round(float(np.mean([r["f2_cost_hkd"] for r in use])), 2),
                "sd_cost_hkd": round(float(np.std([r["f2_cost_hkd"] for r in use], ddof=1)), 2),
                "mean_urgency": round(float(np.mean([r["f3_urgency"] for r in use])), 4),
                "sd_urgency": round(float(np.std([r["f3_urgency"] for r in use], ddof=1)), 4),
                "mean_truck_km": round(float(np.mean([r["truck_dist_km"] for r in use])), 2),
                "mean_drone_km": round(float(np.mean([r["drone_dist_km"] for r in use])), 2),
            })

    df_perf = pd.DataFrame(perf_rows)
    df_perf.to_csv(OUT_DIR / "exp3_mode_performance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(raw_run_rows).to_csv(OUT_DIR / "exp3_raw_runs.csv", index=False, encoding="utf-8-sig")
    df_tab6 = pd.DataFrame(vo_table6_rows)
    df_tab6.to_csv(OUT_DIR / "exp3_table6_vo_costs.csv", index=False, encoding="utf-8-sig")

    print("\n=== Comprehensive Mode Performance (HK 2020, n=7, 14, 21 x 25 runs) ===")
    print(df_perf.to_string(index=False))
    print(f"\n=== Table 6: VO Dynamic Obstacle Avoidance Triggered Runs ({len(df_tab6)} total) ===")
    if len(df_tab6) > 0:
        print(df_tab6[["scale", "run_id", "vo_triggers", "static_time_h", "comp_time_h", "static_cost_hkd", "comp_cost_hkd", "delta_drone_km", "delta_cost_hkd", "delta_urgency"]].head(18).to_string(index=False))

    # [4/4] Generate Figures 5, 6, 7 and Compliant MNR Standard Map Route Figure
    print("\n[4/4] Generating Fig. 5, Fig. 6, Fig. 7, and MNR standard map route plot...", flush=True)

    # --- Fig. 5: Bar comparison (Pure Truck vs Collaborative+Static vs Single-Obj GA) ---
    fig5, axes5 = plt.subplots(1, 3, figsize=(15, 4.8), dpi=200)
    x = np.arange(len(SCALES))
    w = 0.25

    def get_vals(mode_name, col):
        return [float(df_perf[(df_perf["scale"] == f"n={s}") & (df_perf["mode"] == mode_name)][col].iloc[0]) for s in SCALES]

    panels = [
        (axes5[0], "mean_time_h", "单目标GA(时间)", "平均配送时间 (h)", "(a) 平均配送时间"),
        (axes5[1], "mean_cost_hkd", "单目标GA(成本)", "平均配送成本 (HKD)", "(b) 平均配送成本"),
        (axes5[2], "mean_urgency", "单目标GA(紧迫度)", "平均需求紧迫度", "(c) 平均紧迫度"),
    ]
    for ax, col, sga_mode, ylabel, title in panels:
        v_tr = get_vals("纯卡车", col)
        v_co = get_vals("协同+静态避障", col)
        v_ga = get_vals(sga_mode, col)
        b1 = ax.bar(x - w, v_tr, w * 0.92, label="纯卡车", color="#9ecae1", edgecolor="#3182bd")
        b2 = ax.bar(x, v_co, w * 0.92, label="协同+静态避障", color="#fdae6b", edgecolor="#e6550d")
        b3 = ax.bar(x + w, v_ga, w * 0.92, label="单目标GA", color="#a1d99b", edgecolor="#31a354")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                fmt = f"{h:.1f}" if h > 50 else f"{h:.2f}"
                ax.text(bar.get_x() + bar.get_width() / 2.0, h, fmt, ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([f"n={s}" for s in SCALES])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)
    fig5.suptitle("香港 2020 场景不同规模下各配送模式综合效能对比 (n=7, 14, 21 × 25 次)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig5.savefig(OUT_DIR / "exp3_fig5_mode_comparison.png", dpi=200)
    plt.close(fig5)

    # --- Fig. 6: 3D Normalized Pareto Front Comparison (Pure Truck vs Collaborative+Static) ---
    fig6 = plt.figure(figsize=(15, 4.8), dpi=200)
    for idx_s, n in enumerate(SCALES):
        ax = fig6.add_subplot(1, 3, idx_s + 1, projection="3d")
        tr_pts = np.vstack([np.array(results_map[(n, "纯卡车", s)]["front_objs"]) for s in SEEDS])
        co_pts = np.vstack([np.array(results_map[(n, "协同+静态避障", s)]["front_objs"]) for s in SEEDS])
        tr_pts = tr_pts[filter_nondominated(tr_pts, tol=1e-6)]
        co_pts = co_pts[filter_nondominated(co_pts, tol=1e-6)]
        comb = np.vstack([tr_pts, co_pts])
        lo, hi = comb.min(axis=0), comb.max(axis=0)
        sp = np.where(hi - lo > 1e-12, hi - lo, 1.0)
        tr_n = (tr_pts - lo) / sp
        co_n = (co_pts - lo) / sp
        ax.scatter(tr_n[:, 0], tr_n[:, 1], tr_n[:, 2], c="#d7191c", marker="o", s=26, alpha=0.7, label="纯卡车")
        ax.scatter(co_n[:, 0], co_n[:, 1], co_n[:, 2], c="#2b83ba", marker="s", s=26, alpha=0.8, label="协同+静态避障")
        ax.set_xlabel("时间")
        ax.set_ylabel("成本")
        ax.set_zlabel("紧迫度")
        ax.set_title(f"({chr(97 + idx_s)}) n={n}")
        ax.legend(fontsize=8, loc="upper right")
    fig6.suptitle("不同配送模式下标准化三维目标空间帕累托前沿对比", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig6.savefig(OUT_DIR / "exp3_fig6_pareto_3d.png", dpi=200)
    plt.close(fig6)

    # --- Fig. 7: Static A* & Dynamic VO Local Zoom-in on Real HK Building Obstacle Grid ---
    fig7, axes7 = plt.subplots(1, 2, figsize=(12.5, 5.6), dpi=200)
    if best_vo_visual is not None:
        leg_kind, n_vis, inst_vis, sd = best_vo_visual
        st_xy = sd["go_static_xy"] if leg_kind == "go" else sd["back_static_xy"]
        dy_xy = sd["go_dynamic_xy"] if leg_kind == "go" else sd["back_dynamic_xy"]
        events = sd["go_events"] if leg_kind == "go" else sd["back_events"]
    else:
        inst_vis = load_instance(21)
        st_xy = grid.get_static_path_xy(tuple(inst_vis.pad_coords_2326[0]), tuple(inst_vis.pad_coords_2326[1]))
        dy_xy = st_xy
        events = []

    # Panel (a): full sortie leg static A* around buildings
    x_all = np.concatenate([st_xy[:, 0], dy_xy[:, 0]])
    y_all = np.concatenate([st_xy[:, 1], dy_xy[:, 1]])
    pad_m = 180.0
    xlo, xhi = float(x_all.min() - pad_m), float(x_all.max() + pad_m)
    ylo, yhi = float(y_all.min() - pad_m), float(y_all.max() + pad_m)

    r_top, c_left = grid.xy_to_rc(xlo, yhi)
    r_bot, c_right = grid.xy_to_rc(xhi, ylo)
    sub_obs = grid.obs[r_top:r_bot + 1, c_left:c_right + 1]
    ext_a = [grid.rc_to_xy(r_bot, c_left)[0], grid.rc_to_xy(r_bot, c_right)[0],
             grid.rc_to_xy(r_bot, c_left)[1], grid.rc_to_xy(r_top, c_left)[1]]

    axes7[0].imshow(sub_obs, cmap="Blues", vmin=0, vmax=1.8, extent=ext_a, origin="upper", alpha=0.85)
    axes7[0].plot(st_xy[:, 0], st_xy[:, 1], "--", color="#d7191c", lw=1.8, label="静态 A* 避障航迹")
    axes7[0].scatter([st_xy[0, 0], st_xy[-1, 0]], [st_xy[0, 1], st_xy[-1, 1]], c="#111111", s=45, zorder=5, label="起降节点")
    axes7[0].set_title("(a) 香港高密建筑群静态 A* 避障路径 (3m 膨胀)")
    axes7[0].set_xlabel("EPSG:2326 Easting (m)")
    axes7[0].set_ylabel("EPSG:2326 Northing (m)")
    axes7[0].legend(fontsize=8, loc="upper right")
    _draw_linear_scalebar(axes7[0], xlo + (xhi - xlo) * 0.06, ylo + (yhi - ylo) * 0.06, 500.0, "0.5")

    # Panel (b): zoom in around VO trigger point
    if events:
        ex0, ey0 = events[0]["drone_xy"]
        zpad = 220.0
        zxlo, zxhi, zylo, zyhi = ex0 - zpad, ex0 + zpad, ey0 - zpad, ey0 + zpad
    else:
        zxlo, zxhi, zylo, zyhi = xlo, xhi, ylo, yhi
    rt2, cl2 = grid.xy_to_rc(zxlo, zyhi)
    rb2, cr2 = grid.xy_to_rc(zxhi, zylo)
    sub_obs2 = grid.obs[rt2:rb2 + 1, cl2:cr2 + 1]
    ext_b = [grid.rc_to_xy(rb2, cl2)[0], grid.rc_to_xy(rb2, cr2)[0],
             grid.rc_to_xy(rb2, cl2)[1], grid.rc_to_xy(rt2, cl2)[1]]
    axes7[1].imshow(sub_obs2, cmap="Blues", vmin=0, vmax=1.8, extent=ext_b, origin="upper", alpha=0.85)
    axes7[1].plot(st_xy[:, 0], st_xy[:, 1], ":", color="#666666", lw=1.5, label="原静态 A* 路径")
    axes7[1].plot(dy_xy[:, 0], dy_xy[:, 1], "--", color="#d7191c", lw=2.0, label="VO 动态重规划轨迹")
    if events:
        import matplotlib.patches as patches
        for ob_ev in events[0]["obstacles"]:
            ox, oy = ob_ev["xy"]
            if zxlo - 50 <= ox <= zxhi + 50 and zylo - 50 <= oy <= zyhi + 50:
                axes7[1].add_patch(patches.Circle((ox, oy), ob_ev["r"], edgecolor="#ff7f00", facecolor="#ff7f00", alpha=0.35, lw=1.8, zorder=6))
                axes7[1].scatter([ox], [oy], c="#ff7f00", s=25, zorder=7, label="动态障碍物 (r=15~30m)")
    axes7[1].set_xlim(zxlo, zxhi)
    axes7[1].set_ylim(zylo, zyhi)
    axes7[1].set_title("(b) 速度障碍法 (VO) 实时动态避障局部重规划")
    axes7[1].set_xlabel("EPSG:2326 Easting (m)")
    axes7[1].set_ylabel("EPSG:2326 Northing (m)")
    handles, labels = axes7[1].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    axes7[1].legend(by_label.values(), by_label.keys(), fontsize=8, loc="upper right")
    _draw_linear_scalebar(axes7[1], zxlo + (zxhi - zxlo) * 0.06, zylo + (zyhi - zylo) * 0.06, 100.0, "0.1")

    fig7.suptitle("香港 2020 实景低空建筑物静态 A* 与动态 VO 避障轨迹验证", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig7.savefig(OUT_DIR / "exp3_fig7_avoidance_zoom.png", dpi=200)
    plt.close(fig7)

    # --- Compliant MNR Standard Map Delivery Route Plot for n=21 ---
    inst21 = load_instance(21)
    # Pick best compromise run for n=21 (lowest urgency among zero-hard-viol runs)
    cand21 = [results_map[(21, "协同+静态避障", s)] for s in SEEDS]
    cand21_ok = [r for r in cand21 if r["hard_tw_violations"] == 0] or cand21
    best21 = min(cand21_ok, key=lambda r: r["f1_time_h"] + 0.05 * r["f3_urgency"])
    ch21 = Chromosome(best21["route"], best21["boundaries"], best21["drone_flags"])
    ev21 = evaluate_solution(ch21, inst21, allow_drone=True)

    mnr_tif = PROCESSED_DIR / "study_mnr_gs2019_4342_hk_2326.tif"
    fig_m, ax_m = plt.subplots(figsize=(10.5, 8.8), dpi=220)
    with rasterio.open(mnr_tif) as src:
        rgb = np.transpose(src.read([1, 2, 3]), (1, 2, 0))
        bnds = src.bounds
        ax_m.imshow(rgb, extent=[bnds.left, bnds.right, bnds.bottom, bnds.top], origin="upper", alpha=0.52)

    # Zoom cleanly to 7-district study extent (standard map boundary unmodified)
    mx0, mx1, my0, my1 = 824500, 845500, 814500, 833500

    # Plot truck route segments
    t_coords = np.array([inst21.coords_2326[nd] for nd in ev21.truck_route])
    ax_m.plot(t_coords[:, 0], t_coords[:, 1], "-", color="#1f4e79", lw=2.1, alpha=0.92, zorder=4, label=f"卡车干线路径 ({ev21.truck_dist_km:.1f} km)")

    # Plot drone static A* sorties
    for idx_d, (u, k, v) in enumerate(ev21.drone_sorties):
        p_go = grid.get_static_path_xy(tuple(inst21.pad_coords_2326[u]), tuple(inst21.pad_coords_2326[k]))
        p_bk = grid.get_static_path_xy(tuple(inst21.pad_coords_2326[k]), tuple(inst21.pad_coords_2326[v]))
        lbl = f"无人机低空避障航线 ({len(ev21.drone_sorties)} 架次, {ev21.drone_dist_km:.1f} km)" if idx_d == 0 else None
        ax_m.plot(p_go[:, 0], p_go[:, 1], "--", color="#e31a1c", lw=1.6, alpha=0.9, zorder=5, label=lbl)
        ax_m.plot(p_bk[:, 0], p_bk[:, 1], ":", color="#fb6a4a", lw=1.4, alpha=0.85, zorder=5)

    # Plot Depot & Demand nodes
    drone_set = {k for (_, k, _) in ev21.drone_sorties}
    truck_cust = [i for i in range(1, 22) if i not in drone_set]
    drone_cust = [i for i in range(1, 22) if i in drone_set]
    ax_m.scatter(inst21.coords_2326[truck_cust, 0], inst21.coords_2326[truck_cust, 1], c="#1f4e79", edgecolors="white", s=46, zorder=7, label="卡车服务需求点")
    ax_m.scatter(inst21.coords_2326[drone_cust, 0], inst21.coords_2326[drone_cust, 1], c="#e31a1c", edgecolors="white", marker="^", s=56, zorder=8, label="无人机服务需求点")
    ax_m.scatter([inst21.coords_2326[0, 0]], [inst21.coords_2326[0, 1]], c="#ffbf00", edgecolors="#111111", marker="*", s=190, zorder=9, label="应急配送中心 (Depot)")
    for i in range(1, 22):
        ax_m.annotate(inst21.node_ids[i], (inst21.coords_2326[i, 0] + 150, inst21.coords_2326[i, 1] + 120),
                      fontsize=7, fontweight="bold", color="#222222",
                      bbox=dict(facecolor="white", edgecolor="none", alpha=0.65, pad=0.3), zorder=10)

    ax_m.set_xlim(mx0, mx1)
    ax_m.set_ylim(my0, my1)
    ax_m.set_aspect("equal")
    ax_m.set_xlabel("EPSG:2326 Easting (m)")
    ax_m.set_ylabel("EPSG:2326 Northing (m)")
    ax_m.set_title(
        f"香港 2020 七区空-地协同配送最优权衡路径图 (n=21: 耗时 {ev21.f1_time_h:.2f} h, 成本 {ev21.f2_cost_hkd:.1f} HKD, 紧迫度 {ev21.f3_urgency:.2f})",
        fontsize=10.5, fontweight="bold",
    )
    ax_m.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
    _draw_linear_scalebar(ax_m, mx0 + 900, my0 + 900, 4000.0, "4")

    fig_m.text(
        0.5, 0.012,
        "注：该图基于自然资源部标准地图服务网站（http://bzdt.ch.mnr.gov.cn/index.html）下载的审图号为 GS(2019)4342 号的标准地图制作，底图边界完全无修改；比例尺采用线划比例尺。",
        ha="center", va="bottom", fontsize=8, color="#333333",
    )
    plt.tight_layout(rect=[0, 0.035, 1, 1])
    fig_m.savefig(OUT_DIR / "exp3_mnr_collaborative_routes_n21.png", dpi=220)
    plt.close(fig_m)

    summary = {
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "scales": SCALES,
        "n_runs": N_RUNS,
        "mode_performance": perf_rows,
        "vo_triggered_total_runs": len(df_tab6),
        "n21_best_route_summary": {
            "seed": best21["seed"],
            "f1_time_h": round(ev21.f1_time_h, 4),
            "f2_cost_hkd": round(ev21.f2_cost_hkd, 2),
            "f3_urgency": round(ev21.f3_urgency, 4),
            "truck_dist_km": round(ev21.truck_dist_km, 2),
            "drone_dist_km": round(ev21.drone_dist_km, 2),
            "drone_sorties": [(inst21.node_ids[u], inst21.node_ids[k], inst21.node_ids[v]) for (u, k, v) in ev21.drone_sorties],
            "truck_route": [inst21.node_ids[nd] for nd in ev21.truck_route],
        },
    }
    with open(OUT_DIR / "exp3_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nAll Exp3 outputs saved to {OUT_DIR} (Total elapsed: {summary['total_elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()

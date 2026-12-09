"""Experiment 2 (Sections 3.4.2 & 3.4.3): Ablation & MOEA/D / SPEA2 Comparison on HK 2020 n=7, 12, 18 (25 runs)."""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

# Prevent OpenBLAS/OMP from reserving huge per-process virtual memory on Windows
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
sys.path.insert(0, str(BASE_DIR / "src"))

from air_ground.data_loader import load_instance
from air_ground.model_core import (
    compute_hv_3d,
    compute_igd,
    compute_spacing,
    filter_nondominated,
)
from air_ground.moea_baselines import BaselineConfig, run_moead, run_spea2
from air_ground.nsga2_improved import NSGA2Config, run_nsga2

OUT_DIR = BASE_DIR / "results" / "exp2_ablation_and_moea"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCALES = [7, 12, 18]
N_RUNS = 25
SEEDS = [2020 + i for i in range(N_RUNS)]

ALGOS = [
    "传统 NSGA-II",
    "传统+精英档案",
    "传统+定向变异",
    "改进 NSGA-II",
    "MOEA/D",
    "SPEA2",
]


def _worker_run(task: Tuple[int, str, int]) -> Tuple[int, str, int, List[List[float]], float]:
    """Run one (scale, algorithm, seed) job in a worker process."""
    n, algo, seed = task
    inst = load_instance(n)
    t0 = time.perf_counter()

    if algo == "传统 NSGA-II":
        front = run_nsga2(inst, NSGA2Config(use_archive=False, use_guided_mutation=False, seed=seed))
    elif algo == "传统+精英档案":
        front = run_nsga2(inst, NSGA2Config(use_archive=True, use_guided_mutation=False, seed=seed))
    elif algo == "传统+定向变异":
        front = run_nsga2(inst, NSGA2Config(use_archive=False, use_guided_mutation=True, seed=seed))
    elif algo == "改进 NSGA-II":
        front = run_nsga2(inst, NSGA2Config(use_archive=True, use_guided_mutation=True, seed=seed))
    elif algo == "MOEA/D":
        front = run_moead(inst, BaselineConfig(seed=seed))
    elif algo == "SPEA2":
        front = run_spea2(inst, BaselineConfig(seed=seed))
    else:
        raise ValueError(f"Unknown algo: {algo}")

    elapsed = time.perf_counter() - t0
    objs_list = [list(ind.objs) for ind in front]
    return n, algo, seed, objs_list, elapsed


def safe_wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided paired Wilcoxon signed-rank test p-value."""
    from scipy.stats import wilcoxon

    diff = a - b
    if np.all(np.abs(diff) < 1e-12):
        return 1.0
    try:
        res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
        return float(res.pvalue)
    except Exception:
        return 1.0


def main():
    t_all = time.perf_counter()
    max_workers = min(6, max(1, (os.cpu_count() or 4) // 2))
    tasks = [(n, algo, seed) for n in SCALES for algo in ALGOS for seed in SEEDS]
    print(f"Launching Exp2: {len(tasks)} runs ({SCALES} x {len(ALGOS)} algos x {N_RUNS} seeds) on {max_workers} workers...", flush=True)

    # Store fronts: fronts[n][algo][seed] = np.ndarray shape (K, 3)
    fronts: Dict[int, Dict[str, Dict[int, np.ndarray]]] = {
        n: {algo: {} for algo in ALGOS} for n in SCALES
    }
    timings: Dict[int, Dict[str, List[float]]] = {
        n: {algo: [] for algo in ALGOS} for n in SCALES
    }

    done = 0
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker_run, t) for t in tasks]
        for fut in as_completed(futs):
            n, algo, seed, objs_list, elapsed = fut.result()
            fronts[n][algo][seed] = np.array(objs_list, dtype=np.float64) if objs_list else np.zeros((0, 3))
            timings[n][algo].append(elapsed)
            done += 1
            if done % 30 == 0 or done == len(tasks):
                print(f"  Progress: {done}/{len(tasks)} runs completed ({time.perf_counter() - t_all:.1f}s elapsed)", flush=True)

    # Build reference Pareto front P* per scale from union of all 6 algos x 25 runs
    raw_rows = []
    ref_fronts_info = {}
    for n in SCALES:
        all_pts_list = [
            fronts[n][algo][seed]
            for algo in ALGOS
            for seed in SEEDS
            if len(fronts[n][algo][seed]) > 0
        ]
        union_pts = np.vstack(all_pts_list)
        # Filter feasible / non-penalty points for clean normalization if any exist
        feas_mask = np.all(union_pts < 99999.0, axis=1)
        if np.any(feas_mask):
            union_pts = union_pts[feas_mask]
        nd_mask = filter_nondominated(union_pts, tol=1e-7)
        ref_front = union_pts[nd_mask]
        ref_min = ref_front.min(axis=0)
        ref_max = ref_front.max(axis=0)
        ref_span = np.where(ref_max - ref_min > 1e-12, ref_max - ref_min, 1.0)
        hv_ref_pt = np.array([1.1, 1.1, 1.1])

        ref_fronts_info[f"n={n}"] = {
            "ref_front_size": int(len(ref_front)),
            "min_objs": [round(float(x), 6) for x in ref_min],
            "max_objs": [round(float(x), 6) for x in ref_max],
        }

        for algo in ALGOS:
            for seed in SEEDS:
                pts = fronts[n][algo][seed]
                if len(pts) > 0:
                    pts_feas = pts[np.all(pts < 99999.0, axis=1)]
                else:
                    pts_feas = pts
                igd_val = compute_igd(pts_feas, ref_front, normalize=True)
                sp_val = compute_spacing(pts_feas, normalize=True)
                if len(pts_feas) > 0:
                    pts_norm = (pts_feas - ref_min) / ref_span
                    hv_val = compute_hv_3d(pts_norm, hv_ref_pt)
                else:
                    hv_val = 0.0
                raw_rows.append({
                    "scale": n,
                    "algorithm": algo,
                    "seed": seed,
                    "n_solutions": int(len(pts_feas)),
                    "IGD": igd_val,
                    "HV": hv_val,
                    "SP": sp_val,
                })

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(OUT_DIR / "exp2_raw_metrics.csv", index=False, encoding="utf-8-sig")

    # Table 4: Ablation (paired Wilcoxon vs 传统 NSGA-II)
    ablation_algos = ["传统 NSGA-II", "传统+精英档案", "传统+定向变异", "改进 NSGA-II"]
    tab4_rows = []
    for n in SCALES:
        base_df = df_raw[(df_raw["scale"] == n) & (df_raw["algorithm"] == "传统 NSGA-II")].sort_values("seed")
        for algo in ablation_algos:
            sub = df_raw[(df_raw["scale"] == n) & (df_raw["algorithm"] == algo)].sort_values("seed")
            p_igd = None if algo == "传统 NSGA-II" else safe_wilcoxon_p(sub["IGD"].to_numpy(), base_df["IGD"].to_numpy())
            p_hv = None if algo == "传统 NSGA-II" else safe_wilcoxon_p(sub["HV"].to_numpy(), base_df["HV"].to_numpy())
            p_sp = None if algo == "传统 NSGA-II" else safe_wilcoxon_p(sub["SP"].to_numpy(), base_df["SP"].to_numpy())
            tab4_rows.append({
                "scale": f"n={n}",
                "algorithm": algo,
                "IGD_mean": round(float(sub["IGD"].mean()), 4),
                "IGD_sd": round(float(sub["IGD"].std(ddof=1)), 4),
                "HV_mean": round(float(sub["HV"].mean()), 4),
                "HV_sd": round(float(sub["HV"].std(ddof=1)), 4),
                "SP_mean": round(float(sub["SP"].mean()), 4),
                "SP_sd": round(float(sub["SP"].std(ddof=1)), 4),
                "p_IGD": None if p_igd is None else round(p_igd, 4),
                "p_HV": None if p_hv is None else round(p_hv, 4),
                "p_SP": None if p_sp is None else round(p_sp, 4),
                "mean_time_s": round(float(np.mean(timings[n][algo])), 2),
            })
    df_tab4 = pd.DataFrame(tab4_rows)
    df_tab4.to_csv(OUT_DIR / "exp2_ablation_table4.csv", index=False, encoding="utf-8-sig")

    # Table 5: Multi-objective comparison (paired Wilcoxon vs 改进 NSGA-II)
    comp_algos = ["MOEA/D", "SPEA2", "改进 NSGA-II"]
    tab5_rows = []
    for n in SCALES:
        imp_df = df_raw[(df_raw["scale"] == n) & (df_raw["algorithm"] == "改进 NSGA-II")].sort_values("seed")
        for algo in comp_algos:
            sub = df_raw[(df_raw["scale"] == n) & (df_raw["algorithm"] == algo)].sort_values("seed")
            p_igd = None if algo == "改进 NSGA-II" else safe_wilcoxon_p(sub["IGD"].to_numpy(), imp_df["IGD"].to_numpy())
            p_hv = None if algo == "改进 NSGA-II" else safe_wilcoxon_p(sub["HV"].to_numpy(), imp_df["HV"].to_numpy())
            p_sp = None if algo == "改进 NSGA-II" else safe_wilcoxon_p(sub["SP"].to_numpy(), imp_df["SP"].to_numpy())
            tab5_rows.append({
                "scale": f"n={n}",
                "algorithm": algo,
                "IGD_mean": round(float(sub["IGD"].mean()), 4),
                "IGD_sd": round(float(sub["IGD"].std(ddof=1)), 4),
                "HV_mean": round(float(sub["HV"].mean()), 4),
                "HV_sd": round(float(sub["HV"].std(ddof=1)), 4),
                "SP_mean": round(float(sub["SP"].mean()), 4),
                "SP_sd": round(float(sub["SP"].std(ddof=1)), 4),
                "p_IGD": None if p_igd is None else round(p_igd, 4),
                "p_HV": None if p_hv is None else round(p_hv, 4),
                "p_SP": None if p_sp is None else round(p_sp, 4),
                "mean_time_s": round(float(np.mean(timings[n][algo])), 2),
            })
    df_tab5 = pd.DataFrame(tab5_rows)
    df_tab5.to_csv(OUT_DIR / "exp2_comparison_table5.csv", index=False, encoding="utf-8-sig")

    summary = {
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "scales": SCALES,
        "n_runs": N_RUNS,
        "reference_fronts": ref_fronts_info,
        "table4_ablation": tab4_rows,
        "table5_comparison": tab5_rows,
    }
    with open(OUT_DIR / "exp2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== Table 4: Ablation Experiment (HK 2020, 25 runs) ===")
    print(df_tab4.to_string(index=False))
    print("\n=== Table 5: Multi-Objective Algorithm Comparison (HK 2020, 25 runs) ===")
    print(df_tab5.to_string(index=False))

    # Plot 2x2 summary figure (Ablation IGD/HV + Comparison IGD/HV across n=7, 12, 18)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=200)
    x = np.arange(len(SCALES))

    def plot_bars(ax, df_t, algo_list, metric, ylabel, title, colors):
        width = 0.78 / len(algo_list)
        for idx, alg in enumerate(algo_list):
            sub = df_t[df_t["algorithm"] == alg]
            means = [float(sub[sub["scale"] == f"n={s}"][f"{metric}_mean"].iloc[0]) for s in SCALES]
            sds = [float(sub[sub["scale"] == f"n={s}"][f"{metric}_sd"].iloc[0]) for s in SCALES]
            offset = (idx - (len(algo_list) - 1) / 2.0) * width
            ax.bar(x + offset, means, width * 0.92, yerr=sds, capsize=3, label=alg, color=colors[idx], alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"n={s}" for s in SCALES])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)

    c_abl = ["#999999", "#6baed6", "#fd8d3c", "#d7191c"]
    c_cmp = ["#7570b3", "#1b9e77", "#d7191c"]
    plot_bars(axes[0, 0], df_tab4, ablation_algos, "IGD", "IGD (越小越优)", "(a) 消融实验：IGD 对比", c_abl)
    plot_bars(axes[0, 1], df_tab4, ablation_algos, "HV", "归一化 HV (越大越优)", "(b) 消融实验：HV 对比", c_abl)
    plot_bars(axes[1, 0], df_tab5, comp_algos, "IGD", "IGD (越小越优)", "(c) 多目标算法对比：IGD", c_cmp)
    plot_bars(axes[1, 1], df_tab5, comp_algos, "HV", "归一化 HV (越大越优)", "(d) 多目标算法对比：HV", c_cmp)

    fig.suptitle("香港 2020 场景 (n=7, 12, 18 × 25 次) 改进 NSGA-II 消融与多目标对比结果", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp2_ablation_and_moea_plots.png", dpi=200)
    plt.close(fig)
    print(f"\nSaved plots to {OUT_DIR / 'exp2_ablation_and_moea_plots.png'} (Total elapsed: {summary['total_elapsed_s']}s)")


if __name__ == "__main__":
    main()

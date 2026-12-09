"""Generate publication-grade refined Figures 3, 5, 6, and 7 (300 DPI)."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
sys.path.insert(0, str(BASE_DIR / "src"))

from air_ground.data_loader import PROCESSED_DIR, load_instance
from air_ground.model_core import Chromosome, evaluate_solution, filter_nondominated
from air_ground.nsga2_improved import NSGA2Config, run_nsga2

OUT_EXP3 = BASE_DIR / "results" / "exp3_collaborative_and_vo"


def _setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
    plt.rcParams["mathtext.fontset"] = "stix"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def draw_linear_scalebar(ax, x0: float, y0: float, total_m: float, labels: Tuple[str, str, str], height_frac: float = 0.014):
    """Draw a clean publication-grade alternating black/white linear scale bar (线划比例尺)."""
    import matplotlib.patches as mpatches
    ymin, ymax = ax.get_ylim()
    h = (ymax - ymin) * height_frac
    half = total_m / 2.0
    ax.add_patch(mpatches.Rectangle((x0, y0), half, h, facecolor="#111111", edgecolor="#111111", lw=0.7, zorder=20))
    ax.add_patch(mpatches.Rectangle((x0 + half, y0), half, h, facecolor="#ffffff", edgecolor="#111111", lw=0.7, zorder=20))
    ax.text(x0, y0 + h * 1.45, labels[0], ha="center", va="bottom", fontsize=7.5, color="#111111", zorder=20)
    ax.text(x0 + half, y0 + h * 1.45, labels[1], ha="center", va="bottom", fontsize=7.5, color="#111111", zorder=20)
    ax.text(x0 + total_m, y0 + h * 1.45, labels[2], ha="center", va="bottom", fontsize=7.5, color="#111111", zorder=20)


def draw_north_arrow(ax, x_frac: float = 0.93, y_frac: float = 0.91):
    """Draw a crisp publication-grade North arrow in axes fraction coordinates."""
    ax.annotate(
        "N",
        xy=(x_frac, y_frac + 0.04),
        xytext=(x_frac, y_frac - 0.045),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color="#111111",
        arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#111111", mutation_scale=13),
        zorder=25,
    )


# ---------------------------------------------------------------------------
# Figure 5: Mode Comparison Bar Chart (Journal style: top shared legend, clean spines)
# ---------------------------------------------------------------------------
def build_fig5():
    import pandas as pd
    plt = _setup_plt()
    df = pd.read_csv(OUT_EXP3 / "exp3_mode_performance.csv")
    scales = [7, 14, 21]
    x = np.arange(len(scales))
    w = 0.27

    def get_vals(mode_name: str, col: str) -> List[float]:
        return [float(df[(df["scale"] == f"n={s}") & (df["mode"] == mode_name)][col].iloc[0]) for s in scales]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.4), dpi=300)
    panels = [
        (axes[0], "mean_time_h", "单目标GA(时间)", "平均配送时间 (h)", "(a) 平均配送时间", 2.38),
        (axes[1], "mean_cost_hkd", "单目标GA(成本)", "平均配送成本 (HKD)", "(b) 平均配送成本", 645.0),
        (axes[2], "mean_urgency", "单目标GA(紧迫度)", "平均紧迫度", "(c) 平均紧迫度", 27.5),
    ]

    c_tr, ec_tr = "#cdeac0", "#4d924d"
    c_co, ec_co = "#f6c1c4", "#c95a63"
    c_ga, ec_ga = "#6baed6", "#2b6cb0"

    for ax, col, sga_mode, ylabel, sub_title, ymax in panels:
        v_tr = get_vals("纯卡车", col)
        v_co = get_vals("协同+静态避障", col)
        v_ga = get_vals(sga_mode, col)

        b1 = ax.bar(x - w, v_tr, w * 0.86, label="纯卡车", color=c_tr, edgecolor=ec_tr, lw=0.8)
        b2 = ax.bar(x, v_co, w * 0.86, label="协同+静态避障", color=c_co, edgecolor=ec_co, lw=0.8)
        b3 = ax.bar(x + w, v_ga, w * 0.86, label="单目标GA", color=c_ga, edgecolor=ec_ga, lw=0.8)

        lbl_fs = 6.7 if col == "mean_cost_hkd" else 7.6
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + ymax * 0.014,
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=lbl_fs,
                    color="#222222",
                )

        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}" for s in scales], fontsize=9.5)
        ax.set_xlabel("需求点规模", fontsize=9.5, labelpad=4)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_ylim(0, ymax)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_linewidth(0.8)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.grid(axis="y", linestyle="--", alpha=0.28, lw=0.6)
        ax.set_axisbelow(True)
        ax.text(0.5, -0.23, sub_title, transform=ax.transAxes, ha="center", va="top", fontsize=10.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=10,
        bbox_to_anchor=(0.5, 0.99),
        handlelength=1.6,
        columnspacing=2.2,
    )
    plt.tight_layout(rect=[0.0, 0.06, 1.0, 0.91])
    out_path = OUT_EXP3 / "exp3_fig5_mode_comparison.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved refined Fig 5 -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Figure 6: 3D Normalized Pareto Fronts (Feasible fronts, floor projections, clean labels)
# ---------------------------------------------------------------------------
def _worker_fig6(task: Tuple[int, bool, int]) -> Tuple[int, bool, List[List[float]]]:
    n, allow_drone, seed = task
    inst = load_instance(n)
    front = run_nsga2(inst, NSGA2Config(use_archive=True, use_guided_mutation=True, allow_drone=allow_drone, seed=seed))
    # Keep strictly feasible (zero hard TW violation) solutions so outliers don't crush the Z-axis
    pts = [list(ind.objs) for ind in front if ind.eval_res.hard_tw_violations == 0]
    if not pts:
        pts = [list(ind.objs) for ind in front]
    return n, allow_drone, pts


def build_fig6():
    import pandas as pd
    from matplotlib.lines import Line2D
    from mpl_toolkits.mplot3d import proj3d
    from matplotlib.patches import FancyArrowPatch

    class Arrow3D(FancyArrowPatch):
        def __init__(self, xs, ys, zs, *args, **kwargs):
            super().__init__((0, 0), (0, 0), *args, **kwargs)
            self._verts3d = xs, ys, zs

        def do_3d_projection(self, renderer=None):
            xs3d, ys3d, zs3d = self._verts3d
            xs, ys, zs = proj3d.proj_transform(xs3d, ys3d, zs3d, self.axes.M)
            self.set_positions((xs[0], ys[0]), (xs[1], ys[1]))
            return np.min(zs)

    plt = _setup_plt()
    scales = [7, 14, 21]
    seeds = [2020, 2021, 2022, 2023, 2024, 2025]
    tasks = [(n, ad, s) for n in scales for ad in (False, True) for s in seeds]

    collected = {(n, ad): [] for n in scales for ad in (False, True)}
    print(f"[INFO] Computing feasible Pareto fronts for Fig 6 ({len(tasks)} lean jobs on 4 workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_worker_fig6, t) for t in tasks]
        done = 0
        for fut in as_completed(futs):
            n, ad, pts = fut.result()
            collected[(n, ad)].extend(pts)
            done += 1
            if done % 9 == 0 or done == len(tasks):
                print(f"  Fig 6 progress: {done}/{len(tasks)}", flush=True)

    df_raw = pd.read_csv(OUT_EXP3 / "exp3_raw_runs.csv")
    df_perf = pd.read_csv(OUT_EXP3 / "exp3_mode_performance.csv")

    fig = plt.figure(figsize=(14.6, 5.0), dpi=300)
    for idx_s, n in enumerate(scales):
        ax = fig.add_subplot(1, 3, idx_s + 1, projection="3d")
        tr_all = np.array(collected[(n, False)], dtype=np.float64)
        co_all = np.array(collected[(n, True)], dtype=np.float64)

        tr_pts = tr_all[filter_nondominated(tr_all, tol=1e-6)]
        co_pts = co_all[filter_nondominated(co_all, tol=1e-6)]

        # Keep richer unique near-front points if pure truck has very few exact ND points
        if len(tr_pts) < 12 and len(tr_all) > len(tr_pts):
            _, uniq_idx = np.unique(np.round(tr_all, 4), axis=0, return_index=True)
            tr_pts = tr_all[uniq_idx]
        if len(co_pts) > 55:
            order = np.argsort(co_pts[:, 0])
            pick = np.linspace(0, len(order) - 1, 50, dtype=int)
            co_pts = co_pts[order[pick]]
        if len(tr_pts) > 55:
            order = np.argsort(tr_pts[:, 0])
            pick = np.linspace(0, len(order) - 1, 50, dtype=int)
            tr_pts = tr_pts[order[pick]]

        # Feasible single-objective GA anchor points from Exp 3 (25 runs)
        sga_modes = ["单目标GA(时间)", "单目标GA(成本)", "单目标GA(紧迫度)"]
        sub_sga = df_raw[(df_raw["scale"] == n) & (df_raw["mode"].isin(sga_modes)) & (df_raw["hard_tw_violations"] == 0)]
        sga_pts = sub_sga[["f1_time_h", "f2_cost_hkd", "f3_urgency"]].to_numpy(dtype=np.float64)
        if len(sga_pts) > 24:
            _, uniq_s = np.unique(np.round(sga_pts, 3), axis=0, return_index=True)
            sga_pts = sga_pts[uniq_s]
            if len(sga_pts) > 24:
                pick = np.linspace(0, len(sga_pts) - 1, 24, dtype=int)
                sga_pts = sga_pts[pick]

        # Mode mean points from Exp 3 summary table for transition arrow
        row_tr = df_perf[(df_perf["scale"] == f"n={n}") & (df_perf["mode"] == "纯卡车")].iloc[0]
        row_co = df_perf[(df_perf["scale"] == f"n={n}") & (df_perf["mode"] == "协同+静态避障")].iloc[0]
        m_tr = np.array([row_tr["mean_time_h"], row_tr["mean_cost_hkd"], row_tr["mean_urgency"]], dtype=np.float64)
        m_co = np.array([row_co["mean_time_h"], row_co["mean_cost_hkd"], row_co["mean_urgency"]], dtype=np.float64)

        dt_pct = (m_co[0] - m_tr[0]) / m_tr[0] * 100.0
        dc_pct = (m_co[1] - m_tr[1]) / m_tr[1] * 100.0
        du_pct = (m_co[2] - m_tr[2]) / m_tr[2] * 100.0

        # Joint normalization across all plotted points
        comb_list = [tr_pts, co_pts, m_tr[None, :], m_co[None, :]]
        if len(sga_pts) > 0:
            comb_list.append(sga_pts)
        comb = np.vstack(comb_list)
        lo, hi = comb.min(axis=0), comb.max(axis=0)
        sp = np.where(hi - lo > 1e-12, hi - lo, 1.0)

        tr_n = (tr_pts - lo) / sp
        co_n = (co_pts - lo) / sp
        sga_n = (sga_pts - lo) / sp if len(sga_pts) > 0 else np.empty((0, 3))
        m_tr_n = (m_tr - lo) / sp
        m_co_n = (m_co - lo) / sp

        # Three orthogonal wall projections (floor z=-0.02, back-left y=1.04, back-right x=-0.04)
        # Note: with azim=-52, visible back walls are z=-0.02 (bottom), y=1.04 (back-right), x=-0.04 (back-left)
        for pts_n, col, mk in ((tr_n, "#e05a5a", "o"), (co_n, "#3b82c4", "s"), (sga_n, "#2e9e66", "D")):
            if len(pts_n) == 0:
                continue
            ax.scatter(pts_n[:, 0], pts_n[:, 1], np.full(len(pts_n), -0.02), c=col, marker=mk, s=22, alpha=0.18, edgecolors="none", depthshade=False)
            ax.scatter(pts_n[:, 0], np.full(len(pts_n), 1.04), pts_n[:, 2], c=col, marker=mk, s=20, alpha=0.16, edgecolors="none", depthshade=False)
            ax.scatter(np.full(len(pts_n), -0.04), pts_n[:, 1], pts_n[:, 2], c=col, marker=mk, s=20, alpha=0.16, edgecolors="none", depthshade=False)

        # 3D scatter points
        if len(sga_n) > 0:
            ax.scatter(sga_n[:, 0], sga_n[:, 1], sga_n[:, 2], c="#2e9e66", edgecolor="#ffffff", lw=0.45, marker="D", s=34, alpha=0.82, depthshade=False)
        ax.scatter(tr_n[:, 0], tr_n[:, 1], tr_n[:, 2], c="#e05a5a", edgecolor="#ffffff", lw=0.45, marker="o", s=52, alpha=0.90, depthshade=False)
        ax.scatter(co_n[:, 0], co_n[:, 1], co_n[:, 2], c="#3b82c4", edgecolor="#ffffff", lw=0.45, marker="s", s=46, alpha=0.92, depthshade=False)

        # Highlight mode means (stars) & 3D transition arrow from Pure Truck -> Collaborative
        ax.scatter([m_tr_n[0]], [m_tr_n[1]], [m_tr_n[2]], c="#b2182b", edgecolor="#ffffff", lw=0.8, marker="*", s=165, zorder=20, depthshade=False)
        ax.scatter([m_co_n[0]], [m_co_n[1]], [m_co_n[2]], c="#08519c", edgecolor="#ffffff", lw=0.8, marker="*", s=165, zorder=20, depthshade=False)

        arr = Arrow3D(
            [m_tr_n[0], m_co_n[0]],
            [m_tr_n[1], m_co_n[1]],
            [m_tr_n[2], m_co_n[2]],
            mutation_scale=13,
            lw=1.35,
            ls="--",
            arrowstyle="-|>",
            color="#444444",
            alpha=0.82,
            zorder=15,
        )
        ax.add_artist(arr)

        # Annotate three-objective simultaneous reduction at arrow midpoint
        mid = 0.50 * (m_tr_n + m_co_n)
        lbl_box = f"时间 {dt_pct:.1f}%\n成本 {dc_pct:.1f}%\n紧迫度 {du_pct:.1f}%"
        ax.text(
            mid[0] - 0.04,
            mid[1] + 0.02,
            min(0.92, mid[2] + 0.16),
            lbl_box,
            fontsize=7.6,
            color="#222222",
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#999999", lw=0.65, alpha=0.88),
            zorder=25,
        )

        ax.set_xlim(-0.04, 1.04)
        ax.set_ylim(-0.04, 1.04)
        ax.set_zlim(-0.02, 1.04)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_zticks([0.0, 0.5, 1.0])
        ax.tick_params(axis="both", which="major", labelsize=7.5, pad=2)
        ax.tick_params(axis="z", which="major", labelsize=7.5, pad=4)

        ax.set_xlabel("归一化时间", fontsize=9.0, labelpad=6)
        ax.set_ylabel("归一化成本", fontsize=9.0, labelpad=6)
        ax.set_zlabel("归一化紧迫度", fontsize=9.0, labelpad=8)
        ax.view_init(elev=21, azim=-50)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor("#d8d8d8")
        ax.yaxis.pane.set_edgecolor("#d8d8d8")
        ax.zaxis.pane.set_edgecolor("#d8d8d8")
        ax.set_title(f"({chr(97 + idx_s)}) $n$={n}", y=-0.12, fontsize=10.5)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="纯卡车前沿", markerfacecolor="#e05a5a", markersize=7.2),
        Line2D([0], [0], marker="s", color="w", label="协同+静态避障前沿", markerfacecolor="#3b82c4", markersize=6.8),
        Line2D([0], [0], marker="D", color="w", label="单目标GA可行解", markerfacecolor="#2e9e66", markersize=6.0),
        Line2D([0], [0], marker="*", color="#444444", ls="--", lw=1.2, label="模式均值与同步优化跃迁", markerfacecolor="#08519c", markersize=9.5),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=9.8,
        bbox_to_anchor=(0.5, 0.985),
        columnspacing=1.8,
    )
    plt.subplots_adjust(left=0.02, right=0.96, bottom=0.12, top=0.90, wspace=0.14)
    out_path = OUT_EXP3 / "exp3_fig6_pareto_3d.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved refined Fig 6 -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Figure 7: Vector Buildings + Static A* & Dynamic VO Local Zoom (1:1 Square Panels)
# ---------------------------------------------------------------------------
def build_fig7():
    import geopandas as gpd
    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D
    from shapely.geometry import box
    from air_ground.vo_avoidance import StaticObstacleGrid, evaluate_with_vo_dynamic_avoidance, generate_dynamic_obstacles
    plt = _setup_plt()
    print("[INFO] Loading vector buildings, roads, and replaying VO case for Fig 7...", flush=True)
    grid = StaticObstacleGrid()
    bldgs = gpd.read_file(PROCESSED_DIR / "study_buildings.gpkg").to_crs(2326)
    roads = gpd.read_file(PROCESSED_DIR / "study_roads_truck_topo.gpkg").to_crs(2326)

    # Replay a rich VO-triggered run (n=14, seed=2037 has clean +0.13km deflection; also check n=14 seed=2026)
    inst = load_instance(14)
    best_vo_sample = None
    best_static_sample = None

    for seed in (2037, 2026, 2043, 2021):
        front = run_nsga2(inst, NSGA2Config(use_archive=True, use_guided_mutation=True, allow_drone=True, seed=seed))
        valid_idx = [i for i, ind in enumerate(front) if ind.eval_res.hard_tw_violations == 0]
        pool_idx = valid_idx if valid_idx else list(range(len(front)))
        objs = np.array([front[i].objs for i in pool_idx], dtype=np.float64)
        lo, hi = objs.min(axis=0), objs.max(axis=0)
        sp = np.where(hi - lo > 1e-12, hi - lo, 1.0)
        rep = front[pool_idx[int(np.argmin(np.linalg.norm((objs - lo) / sp, axis=1)))]]

        _, _, _, sortie_details = evaluate_with_vo_dynamic_avoidance(rep.chrom, inst, grid, seed=seed)
        for sd in sortie_details:
            for kind in ("go", "back"):
                evs = sd[f"{kind}_events"]
                st_xy = sd[f"{kind}_static_xy"]
                dy_xy = sd[f"{kind}_dynamic_xy"]
                # Track a nice urban static leg with turns
                if best_static_sample is None or len(st_xy) > len(best_static_sample[0]):
                    best_static_sample = (st_xy, sd)
                if evs and best_vo_sample is None:
                    best_vo_sample = (st_xy, dy_xy, evs, sd)
        if best_vo_sample is not None:
            break

    assert best_vo_sample is not None and best_static_sample is not None
    st_xy_b, dy_xy_b, evs_b, sd_b = best_vo_sample

    # For Panel (a), pick a 1:1 square dense Kowloon window (1.1 km x 1.1 km) centered around a real urban sortie turning region
    st_xy_a, _ = best_static_sample
    # Find the point along st_xy_a with highest building density around it (or midpoint of a dense urban sortie)
    # Better: use the n=21 summary sorties and pick one inside dense Kowloon (Yau Tsim Mong / Kowloon City / Sham Shui Po)
    inst21 = load_instance(21)
    with open(OUT_EXP3 / "exp3_summary.json", "r", encoding="utf-8") as f:
        s21 = json.load(f)["n21_best_route_summary"]
    id2idx = {nid: i for i, nid in enumerate(inst21.node_ids)}

    best_dense_a = None
    best_bldg_cnt = -1
    for (u_id, k_id, v_id) in s21["drone_sorties"]:
        u, k = id2idx[u_id], id2idx[k_id]
        p_go = grid.get_static_path_xy(tuple(inst21.pad_coords_2326[u]), tuple(inst21.pad_coords_2326[k]))
        # Check midpoint window of 1200m x 1200m
        mid_xy = p_go[len(p_go) // 2]
        # Prefer a sortie where at least one endpoint is inside the 1200m square
        ep_xy = p_go[-1]
        cx = 0.45 * mid_xy[0] + 0.55 * ep_xy[0]
        cy = 0.45 * mid_xy[1] + 0.55 * ep_xy[1]
        win = box(cx - 600, cy - 600, cx + 600, cy + 600)
        cnt = int(bldgs.sindex.query(win, predicate="intersects").size)
        if cnt > best_bldg_cnt:
            best_bldg_cnt = cnt
            best_dense_a = (cx, cy, p_go, grid.get_static_path_xy(tuple(inst21.pad_coords_2326[k]), tuple(inst21.pad_coords_2326[id2idx[v_id]])), u, k, id2idx[v_id])

    cx_a, cy_a, p_go_a, p_bk_a, u_a, k_a, v_a = best_dense_a
    half_a = 650.0  # 1300m x 1300m square
    ax0, ax1, ay0, ay1 = cx_a - half_a, cx_a + half_a, cy_a - half_a, cy_a + half_a

    # For Panel (b), center 1:1 square (460m x 460m) directly on the VO trigger point
    ex0, ey0 = evs_b[0]["drone_xy"]
    half_b = 230.0
    bx0, bx1, by0, by1 = ex0 - half_b, ex0 + half_b, ey0 - half_b, ey0 + half_b

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.8), dpi=300)

    # --- Panel (a): Static obstacle avoidance on real vector buildings ---
    win_a = box(ax0 - 50, ay0 - 50, ax1 + 50, ay1 + 50)
    bld_a = bldgs.iloc[bldgs.sindex.query(win_a, predicate="intersects")]
    rd_a = roads.iloc[roads.sindex.query(win_a, predicate="intersects")]

    axes[0].set_facecolor("#fbfcfe")
    rd_a.plot(ax=axes[0], color="#c8cdd4", lw=0.9, zorder=1)
    bld_a.plot(ax=axes[0], facecolor="#c5d9ed", edgecolor="#7ea6cc", lw=0.35, zorder=2)

    # Highlight main truck road segments in view as solid black lines
    rd_a_main = rd_a[rd_a["highway"].isin(["trunk", "primary", "secondary"])] if "highway" in rd_a.columns else rd_a
    if len(rd_a_main) > 0:
        rd_a_main.plot(ax=axes[0], color="#1f1f1f", lw=1.6, zorder=3)

    axes[0].plot(p_go_a[:, 0], p_go_a[:, 1], "--", color="#e31a1c", lw=2.0, zorder=5)
    axes[0].plot(p_bk_a[:, 0], p_bk_a[:, 1], "--", color="#e31a1c", lw=2.0, zorder=5)

    # Plot any demand nodes falling inside window (a)
    pts_in_a = []
    for i in range(len(inst21.node_ids)):
        px, py = inst21.pad_coords_2326[i]
        if ax0 <= px <= ax1 and ay0 <= py <= ay1:
            pts_in_a.append((px, py))
    if pts_in_a:
        arr_a = np.array(pts_in_a)
        axes[0].scatter(arr_a[:, 0], arr_a[:, 1], c="#111111", s=48, zorder=7)

    axes[0].set_xlim(ax0, ax1)
    axes[0].set_ylim(ay0, ay1)
    axes[0].set_aspect("equal")
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    axes[0].set_xlabel("")
    axes[0].set_ylabel("")
    for sp_name in ("top", "right", "bottom", "left"):
        axes[0].spines[sp_name].set_linewidth(0.9)
        axes[0].spines[sp_name].set_color("#333333")
    draw_linear_scalebar(axes[0], ax0 + 70, ay0 + 65, 300.0, ("0", "0.15", "0.3 km"))
    axes[0].text(0.5, -0.055, "(a) 静态障碍物避障路径", transform=axes[0].transAxes, ha="center", va="top", fontsize=10.5)

    # --- Panel (b): Dynamic VO avoidance local zoom on real vector buildings ---
    win_b = box(bx0 - 50, by0 - 50, bx1 + 50, by1 + 50)
    bld_b = bldgs.iloc[bldgs.sindex.query(win_b, predicate="intersects")]
    rd_b = roads.iloc[roads.sindex.query(win_b, predicate="intersects")]

    axes[1].set_facecolor("#fbfcfe")
    if len(rd_b) > 0:
        rd_b.plot(ax=axes[1], color="#1f1f1f", lw=1.6, zorder=3)
    if len(bld_b) > 0:
        bld_b.plot(ax=axes[1], facecolor="#c5d9ed", edgecolor="#7ea6cc", lw=0.45, zorder=2)

    axes[1].plot(st_xy_b[:, 0], st_xy_b[:, 1], ":", color="#666666", lw=1.6, zorder=4)
    axes[1].plot(dy_xy_b[:, 0], dy_xy_b[:, 1], "--", color="#e31a1c", lw=2.2, zorder=6)

    for ob_ev in evs_b[0]["obstacles"]:
        ox, oy = ob_ev["xy"]
        if bx0 - 40 <= ox <= bx1 + 40 and by0 - 40 <= oy <= by1 + 40:
            axes[1].add_patch(
                mpatches.Circle((ox, oy), ob_ev["r"], edgecolor="#f28e2b", facecolor="#f28e2b", alpha=0.18, lw=2.2, zorder=7)
            )
            axes[1].add_patch(
                mpatches.Circle((ox, oy), ob_ev["r"], edgecolor="#f28e2b", facecolor="none", lw=2.2, zorder=8)
            )

    axes[1].set_xlim(bx0, bx1)
    axes[1].set_ylim(by0, by1)
    axes[1].set_aspect("equal")
    axes[1].set_xticks([])
    axes[1].set_yticks([])
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    for sp_name in ("top", "right", "bottom", "left"):
        axes[1].spines[sp_name].set_linewidth(0.9)
        axes[1].spines[sp_name].set_color("#333333")
    draw_linear_scalebar(axes[1], bx0 + 28, by0 + 26, 100.0, ("0", "0.05", "0.1 km"))
    axes[1].text(0.5, -0.055, "(b) 动态障碍物避障轨迹", transform=axes[1].transAxes, ha="center", va="top", fontsize=10.5)

    # Clean unified journal-style rounded legend box on both panels (matching original Fig. 7)
    leg_a = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#111111", markersize=6.5, label="需求点"),
        Line2D([0], [0], color="#1f1f1f", lw=1.8, label="卡车路径"),
        Line2D([0], [0], color="#e31a1c", lw=2.0, ls="--", label="无人机静态A*路径"),
        mpatches.Patch(facecolor="#c5d9ed", edgecolor="#7ea6cc", lw=0.6, label="建筑物"),
    ]
    leg_b = [
        Line2D([0], [0], color="#666666", lw=1.6, ls=":", label="原静态A*路径"),
        Line2D([0], [0], color="#e31a1c", lw=2.0, ls="--", label="VO动态重规划轨迹"),
        mpatches.Patch(facecolor="#c5d9ed", edgecolor="#7ea6cc", lw=0.6, label="建筑物"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#fde5cc", markeredgecolor="#f28e2b", markeredgewidth=1.8, markersize=8.0, label="动态障碍物"),
    ]
    axes[0].legend(handles=leg_a, loc="upper right", fontsize=8.2, frameon=True, facecolor="white", edgecolor="#333333", framealpha=0.94, borderpad=0.5)
    axes[1].legend(handles=leg_b, loc="upper right", fontsize=8.2, frameon=True, facecolor="white", edgecolor="#333333", framealpha=0.94, borderpad=0.5)

    plt.tight_layout(rect=[0.0, 0.04, 1.0, 1.0], w_pad=1.6)
    out_path = OUT_EXP3 / "exp3_fig7_avoidance_zoom.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved refined Fig 7 -> {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Figure 3: Clean Publication-Grade MNR Standard Map Dual Panel (Access + Urgency)
# ---------------------------------------------------------------------------
def build_fig3():
    import geopandas as gpd
    import matplotlib.patches as mpatches
    import pandas as pd
    import rasterio
    from matplotlib.lines import Line2D
    plt = _setup_plt()
    print("[INFO] Building refined Fig 3 (MNR GS(2019)4342 basemap + 500m grid)...", flush=True)
    mnr_tif = PROCESSED_DIR / "study_mnr_gs2019_4342_hk_2326.tif"
    grid = gpd.read_file(PROCESSED_DIR / "study_grid_500m.gpkg").to_crs(2326)
    dists = gpd.read_file(PROCESSED_DIR / "study_districts.gpkg").to_crs(2326)
    core = grid[grid["is_core_cell"] == 1].copy()

    # Exact extent covering all 7 districts cleanly
    xmin, ymin, xmax, ymax = dists.total_bounds
    pad_x = 1800.0
    pad_y = 1400.0
    ex0, ex1, ey0, ey1 = xmin - pad_x, xmax + pad_x, ymin - pad_y, ymax + pad_y

    from rasterio.windows import from_bounds
    with rasterio.open(mnr_tif) as src:
        win = from_bounds(ex0, ey0, ex1, ey1, src.transform).round_offsets().round_lengths()
        rgb = np.transpose(src.read([1, 2, 3], window=win), (1, 2, 0))
        wb = src.window_bounds(win)
        bnds = type("B", (), {"left": wb[0], "bottom": wb[1], "right": wb[2], "top": wb[3]})()

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.2), dpi=300)

    # Panel (a): Public hospital accessibility (6-class orange ramp, darker = faster access)
    bins_a = [-1.0, 0.03, 0.06, 0.09, 0.12, 0.16, 10.0]
    labels_a = ["≤ 0.03 h", "0.03 – 0.06 h", "0.06 – 0.09 h", "0.09 – 0.12 h", "0.12 – 0.16 h", "> 0.16 h"]
    colors_a = ["#d94801", "#f16913", "#fd8d3c", "#fdae6b", "#fdd0a2", "#fff5eb"]
    core["acc_cls"] = pd.cut(core["hosp_access_h"], bins=bins_a, labels=labels_a)

    axes[0].set_facecolor("#ffffff")
    axes[0].imshow(rgb, extent=[bnds.left, bnds.right, bnds.bottom, bnds.top], origin="upper", alpha=0.22, zorder=1)
    for lbl, col in zip(labels_a, colors_a):
        sub = core[core["acc_cls"] == lbl]
        if len(sub) > 0:
            sub.plot(ax=axes[0], facecolor=col, edgecolor="#7a7a7a", lw=0.22, alpha=0.92, zorder=3)
    dists.boundary.plot(ax=axes[0], color="#333333", lw=0.75, zorder=5)

    # Panel (b): 4-tier urgency distribution (pink -> deep red, Chinese tier labels)
    tier_order = ["常规紧迫", "中度紧迫", "高度紧迫", "极度紧迫"]
    tier_colors = ["#fcd5ce", "#f4978e", "#e5383b", "#a4161a"]
    axes[1].set_facecolor("#ffffff")
    axes[1].imshow(rgb, extent=[bnds.left, bnds.right, bnds.bottom, bnds.top], origin="upper", alpha=0.22, zorder=1)
    for tier, col in zip(tier_order, tier_colors):
        sub = core[core["urgency_tier"] == tier]
        if len(sub) > 0:
            sub.plot(ax=axes[1], facecolor=col, edgecolor="#7a7a7a", lw=0.22, alpha=0.93, zorder=3)
    dists.boundary.plot(ax=axes[1], color="#333333", lw=0.75, zorder=5)

    # Formatting both map panels cleanly
    for ax, sub_title in zip(axes, ["(a) 公立医院可达性分析结果", "(b) 应急医疗物资需求紧迫性等级"]):
        ax.set_xlim(ex0, ex1)
        ax.set_ylim(ey0, ey1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        for sp_name in ("top", "right", "bottom", "left"):
            ax.spines[sp_name].set_linewidth(0.9)
            ax.spines[sp_name].set_color("#222222")
        draw_north_arrow(ax, x_frac=0.93, y_frac=0.91)
        draw_linear_scalebar(ax, ex0 + (ex1 - ex0) * 0.64, ey0 + (ey1 - ey0) * 0.055, 4000.0, ("0", "2", "4 km"))
        ax.text(0.5, -0.028, sub_title, transform=ax.transAxes, ha="center", va="top", fontsize=10.5)

    # Legends (bottom-left, clean white frame, no Band 1 (Gray))
    leg_a = [mpatches.Patch(facecolor=c, edgecolor="#666666", lw=0.4, label=l) for l, c in zip(labels_a, colors_a)]
    leg_a.append(Line2D([0], [0], color="#333333", lw=0.9, label="行政边界"))
    axes[0].legend(
        handles=leg_a,
        title="可达性时间 (h)",
        title_fontsize=8.5,
        fontsize=8.0,
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="#555555",
        framealpha=0.94,
    )

    leg_b = [mpatches.Patch(facecolor=c, edgecolor="#666666", lw=0.4, label=t) for t, c in zip(tier_order, tier_colors)]
    leg_b.append(Line2D([0], [0], color="#333333", lw=0.9, label="行政边界"))
    axes[1].legend(
        handles=leg_b,
        title="紧迫性等级",
        title_fontsize=8.5,
        fontsize=8.0,
        loc="lower left",
        frameon=True,
        facecolor="white",
        edgecolor="#555555",
        framealpha=0.94,
    )

    fig.text(
        0.5,
        0.012,
        "注：该图基于自然资源部标准地图服务网站（http://bzdt.ch.mnr.gov.cn/index.html）下载的审图号为 GS(2019)4342 号的标准地图制作，底图边界完全无修改；比例尺均为线划比例尺。",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#333333",
    )
    plt.tight_layout(rect=[0.0, 0.07, 1.0, 1.0], w_pad=1.2)
    out_path = BASE_DIR / "study_mnr_fig3_access_urgency.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved refined Fig 3 -> {out_path}", flush=True)


def main():
    t0 = time.perf_counter()
    targets = set(sys.argv[1:]) if len(sys.argv) > 1 else {"5", "6", "7", "3"}
    if "5" in targets:
        build_fig5()
    if "6" in targets:
        build_fig6()
    if "7" in targets:
        build_fig7()
    if "3" in targets:
        build_fig3()
    print(f"\nSelected refined figures ({sorted(targets)}) generated in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()

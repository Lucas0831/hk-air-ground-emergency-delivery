"""Replot Exp1, Exp2, and Exp3 n=21 route map with journal fonts (SimSun + Times New Roman, 300 DPI)
and export all publication figures to 300 DPI TIF (LZW) and JPG for《测绘科学》submission.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
sys.path.insert(0, str(BASE_DIR / "src"))

plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False


def replot_exp1():
    out_dir = BASE_DIR / "results" / "exp1_scip_validation"
    df_scip = pd.read_csv(out_dir / "scip_pareto_n6.csv")
    df_nsga = pd.read_csv(out_dir / "nsga2_pareto_n6.csv")
    scip_objs = df_scip[["f1_time_h", "f2_cost_hkd", "f3_urgency"]].to_numpy(dtype=np.float64)
    nsga_objs = df_nsga[["f1_time_h", "f2_cost_hkd", "f3_urgency"]].to_numpy(dtype=np.float64)

    fig = plt.figure(figsize=(14, 5.2), dpi=300)
    ax3d = fig.add_subplot(1, 3, 1, projection="3d")
    ax3d.scatter(scip_objs[:, 0], scip_objs[:, 1], scip_objs[:, 2], c="#d7191c", marker="^", s=70, label="SCIP 精确前沿", depthshade=False)
    ax3d.scatter(nsga_objs[:, 0], nsga_objs[:, 1], nsga_objs[:, 2], c="#2b83ba", marker="o", s=38, alpha=0.85, label="改进 NSGA-II", depthshade=False)
    ax3d.set_xlabel("配送时间 (h)")
    ax3d.set_ylabel("配送成本 (HKD)")
    ax3d.set_zlabel("总紧迫度")
    ax3d.set_title("(a) 三维帕累托前沿对比 (n=6)")
    ax3d.legend(loc="upper right", fontsize=8.5)

    ax1 = fig.add_subplot(1, 3, 2)
    ax1.scatter(scip_objs[:, 0], scip_objs[:, 1], c="#d7191c", marker="^", s=70, label="SCIP 精确前沿", zorder=4)
    ax1.scatter(nsga_objs[:, 0], nsga_objs[:, 1], c="#2b83ba", marker="o", s=38, alpha=0.85, label="改进 NSGA-II", zorder=3)
    ax1.set_xlabel("总配送时间 (h)")
    ax1.set_ylabel("总配送成本 (HKD)")
    ax1.set_title("(b) 时间–成本投影")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.5)

    ax2 = fig.add_subplot(1, 3, 3)
    ax2.scatter(scip_objs[:, 0], scip_objs[:, 2], c="#d7191c", marker="^", s=70, label="SCIP 精确前沿", zorder=4)
    ax2.scatter(nsga_objs[:, 0], nsga_objs[:, 2], c="#2b83ba", marker="o", s=38, alpha=0.85, label="改进 NSGA-II", zorder=3)
    ax2.set_xlabel("总配送时间 (h)")
    ax2.set_ylabel("总需求紧迫度")
    ax2.set_title("(c) 时间–紧迫度投影")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.5)

    fig.suptitle("香港 2020 场景 (n=6) SCIP 精确前沿与改进 NSGA-II 收敛性验证", fontsize=12, fontweight="bold")
    plt.subplots_adjust(left=0.04, right=0.98, bottom=0.12, top=0.88, wspace=0.30)
    out_path = out_dir / "exp1_scip_vs_nsga2_n6.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Replot Exp1 -> {out_path}")


def replot_exp2():
    out_dir = BASE_DIR / "results" / "exp2_ablation_and_moea"
    df_tab4 = pd.read_csv(out_dir / "exp2_ablation_table4.csv")
    df_tab5 = pd.read_csv(out_dir / "exp2_comparison_table5.csv")
    scales = [7, 12, 18]
    ablation_algos = ["传统 NSGA-II", "传统+精英档案", "传统+定向变异", "改进 NSGA-II"]
    comp_algos = ["MOEA/D", "SPEA2", "改进 NSGA-II"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), dpi=300)
    x = np.arange(len(scales))

    def plot_bars(ax, df_t, algo_list, metric, ylabel, title, colors):
        width = 0.78 / len(algo_list)
        for idx, alg in enumerate(algo_list):
            sub = df_t[df_t["algorithm"] == alg]
            means = [float(sub[sub["scale"] == f"n={s}"][f"{metric}_mean"].iloc[0]) for s in scales]
            sds = [float(sub[sub["scale"] == f"n={s}"][f"{metric}_sd"].iloc[0]) for s in scales]
            offset = (idx - (len(algo_list) - 1) / 2.0) * width
            ax.bar(x + offset, means, width * 0.92, yerr=sds, capsize=3, label=alg, color=colors[idx], alpha=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"$n$={s}" for s in scales])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)

    c_abl = ["#999999", "#6baed6", "#fd8d3c", "#d7191c"]
    c_cmp = ["#7570b3", "#1b9e77", "#d7191c"]
    plot_bars(axes[0, 0], df_tab4, ablation_algos, "IGD", "IGD (越小越优)", "(a) 消融实验：IGD 对比", c_abl)
    plot_bars(axes[0, 1], df_tab4, ablation_algos, "HV", "归一化 HV (越大越优)", "(b) 消融实验：HV 对比", c_abl)
    plot_bars(axes[1, 0], df_tab5, comp_algos, "IGD", "IGD (越小越优)", "(c) 多目标算法对比：IGD", c_cmp)
    plot_bars(axes[1, 1], df_tab5, comp_algos, "HV", "归一化 HV (越大越优)", "(d) 多目标算法对比：HV", c_cmp)

    fig.suptitle("香港 2020 场景 (n=7, 12, 18，各 25 次) 改进 NSGA-II 消融与多目标对比结果", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_path = out_dir / "exp2_ablation_and_moea_plots.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Replot Exp2 -> {out_path}")


def replot_exp3_route_map():
    import rasterio
    from air_ground.data_loader import PROCESSED_DIR, load_instance
    from air_ground.model_core import Chromosome, evaluate_solution
    from air_ground.nsga2_improved import NSGA2Config, run_nsga2
    from air_ground.vo_avoidance import StaticObstacleGrid

    out_dir = BASE_DIR / "results" / "exp3_collaborative_and_vo"
    inst21 = load_instance(21)
    grid = StaticObstacleGrid(PROCESSED_DIR / "study_obstacle_5m.tif")
    # Run one fast deterministic seed to get the n=21 collaborative route (matches exp3 seed 2020)
    front = run_nsga2(inst21, NSGA2Config(use_archive=True, use_guided_mutation=True, allow_drone=True, seed=2020))
    ok = [ind for ind in front if ind.eval_res and ind.eval_res.hard_tw_violations == 0] or front
    best = min(ok, key=lambda ind: ind.objs[0] + 0.05 * ind.objs[2])
    ev21 = evaluate_solution(best.chrom, inst21, allow_drone=True)

    import matplotlib.patheffects as pe
    mnr_tif = PROCESSED_DIR / "study_mnr_gs2019_4342_hk_2326.tif"
    fig_m, ax_m = plt.subplots(figsize=(10.5, 8.8), dpi=300)
    with rasterio.open(mnr_tif) as src:
        rgb = np.transpose(src.read([1, 2, 3]), (1, 2, 0))
        bnds = src.bounds
        ax_m.imshow(rgb, extent=[bnds.left, bnds.right, bnds.bottom, bnds.top], origin="upper", alpha=0.40)

    mx0, mx1, my0, my1 = 824500, 845500, 814500, 833500
    t_coords = np.array([inst21.coords_2326[nd] for nd in ev21.truck_route])
    truck_halo = [pe.Stroke(linewidth=4.8, foreground="white", alpha=0.88), pe.Normal()]
    drone_halo = [pe.Stroke(linewidth=3.8, foreground="white", alpha=0.80), pe.Normal()]
    ax_m.plot(
        t_coords[:, 0], t_coords[:, 1], "-", color="#0066FF", lw=3.0, alpha=0.98,
        path_effects=truck_halo, zorder=4, label=f"卡车干线路径 ({ev21.truck_dist_km:.1f} km)",
    )

    for idx_d, (u, k, v) in enumerate(ev21.drone_sorties):
        p_go = grid.get_static_path_xy(tuple(inst21.pad_coords_2326[u]), tuple(inst21.pad_coords_2326[k]))
        p_bk = grid.get_static_path_xy(tuple(inst21.pad_coords_2326[k]), tuple(inst21.pad_coords_2326[v]))
        lbl = f"无人机低空避障航线 ({len(ev21.drone_sorties)} 架次, {ev21.drone_dist_km:.1f} km)" if idx_d == 0 else None
        ax_m.plot(p_go[:, 0], p_go[:, 1], "--", color="#E31A1C", lw=2.4, alpha=0.98, path_effects=drone_halo, zorder=5, label=lbl)
        ax_m.plot(p_bk[:, 0], p_bk[:, 1], "--", color="#E31A1C", lw=2.4, alpha=0.98, path_effects=drone_halo, zorder=5)

    drone_set = {k for (_, k, _) in ev21.drone_sorties}
    truck_cust = [i for i in range(1, 22) if i not in drone_set]
    drone_cust = [i for i in range(1, 22) if i in drone_set]
    ax_m.scatter(inst21.coords_2326[truck_cust, 0], inst21.coords_2326[truck_cust, 1], c="#0066FF", edgecolors="white", linewidths=1.0, s=62, zorder=7, label="卡车服务需求点")
    ax_m.scatter(inst21.coords_2326[drone_cust, 0], inst21.coords_2326[drone_cust, 1], c="#E31A1C", edgecolors="white", linewidths=1.0, marker="^", s=74, zorder=8, label="无人机服务需求点")
    ax_m.scatter([inst21.coords_2326[0, 0]], [inst21.coords_2326[0, 1]], c="#ffbf00", edgecolors="#111111", marker="*", s=210, zorder=9, label="应急配送中心 (Depot)")
    for i in range(1, 22):
        ax_m.annotate(
            inst21.node_ids[i],
            (inst21.coords_2326[i, 0] + 150, inst21.coords_2326[i, 1] + 120),
            fontsize=7.2, fontweight="bold", color="#222222",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.65, pad=0.3), zorder=10,
        )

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

    # Linear scale bar (4 km) & North arrow
    import matplotlib.patches as mpatches
    x0, y0, total_m = mx0 + 900, my0 + 900, 4000.0
    h = (my1 - my0) * 0.013
    ax_m.add_patch(mpatches.Rectangle((x0, y0), total_m / 2, h, facecolor="#111111", edgecolor="#111111", lw=0.7, zorder=20))
    ax_m.add_patch(mpatches.Rectangle((x0 + total_m / 2, y0), total_m / 2, h, facecolor="#ffffff", edgecolor="#111111", lw=0.7, zorder=20))
    ax_m.text(x0, y0 + h * 1.4, "0", ha="center", va="bottom", fontsize=8, zorder=20)
    ax_m.text(x0 + total_m / 2, y0 + h * 1.4, "2", ha="center", va="bottom", fontsize=8, zorder=20)
    ax_m.text(x0 + total_m, y0 + h * 1.4, "4 km", ha="center", va="bottom", fontsize=8, zorder=20)
    ax_m.annotate("N", xy=(0.95, 0.95), xytext=(0.95, 0.87), xycoords="axes fraction", textcoords="axes fraction",
                  ha="center", va="center", fontsize=10, fontweight="bold",
                  arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#111111", mutation_scale=13), zorder=25)

    fig_m.text(
        0.5, 0.012,
        "注：该图基于自然资源部标准地图服务网站（http://bzdt.ch.mnr.gov.cn/index.html）下载的审图号为 GS(2019)4342 号的标准地图制作，底图边界完全无修改；比例尺采用线划比例尺。",
        ha="center", va="bottom", fontsize=8, color="#333333",
    )
    plt.tight_layout(rect=[0, 0.035, 1, 1])
    out_path = out_dir / "exp3_mnr_collaborative_routes_n21.png"
    fig_m.savefig(out_path, dpi=300)
    plt.close(fig_m)
    print(f"[OK] Replot Exp3 route map -> {out_path}")


def export_submission_formats():
    sub_dir = BASE_DIR / "results" / "submission_figures"
    sub_dir.mkdir(parents=True, exist_ok=True)
    sources = {
        "fig2_collaborative_mechanism": BASE_DIR / "results/figures/fig2_collaborative_mechanism.png",
        "fig3_access_urgency": BASE_DIR / "study_fig3_access_urgency_white.png",
        "fig_exp1_scip_vs_nsga2_n6": BASE_DIR / "results/exp1_scip_validation/exp1_scip_vs_nsga2_n6.png",
        "fig_exp2_ablation_and_moea": BASE_DIR / "results/exp2_ablation_and_moea/exp2_ablation_and_moea_plots.png",
        "fig5_mode_comparison": BASE_DIR / "results/exp3_collaborative_and_vo/exp3_fig5_mode_comparison.png",
        "fig6_pareto_3d": BASE_DIR / "results/exp3_collaborative_and_vo/exp3_fig6_pareto_3d.png",
        "fig7_avoidance_zoom": BASE_DIR / "results/exp3_collaborative_and_vo/exp3_fig7_avoidance_zoom.png",
        "fig8_vo_avoidance_mechanism": BASE_DIR / "results/figures/fig8_vo_avoidance_mechanism.png",
        "fig_routes_n21": BASE_DIR / "results/exp3_collaborative_and_vo/exp3_mnr_collaborative_routes_n21.png",
    }
    for name, src in sources.items():
        if not src.exists():
            print(f"[WARN] Missing {src}")
            continue
        with Image.open(src) as im:
            rgb = im.convert("RGB")
            tif_p = sub_dir / f"{name}.tif"
            jpg_p = sub_dir / f"{name}.jpg"
            rgb.save(tif_p, format="TIFF", compression="tiff_lzw", dpi=(300, 300))
            rgb.save(jpg_p, format="JPEG", quality=95, subsampling=0, dpi=(300, 300))
            print(f"[OK] Exported {name}: {rgb.size} -> .tif & .jpg (300 DPI)")


if __name__ == "__main__":
    replot_exp1()
    replot_exp2()
    replot_exp3_route_map()
    if "--export" in sys.argv:
        export_submission_formats()

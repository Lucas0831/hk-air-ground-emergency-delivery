"""Data loader for Hong Kong 2020 7-district air-ground emergency delivery scenarios."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
PROCESSED_DIR = BASE_DIR / "data" / "processed"


@dataclass
class ProblemInstance:
    """Self-contained scenario instance for n demand nodes (plus DEPOT at index 0)."""

    n: int
    node_ids: List[str]  # ["DEPOT", "S01", ..., "S{n}"]
    district_names: List[str]
    urgency_u0: np.ndarray  # shape (n+1,), index 0 is 0.0
    urgency_tiers: List[str]
    tw_early_h: np.ndarray  # shape (n+1,)
    tw_late_h: np.ndarray  # shape (n+1,)
    tw_is_soft: np.ndarray  # shape (n+1,), 1=soft, 0=hard
    demand_w_kg: np.ndarray  # shape (n+1,), index 0 is 0.0
    is_heavy: np.ndarray  # shape (n+1,), bool (w_i > Q_drone)
    coords_2326: np.ndarray  # shape (n+1, 2)
    pad_coords_2326: np.ndarray  # shape (n+1, 2)

    # Matrices of shape (n+1, n+1)
    truck_time_h: np.ndarray
    truck_dist_km: np.ndarray
    drone_dist_km: np.ndarray  # static A* 5m-grid obstacle-avoidance distance
    drone_euclid_km: np.ndarray

    # Physical & economic parameters (HK 2020 HKD)
    w_d_kg: float
    B_Wh: float
    v_d_kmh: float
    g_ms2: float
    rho_kgm3: float
    zeta_m2: float
    n_rotors: int
    aero_factor: float  # sqrt(g^3 / (2 * rho * zeta * n)) in W / kg^(3/2)
    alpha_L_per_km: float
    beta_L_per_km_kg: float
    Q_drone_kg: float
    Q_trunk_kg: float

    y_t_hkd_per_L: float
    y_d_hkd_per_kWh: float
    y_t_prime_hkd_per_km: float
    y_d_prime_hkd_per_km: float
    lambda_soft_hkd_per_h: float
    M_hard_hkd: float
    E_TD_fixed_hkd: float

    # Dynamic urgency coefficients
    early_reward_slope: float
    early_reward_floor: float
    a1: float
    a2: float
    hard_urgency_penalty: float
    failure_threshold: float

    # Algorithm defaults
    algo_params: Dict

    def drone_sortie_energy_Wh(self, u: int, k: int, v: int, d_go_km: float | None = None, d_back_km: float | None = None) -> float:
        """Exact Eq. (6) aerodynamic energy consumption in Wh for sortie u -> k -> v."""
        if d_go_km is None:
            d_go_km = float(self.drone_dist_km[u, k])
        if d_back_km is None:
            d_back_km = float(self.drone_dist_km[k, v])
        w_k = float(self.demand_w_kg[k])
        p_go_W = ((self.w_d_kg + w_k) ** 1.5) * self.aero_factor
        p_back_W = (self.w_d_kg ** 1.5) * self.aero_factor
        return (p_go_W * d_go_km + p_back_W * d_back_km) / self.v_d_kmh

    def drone_sortie_cost_hkd(self, u: int, k: int, v: int, d_go_km: float | None = None, d_back_km: float | None = None) -> float:
        """Exact Eq. (6) drone electricity cost in HKD for sortie u -> k -> v."""
        e_wh = self.drone_sortie_energy_Wh(u, k, v, d_go_km=d_go_km, d_back_km=d_back_km)
        return (e_wh / 1000.0) * self.y_d_hkd_per_kWh

    def drone_sortie_feasible(self, u: int, k: int, v: int) -> bool:
        """Check single-sortie payload and full-battery feasibility."""
        if k == 0 or self.is_heavy[k]:
            return False
        return self.drone_sortie_energy_Wh(u, k, v) <= self.B_Wh + 1e-9


def load_instance(n: int, processed_dir: Path = PROCESSED_DIR) -> ProblemInstance:
    """Load the nested HK 2020 scenario instance for n demand points (S01..S{n})."""
    with open(processed_dir / "study_hk_2020_model_params.json", "r", encoding="utf-8") as f:
        params = json.load(f)
    with open(processed_dir / "study_demand_top21_2020.geojson", "r", encoding="utf-8") as f:
        demand_gj = json.load(f)
    with open(processed_dir / "study_truck_od_top21.json", "r", encoding="utf-8") as f:
        truck_od = json.load(f)
    with open(processed_dir / "study_drone_astar_od_top21.json", "r", encoding="utf-8") as f:
        drone_od = json.load(f)

    key = f"nodes_n{n}"
    if key in params["demand_sampling"]:
        target_cust_ids = params["demand_sampling"][key]
    else:
        target_cust_ids = [f"S{i:02d}" for i in range(1, n + 1)]
    assert len(target_cust_ids) == n

    feat_by_id = {feat["properties"]["node_id"]: feat["properties"] for feat in demand_gj["features"]}
    node_ids = ["DEPOT"] + list(target_cust_ids)
    m = n + 1

    district_names = [truck_od["nodes"]["DEPOT"]["district_name"]]
    urgency_u0 = np.zeros(m, dtype=np.float64)
    urgency_tiers = ["DEPOT"]
    tw_early_h = np.zeros(m, dtype=np.float64)
    tw_late_h = np.zeros(m, dtype=np.float64)
    tw_is_soft = np.ones(m, dtype=np.int64)
    demand_w_kg = np.zeros(m, dtype=np.float64)
    is_heavy = np.zeros(m, dtype=bool)
    coords_2326 = np.zeros((m, 2), dtype=np.float64)
    pad_coords_2326 = np.zeros((m, 2), dtype=np.float64)

    depot_info = truck_od["nodes"]["DEPOT"]
    coords_2326[0] = depot_info["graph_node_2326"]
    pad_coords_2326[0] = depot_info["pad_2326"]

    phys = params["physical_parameters"]
    econ = params["economic_parameters_hkd_2020"]
    rules_tw = params["scenario_rules_finalized"]["item2_time_window_and_urgency"]
    rules_drone = params["scenario_rules_finalized"]["item3_drone_payload_and_fixed_cost"]

    Q_drone = float(rules_drone["Q_drone_kg"])
    Q_trunk = float(rules_drone["Q_trunk_kg"])

    for idx, nid in enumerate(target_cust_ids, start=1):
        p = feat_by_id[nid]
        district_names.append(str(p["district_name"]))
        urgency_u0[idx] = float(p["urgency_u0"])
        urgency_tiers.append(str(p["urgency_tier"]))
        tw_early_h[idx] = float(p["tw_early_h"])
        tw_late_h[idx] = float(p["tw_late_h"])
        tw_is_soft[idx] = int(p["tw_is_soft"])
        demand_w_kg[idx] = float(p["demand_w_kg"])
        is_heavy[idx] = bool(demand_w_kg[idx] > Q_drone + 1e-9)
        coords_2326[idx] = [float(p["x_2326"]), float(p["y_2326"])]
        pad_coords_2326[idx] = [float(p["pad_x_2326"]), float(p["pad_y_2326"])]

    truck_time_h = np.zeros((m, m), dtype=np.float64)
    truck_dist_km = np.zeros((m, m), dtype=np.float64)
    drone_dist_km = np.zeros((m, m), dtype=np.float64)
    drone_euclid_km = np.zeros((m, m), dtype=np.float64)

    for i, u in enumerate(node_ids):
        for j, v in enumerate(node_ids):
            if i == j:
                continue
            truck_time_h[i, j] = float(truck_od["time_hours"][u][v])
            truck_dist_km[i, j] = float(truck_od["distance_km"][u][v])
            drone_dist_km[i, j] = float(drone_od["static_astar_distance_km"][u][v])
            drone_euclid_km[i, j] = float(drone_od["euclidean_distance_km"][u][v])

    g = float(phys["g_ms2"])
    rho = float(phys["rho_kgm3"])
    zeta = float(phys["zeta_m2"])
    n_rotors = int(phys["n_rotors"])
    aero_factor = math.sqrt((g ** 3) / (2.0 * rho * zeta * n_rotors))

    return ProblemInstance(
        n=n,
        node_ids=node_ids,
        district_names=district_names,
        urgency_u0=urgency_u0,
        urgency_tiers=urgency_tiers,
        tw_early_h=tw_early_h,
        tw_late_h=tw_late_h,
        tw_is_soft=tw_is_soft,
        demand_w_kg=demand_w_kg,
        is_heavy=is_heavy,
        coords_2326=coords_2326,
        pad_coords_2326=pad_coords_2326,
        truck_time_h=truck_time_h,
        truck_dist_km=truck_dist_km,
        drone_dist_km=drone_dist_km,
        drone_euclid_km=drone_euclid_km,
        w_d_kg=float(phys["w_d_kg"]),
        B_Wh=float(phys["B_Wh"]),
        v_d_kmh=float(phys["v_d_kmh"]),
        g_ms2=g,
        rho_kgm3=rho,
        zeta_m2=zeta,
        n_rotors=n_rotors,
        aero_factor=aero_factor,
        alpha_L_per_km=float(phys["alpha_L_per_km"]),
        beta_L_per_km_kg=float(phys["beta_L_per_km_kg"]),
        Q_drone_kg=Q_drone,
        Q_trunk_kg=Q_trunk,
        y_t_hkd_per_L=float(econ["y_t_HKD_per_L"]),
        y_d_hkd_per_kWh=float(econ["y_d_HKD_per_kWh"]),
        y_t_prime_hkd_per_km=float(econ["y_t_prime_HKD_per_km"]),
        y_d_prime_hkd_per_km=float(econ["y_d_prime_HKD_per_km"]),
        lambda_soft_hkd_per_h=float(econ["lambda_soft_penalty_HKD_per_h"]),
        M_hard_hkd=float(econ["M_hard_penalty_HKD"]),
        E_TD_fixed_hkd=float(econ["E_TD_fixed_cost_HKD"]),
        early_reward_slope=float(rules_tw["early_reward_slope"]),
        early_reward_floor=float(rules_tw["early_reward_floor"]),
        a1=float(rules_tw["a1"]),
        a2=float(rules_tw["a2"]),
        hard_urgency_penalty=float(rules_tw["hard_urgency_penalty"]),
        failure_threshold=float(rules_tw["failure_threshold"]),
        algo_params=params["algorithm_parameters"],
    )

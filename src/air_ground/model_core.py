"""Core air-ground collaborative delivery model: chromosome, repair, evaluation, and MOEA metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .data_loader import ProblemInstance


@dataclass
class Chromosome:
    """Three-list segment-based representation (Section 2.2, Fig. 2).

    Attributes:
        route: List of length n+2: [0, c_1, ..., c_n, 0], where 0 is DEPOT and 1..n are customers.
        boundaries: Binary list of length n+2, with boundaries[0] = boundaries[-1] = 1.
                    Consecutive 1s define a mission segment [p_a, p_b].
        drone_flags: Binary list of length n+2, aligned with `route`.
                     drone_flags[p] == 1 means route[p] is served by the drone.
    """

    route: List[int]
    boundaries: List[int]
    drone_flags: List[int]

    def copy(self) -> "Chromosome":
        return Chromosome(
            route=list(self.route),
            boundaries=list(self.boundaries),
            drone_flags=list(self.drone_flags),
        )


@dataclass
class EvaluationResult:
    """Detailed evaluation of an air-ground (or pure-truck) solution."""

    f1_time_h: float
    f2_cost_hkd: float
    f3_urgency: float
    feasible: bool
    hard_tw_violations: int
    soft_tw_violations: int
    truck_dist_km: float
    drone_dist_km: float
    truck_energy_cost_hkd: float
    drone_energy_cost_hkd: float
    tw_penalty_hkd: float
    operating_cost_hkd: float
    fixed_cost_hkd: float
    battery_swaps: int
    drone_sorties: List[Tuple[int, int, int]] = field(default_factory=list)
    truck_route: List[int] = field(default_factory=list)
    arrival_times_h: Dict[int, float] = field(default_factory=dict)

    @property
    def objectives(self) -> Tuple[float, float, float]:
        return (self.f1_time_h, self.f2_cost_hkd, self.f3_urgency)


def compute_node_urgency(inst: ProblemInstance, node_idx: int, t_arr: float) -> Tuple[float, float, bool, bool]:
    """Compute (urgency_i, tw_penalty_hkd_i, is_hard_viol, is_soft_viol) per Eq. (7), (8), (11)."""
    u0 = float(inst.urgency_u0[node_idx])
    t_e = float(inst.tw_early_h[node_idx])
    t_l = float(inst.tw_late_h[node_idx])
    is_soft = int(inst.tw_is_soft[node_idx]) == 1

    if t_arr < t_e:
        u_val = max(u0 - inst.early_reward_slope * (t_e - t_arr), inst.early_reward_floor)
        return u_val, 0.0, False, False
    if t_arr <= t_l:
        u_val = u0 + inst.a1 * (t_arr - t_e)
        return u_val, 0.0, False, False

    # Late arrival (t_arr > t_l)
    overtime = t_arr - t_l
    if is_soft:
        u_val = u0 + inst.a1 * (t_l - t_e) * math.exp(min(inst.a2 * overtime, 20.0))
        pen = inst.lambda_soft_hkd_per_h * overtime
        return u_val, pen, False, True
    else:
        return inst.hard_urgency_penalty, inst.M_hard_hkd, True, False


def repair_chromosome(
    chrom: Chromosome,
    inst: ProblemInstance,
    allow_drone: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Chromosome:
    """Repair chromosome to guarantee structural feasibility:
    1. route is [0, perm(1..n), 0]
    2. boundaries[0] = boundaries[-1] = 1
    3. boundary positions have drone_flags == 0
    4. heavy nodes (w_i > Q_drone) have drone_flags == 0
    5. at most 1 drone node per mission segment, and its sortie satisfies battery <= B_Wh
    """
    n = inst.n
    # Repair permutation
    seen = set()
    mid = []
    for node in chrom.route[1:-1]:
        if 1 <= node <= n and node not in seen:
            mid.append(node)
            seen.add(node)
    missing = [i for i in range(1, n + 1) if i not in seen]
    if missing:
        if rng is not None:
            rng.shuffle(missing)
        mid.extend(missing)
    route = [0] + mid + [0]

    boundaries = [int(b != 0) for b in chrom.boundaries[: n + 2]]
    if len(boundaries) < n + 2:
        boundaries.extend([0] * (n + 2 - len(boundaries)))
    boundaries[0] = 1
    boundaries[-1] = 1

    drone_flags = [int(d != 0) for d in chrom.drone_flags[: n + 2]]
    if len(drone_flags) < n + 2:
        drone_flags.extend([0] * (n + 2 - len(drone_flags)))
    drone_flags[0] = 0
    drone_flags[-1] = 0

    if not allow_drone:
        drone_flags = [0] * (n + 2)
        return Chromosome(route=route, boundaries=boundaries, drone_flags=drone_flags)

    # Enforce boundary nodes and heavy nodes cannot be drone-served
    for p in range(1, n + 1):
        if boundaries[p] == 1 or inst.is_heavy[route[p]]:
            drone_flags[p] = 0

    # Enforce at most one feasible drone node per segment
    b_pos = [p for p, b in enumerate(boundaries) if b == 1]
    for s_idx in range(len(b_pos) - 1):
        pa, pb = b_pos[s_idx], b_pos[s_idx + 1]
        u = route[pa]
        v = route[pb]
        drone_positions = [p for p in range(pa + 1, pb) if drone_flags[p] == 1]
        if not drone_positions:
            continue

        # Keep first feasible drone node (or random among candidates)
        chosen = None
        if len(drone_positions) > 1 and rng is not None:
            order = list(rng.permutation(drone_positions))
        else:
            order = drone_positions

        for p in order:
            k = route[p]
            if inst.drone_sortie_feasible(u, k, v):
                chosen = p
                break

        for p in drone_positions:
            drone_flags[p] = 1 if p == chosen else 0

    return Chromosome(route=route, boundaries=boundaries, drone_flags=drone_flags)


def evaluate_solution(
    chrom: Chromosome,
    inst: ProblemInstance,
    allow_drone: bool = True,
    dynamic_override: Optional[Dict[Tuple[int, int, int], Tuple[float, float, float, float]]] = None,
) -> EvaluationResult:
    """Evaluate a (repaired) Chromosome using the 3-objective collaborative delivery model Eq. (1)-(11).

    Args:
        chrom: Chromosome to evaluate.
        inst: ProblemInstance.
        allow_drone: Whether drone sorties are allowed (False => pure-truck mode).
        dynamic_override: Optional dict mapping sortie (u, k, v) ->
            (d_go_km, d_back_km, t_go_h, t_back_h) for VO dynamic obstacle avoidance.
    """
    route = chrom.route
    boundaries = chrom.boundaries
    drone_flags = chrom.drone_flags if allow_drone else [0] * len(route)
    n = inst.n

    # Total initial cargo weight on truck at depot
    total_cargo = float(np.sum(inst.demand_w_kg[1:]))
    if total_cargo > inst.Q_trunk_kg + 1e-9:
        return EvaluationResult(
            f1_time_h=1e6, f2_cost_hkd=1e6, f3_urgency=1e6, feasible=False,
            hard_tw_violations=n, soft_tw_violations=0,
            truck_dist_km=0.0, drone_dist_km=0.0,
            truck_energy_cost_hkd=0.0, drone_energy_cost_hkd=0.0,
            tw_penalty_hkd=0.0, operating_cost_hkd=0.0, fixed_cost_hkd=inst.E_TD_fixed_hkd,
            battery_swaps=0,
        )

    b_pos = [p for p, b in enumerate(boundaries) if b == 1]
    curr_time = 0.0
    curr_load = total_cargo
    battery_rem = inst.B_Wh
    battery_swaps = 0

    total_truck_dist = 0.0
    total_drone_dist = 0.0
    total_truck_energy_cost = 0.0
    total_drone_energy_cost = 0.0
    total_tw_penalty = 0.0
    total_urgency = 0.0
    hard_viols = 0
    soft_viols = 0

    truck_route = [0]
    drone_sorties: List[Tuple[int, int, int]] = []
    arrival_times: Dict[int, float] = {}

    for s_idx in range(len(b_pos) - 1):
        pa, pb = b_pos[s_idx], b_pos[s_idx + 1]
        u = route[pa]
        v = route[pb]

        drone_nodes = [route[p] for p in range(pa + 1, pb) if drone_flags[p] == 1]
        truck_mids = [route[p] for p in range(pa + 1, pb) if drone_flags[p] == 0]

        if len(drone_nodes) > 1:
            return EvaluationResult(
                f1_time_h=1e6, f2_cost_hkd=1e6, f3_urgency=1e6, feasible=False,
                hard_tw_violations=n, soft_tw_violations=0,
                truck_dist_km=0.0, drone_dist_km=0.0,
                truck_energy_cost_hkd=0.0, drone_energy_cost_hkd=0.0,
                tw_penalty_hkd=0.0, operating_cost_hkd=0.0, fixed_cost_hkd=inst.E_TD_fixed_hkd,
                battery_swaps=0,
            )

        seg_start_time = curr_time
        drone_arrival_at_v = seg_start_time

        # If collaborative segment (delta_s = 1)
        if len(drone_nodes) == 1:
            k = drone_nodes[0]
            w_k = float(inst.demand_w_kg[k])
            if w_k > inst.Q_drone_kg + 1e-9:
                return EvaluationResult(
                    f1_time_h=1e6, f2_cost_hkd=1e6, f3_urgency=1e6, feasible=False,
                    hard_tw_violations=n, soft_tw_violations=0,
                    truck_dist_km=0.0, drone_dist_km=0.0,
                    truck_energy_cost_hkd=0.0, drone_energy_cost_hkd=0.0,
                    tw_penalty_hkd=0.0, operating_cost_hkd=0.0, fixed_cost_hkd=inst.E_TD_fixed_hkd,
                    battery_swaps=0,
                )

            if dynamic_override is not None and (u, k, v) in dynamic_override:
                d_go, d_back, t_go, t_back = dynamic_override[(u, k, v)]
            else:
                d_go = float(inst.drone_dist_km[u, k])
                d_back = float(inst.drone_dist_km[k, v])
                t_go = d_go / inst.v_d_kmh
                t_back = d_back / inst.v_d_kmh

            sortie_wh = inst.drone_sortie_energy_Wh(u, k, v, d_go_km=d_go, d_back_km=d_back)
            if sortie_wh > inst.B_Wh + 1e-9:
                return EvaluationResult(
                    f1_time_h=1e6, f2_cost_hkd=1e6, f3_urgency=1e6, feasible=False,
                    hard_tw_violations=n, soft_tw_violations=0,
                    truck_dist_km=0.0, drone_dist_km=0.0,
                    truck_energy_cost_hkd=0.0, drone_energy_cost_hkd=0.0,
                    tw_penalty_hkd=0.0, operating_cost_hkd=0.0, fixed_cost_hkd=inst.E_TD_fixed_hkd,
                    battery_swaps=0,
                )

            # Cross-sortie battery tracking & auto-swap (Assumption 8)
            if battery_rem < sortie_wh - 1e-9:
                battery_swaps += 1
                battery_rem = inst.B_Wh
            battery_rem -= sortie_wh

            # Drone leaves truck at u carrying w_k
            curr_load -= w_k

            t_arr_k = seg_start_time + t_go
            arrival_times[k] = t_arr_k
            u_k, pen_k, hv_k, sv_k = compute_node_urgency(inst, k, t_arr_k)
            total_urgency += u_k
            total_tw_penalty += pen_k
            hard_viols += int(hv_k)
            soft_viols += int(sv_k)

            total_drone_dist += d_go + d_back
            total_drone_energy_cost += (sortie_wh / 1000.0) * inst.y_d_hkd_per_kWh
            drone_arrival_at_v = seg_start_time + t_go + t_back
            drone_sorties.append((u, k, v))

        # Truck travels u -> truck_mids -> v
        truck_seq = [u] + truck_mids + [v]
        t_truck = seg_start_time
        for idx_e in range(len(truck_seq) - 1):
            a_nd = truck_seq[idx_e]
            b_nd = truck_seq[idx_e + 1]
            if a_nd == b_nd:
                continue
            dt = float(inst.truck_time_h[a_nd, b_nd])
            dd = float(inst.truck_dist_km[a_nd, b_nd])
            t_truck += dt
            total_truck_dist += dd
            total_truck_energy_cost += (inst.alpha_L_per_km + inst.beta_L_per_km_kg * curr_load) * dd * inst.y_t_hkd_per_L
            truck_route.append(b_nd)

            if b_nd != 0:
                arrival_times[b_nd] = t_truck
                u_b, pen_b, hv_b, sv_b = compute_node_urgency(inst, b_nd, t_truck)
                total_urgency += u_b
                total_tw_penalty += pen_b
                hard_viols += int(hv_b)
                soft_viols += int(sv_b)
                curr_load -= float(inst.demand_w_kg[b_nd])

        # Synchronize at v (Eq. 1)
        if len(drone_nodes) == 1:
            curr_time = max(t_truck, drone_arrival_at_v)
        else:
            curr_time = t_truck

    operating_cost = inst.y_t_prime_hkd_per_km * total_truck_dist + inst.y_d_prime_hkd_per_km * total_drone_dist
    total_cost = total_truck_energy_cost + total_drone_energy_cost + total_tw_penalty + operating_cost + inst.E_TD_fixed_hkd

    return EvaluationResult(
        f1_time_h=curr_time,
        f2_cost_hkd=total_cost,
        f3_urgency=total_urgency,
        feasible=True,
        hard_tw_violations=hard_viols,
        soft_tw_violations=soft_viols,
        truck_dist_km=total_truck_dist,
        drone_dist_km=total_drone_dist,
        truck_energy_cost_hkd=total_truck_energy_cost,
        drone_energy_cost_hkd=total_drone_energy_cost,
        tw_penalty_hkd=total_tw_penalty,
        operating_cost_hkd=operating_cost,
        fixed_cost_hkd=inst.E_TD_fixed_hkd,
        battery_swaps=battery_swaps,
        drone_sorties=drone_sorties,
        truck_route=truck_route,
        arrival_times_h=arrival_times,
    )


# ---------------------------------------------------------------------------
# Multi-objective Pareto & Quality Metrics (IGD, GD, HV, SP)
# ---------------------------------------------------------------------------

def dominates(a: np.ndarray, b: np.ndarray, tol: float = 1e-9) -> bool:
    """Return True if minimization objective vector a Pareto-dominates b."""
    return bool(np.all(a <= b + tol) and np.any(a < b - tol))


def filter_nondominated(objs: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Return boolean mask of non-dominated unique points in objs (shape [M, K]), vectorized."""
    m = len(objs)
    if m == 0:
        return np.zeros(0, dtype=bool)
    # dom[j, i] is True iff j Pareto-dominates i
    le = np.all(objs[:, None, :] <= objs[None, :, :] + tol, axis=2)
    lt = np.any(objs[:, None, :] < objs[None, :, :] - tol, axis=2)
    dom = le & lt
    np.fill_diagonal(dom, False)
    keep = ~np.any(dom, axis=0)

    # Deduplicate identical non-dominated points (keep lowest index)
    if np.any(keep):
        eq = np.all(np.abs(objs[:, None, :] - objs[None, :, :]) <= tol, axis=2)
        tril_eq = np.tril(eq, k=-1)  # eq[i, j] with j < i
        dup_of_kept = np.any(tril_eq & keep[None, :], axis=1)
        keep = keep & ~dup_of_kept
    return keep


def fast_nondominated_sort(objs: np.ndarray) -> List[List[int]]:
    """Deb's fast non-dominated sorting for minimization, vectorized dominance matrix."""
    m = len(objs)
    if m == 0:
        return []
    le = np.all(objs[:, None, :] <= objs[None, :, :] + 1e-9, axis=2)
    lt = np.any(objs[:, None, :] < objs[None, :, :] - 1e-9, axis=2)
    dom = le & lt
    np.fill_diagonal(dom, False)

    n_dom = np.sum(dom, axis=0).astype(np.int64)
    # Build adjacency lists only for dominated pairs
    S: List[List[int]] = [np.flatnonzero(dom[p]).tolist() for p in range(m)]
    fronts: List[List[int]] = [np.flatnonzero(n_dom == 0).tolist()]

    i = 0
    while fronts[i]:
        next_front: List[int] = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)
        else:
            break
    return fronts


def crowding_distance(objs: np.ndarray, front: List[int]) -> np.ndarray:
    """Compute crowding distance for indices in `front`."""
    k = len(front)
    dist = np.zeros(k, dtype=np.float64)
    if k <= 2:
        dist[:] = np.inf
        return dist
    f_objs = objs[front]
    n_obj = f_objs.shape[1]
    for m in range(n_obj):
        order = np.argsort(f_objs[:, m])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = f_objs[order[-1], m] - f_objs[order[0], m]
        if span <= 1e-12:
            continue
        for j in range(1, k - 1):
            dist[order[j]] += (f_objs[order[j + 1], m] - f_objs[order[j - 1], m]) / span
    return dist


def compute_igd(approx: np.ndarray, ref: np.ndarray, normalize: bool = True) -> float:
    """Inverted Generational Distance (smaller is better)."""
    if len(approx) == 0 or len(ref) == 0:
        return float("inf")
    if normalize:
        mins = np.min(ref, axis=0)
        maxs = np.max(ref, axis=0)
        span = np.where(maxs - mins > 1e-12, maxs - mins, 1.0)
        a = (approx - mins) / span
        r = (ref - mins) / span
    else:
        a, r = approx, ref
    dists = np.linalg.norm(r[:, None, :] - a[None, :, :], axis=2)
    return float(np.mean(np.min(dists, axis=1)))


def compute_gd(approx: np.ndarray, ref: np.ndarray, normalize: bool = True) -> float:
    """Generational Distance (smaller is better)."""
    if len(approx) == 0 or len(ref) == 0:
        return float("inf")
    if normalize:
        mins = np.min(ref, axis=0)
        maxs = np.max(ref, axis=0)
        span = np.where(maxs - mins > 1e-12, maxs - mins, 1.0)
        a = (approx - mins) / span
        r = (ref - mins) / span
    else:
        a, r = approx, ref
    dists = np.linalg.norm(a[:, None, :] - r[None, :, :], axis=2)
    return float(np.mean(np.min(dists, axis=1)))


def compute_spacing(approx: np.ndarray, normalize: bool = True) -> float:
    """Spacing (SP) metric for Pareto front uniformity (smaller is better)."""
    if len(approx) <= 1:
        return 0.0
    if normalize:
        mins = np.min(approx, axis=0)
        maxs = np.max(approx, axis=0)
        span = np.where(maxs - mins > 1e-12, maxs - mins, 1.0)
        a = (approx - mins) / span
    else:
        a = approx
    # L1 distance to nearest neighbor
    dmat = np.sum(np.abs(a[:, None, :] - a[None, :, :]), axis=2)
    np.fill_diagonal(dmat, np.inf)
    d_min = np.min(dmat, axis=1)
    return float(np.std(d_min, ddof=0))


def compute_hv_3d(points: np.ndarray, ref_point: np.ndarray) -> float:
    """Exact 3D Hypervolume for minimization problems via sweep-line on z (3rd objective)."""
    if len(points) == 0:
        return 0.0
    # Filter points strictly inside reference point
    valid = points[np.all(points < ref_point, axis=1)]
    if len(valid) == 0:
        return 0.0
    valid = valid[filter_nondominated(valid)]
    # Sort ascending by z (axis 2)
    order = np.argsort(valid[:, 2])
    pts = valid[order]
    rz = float(ref_point[2])
    rx = float(ref_point[0])
    ry = float(ref_point[1])

    hv = 0.0
    # Active 2D non-dominated front in (x, y), maintained sorted by x ascending (y descending)
    active_xy: List[Tuple[float, float]] = []

    def area_2d(front_xy: List[Tuple[float, float]]) -> float:
        if not front_xy:
            return 0.0
        area = 0.0
        prev_y = ry
        for x, y in front_xy:
            if y < prev_y:
                area += (rx - x) * (prev_y - y)
                prev_y = y
        return area

    for idx in range(len(pts)):
        x, y, z = float(pts[idx, 0]), float(pts[idx, 1]), float(pts[idx, 2])
        # Insert (x, y) into 2D non-dominated set
        dominated = False
        for ax, ay in active_xy:
            if ax <= x + 1e-12 and ay <= y + 1e-12:
                dominated = True
                break
        if not dominated:
            active_xy = [(ax, ay) for (ax, ay) in active_xy if not (x <= ax + 1e-12 and y <= ay + 1e-12)]
            active_xy.append((x, y))
            active_xy.sort(key=lambda t: (t[0], t[1]))

        next_z = float(pts[idx + 1, 2]) if idx + 1 < len(pts) else rz
        dz = next_z - z
        if dz > 0:
            hv += dz * area_2d(active_xy)
    return float(hv)

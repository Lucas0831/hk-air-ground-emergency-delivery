"""Exact SCIP epsilon-constraint MILP/MINLP solver for small-scale Pareto front validation (Section 3.4.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from pyscipopt import Model, exp, quicksum

from .data_loader import ProblemInstance
from .model_core import Chromosome, EvaluationResult, evaluate_solution, filter_nondominated


@dataclass
class ExactSolution:
    chrom: Chromosome
    eval_res: EvaluationResult
    scip_objs: Tuple[float, float, float]
    status: str
    solve_time_s: float
    primary_obj: str


def _reconstruct_chromosome(
    inst: ProblemInstance,
    truck_arcs: List[Tuple[int, int]],
    sorties: List[Tuple[int, int, int]],
) -> Chromosome:
    """Convert SCIP truck arcs (0..n -> 1..n+1) and sorties (u, k, v) into exact 3-list Chromosome."""
    n = inst.n
    end_depot = n + 1

    nxt_map = {i: j for i, j in truck_arcs}
    truck_seq = [0]
    cur = 0
    while cur != end_depot:
        cur = nxt_map[cur]
        truck_seq.append(cur)

    # Map launch node u -> (k, v)
    sortie_by_u = {u: (k, v) for (u, k, v) in sorties}
    launch_nodes = {u for (u, _, _) in sorties}
    land_nodes = {v for (_, _, v) in sorties}

    route: List[int] = []
    boundaries: List[int] = []
    drone_flags: List[int] = []

    for idx, node in enumerate(truck_seq):
        canon_node = 0 if node == end_depot else node
        route.append(canon_node)
        is_bnd = 1 if (idx == 0 or idx == len(truck_seq) - 1 or node in launch_nodes or node in land_nodes) else 0
        boundaries.append(is_bnd)
        drone_flags.append(0)
        if node in sortie_by_u:
            k, _v = sortie_by_u[node]
            route.append(k)
            boundaries.append(0)
            drone_flags.append(1)

    return Chromosome(route=route, boundaries=boundaries, drone_flags=drone_flags)


def solve_single_objective_scip(
    inst: ProblemInstance,
    primary: str = "time",
    eps_time: Optional[float] = None,
    eps_cost: Optional[float] = None,
    eps_urgency: Optional[float] = None,
    time_limit_s: float = 30.0,
    allow_late: bool = False,
) -> Optional[ExactSolution]:
    """Solve single-objective exact Air-Ground Collaborative Routing model with SCIP.

    Args:
        inst: ProblemInstance (recommended n <= 7).
        primary: One of {"time", "cost", "urgency"}.
        eps_time, eps_cost, eps_urgency: Upper bounds for epsilon-constraint method.
        time_limit_s: SCIP time limit in seconds.
        allow_late: If False, enforces t_i <= T_li (pure MILP, blazing fast for n=6 where all
                    Pareto solutions are on-time). If True, allows soft/hard late arrivals.
    """
    n = inst.n
    end_d = n + 1
    custs = list(range(1, n + 1))
    nodes_from = list(range(0, n + 1))
    nodes_to = list(range(1, n + 2))

    def d_idx(i: int) -> int:
        return 0 if i == end_d else i

    model = Model(f"hk_air_ground_{primary}")
    model.hideOutput()
    model.setParam("limits/time", float(time_limit_s))
    model.setParam("limits/gap", 1e-6)

    # 1. Truck arcs x[i, j]
    x = {}
    for i in nodes_from:
        for j in nodes_to:
            if i == j or (i == 0 and j == end_d):
                continue
            x[i, j] = model.addVar(vtype="B", name=f"x_{i}_{j}")

    # Truck service indicator r_t[i]
    r_t = {i: model.addVar(vtype="B", name=f"rt_{i}") for i in custs}

    # 2. Feasible drone sorties y[u, k, v]
    y = {}
    sortie_energy_cost = {}
    sortie_dist = {}
    sortie_t_go = {}
    sortie_t_tot = {}
    for k in custs:
        if inst.is_heavy[k]:
            continue
        for u in nodes_from:
            if u == k:
                continue
            for v in nodes_to:
                if v == k or v == u:
                    continue
                uu, vv = d_idx(u), d_idx(v)
                if not inst.drone_sortie_feasible(uu, k, vv):
                    continue
                y[u, k, v] = model.addVar(vtype="B", name=f"y_{u}_{k}_{v}")
                d_go = float(inst.drone_dist_km[uu, k])
                d_bk = float(inst.drone_dist_km[k, vv])
                sortie_dist[u, k, v] = d_go + d_bk
                sortie_t_go[u, k, v] = d_go / inst.v_d_kmh
                sortie_t_tot[u, k, v] = (d_go + d_bk) / inst.v_d_kmh
                sortie_energy_cost[u, k, v] = inst.drone_sortie_cost_hkd(uu, k, vv)

    # 3. Single-drone in-air flow z[i, j] <= x[i, j] (guarantees strictly non-overlapping sorties)
    z = {k_arc: model.addVar(vtype="C", lb=0.0, ub=1.0, name=f"z_{k_arc[0]}_{k_arc[1]}") for k_arc in x}
    for k_arc in x:
        model.addCons(z[k_arc] <= x[k_arc])

    # 4. Dynamic truck load flow L[i, j] (for exact Eq. 5 fuel cost)
    W_tot = float(np.sum(inst.demand_w_kg[1:]))
    L = {k_arc: model.addVar(vtype="C", lb=0.0, ub=W_tot, name=f"L_{k_arc[0]}_{k_arc[1]}") for k_arc in x}
    for k_arc in x:
        model.addCons(L[k_arc] <= W_tot * x[k_arc])

    # 5. Visit order p[i] (MTZ subtour elimination + launch before rendezvous)
    p = {i: model.addVar(vtype="C", lb=0.0, ub=float(end_d), name=f"p_{i}") for i in range(end_d + 1)}
    model.addCons(p[0] == 0.0)
    model.addCons(p[end_d] == float(end_d))
    for (i, j), var in x.items():
        model.addCons(p[j] >= p[i] + 1.0 - float(end_d + 1) * (1.0 - var))
    for (u, k, v), var in y.items():
        model.addCons(p[v] >= p[u] + 1.0 - float(end_d + 1) * (1.0 - var))

    # 6. Flow conservation & customer coverage
    model.addCons(quicksum(x[0, j] for j in nodes_to if (0, j) in x) == 1)
    model.addCons(quicksum(x[i, end_d] for i in nodes_from if (i, end_d) in x) == 1)
    for i in custs:
        model.addCons(quicksum(x[i, j] for j in nodes_to if (i, j) in x) == r_t[i])
        model.addCons(quicksum(x[h, i] for h in nodes_from if (h, i) in x) == r_t[i])
        model.addCons(r_t[i] + quicksum(y[u, i, v] for (u, kk, v) in y if kk == i) == 1)

    # At most 1 launch from u, at most 1 landing at v, only at truck-visited nodes
    model.addCons(quicksum(y[0, k, v] for (u, k, v) in y if u == 0) <= 1)
    model.addCons(quicksum(y[u, k, end_d] for (u, k, v) in y if v == end_d) <= 1)
    for i in custs:
        model.addCons(quicksum(y[i, k, v] for (u, k, v) in y if u == i) <= r_t[i])
        model.addCons(quicksum(y[u, k, i] for (u, k, v) in y if v == i) <= r_t[i])

    # Drone in-air flow conservation
    model.addCons(
        quicksum(z[0, j] for j in nodes_to if (0, j) in z)
        == quicksum(y[0, k, v] for (u, k, v) in y if u == 0)
    )
    model.addCons(
        quicksum(z[i, end_d] for i in nodes_from if (i, end_d) in z)
        == quicksum(y[u, k, end_d] for (u, k, v) in y if v == end_d)
    )
    for i in custs:
        model.addCons(
            quicksum(z[i, j] for j in nodes_to if (i, j) in z)
            == quicksum(z[h, i] for h in nodes_from if (h, i) in z)
            - quicksum(y[u, k, i] for (u, k, v) in y if v == i)
            + quicksum(y[i, k, v] for (u, k, v) in y if u == i)
        )

    # Dynamic truck load flow conservation (Eq. 5)
    model.addCons(
        quicksum(L[0, j] for j in nodes_to if (0, j) in L)
        == W_tot - quicksum(float(inst.demand_w_kg[k]) * y[0, k, v] for (u, k, v) in y if u == 0)
    )
    model.addCons(quicksum(L[i, end_d] for i in nodes_from if (i, end_d) in L) == 0.0)
    for i in custs:
        model.addCons(
            quicksum(L[i, j] for j in nodes_to if (i, j) in L)
            == quicksum(L[h, i] for h in nodes_from if (h, i) in L)
            - float(inst.demand_w_kg[i]) * r_t[i]
            - quicksum(float(inst.demand_w_kg[k]) * y[i, k, v] for (u, k, v) in y if u == i)
        )

    # 7. Timing variables: truck arrival a[i], truck departure d[i], customer delivery t_arr[i]
    M_T = 2.5 if not allow_late else 5.0
    a = {i: model.addVar(vtype="C", lb=0.0, ub=M_T, name=f"a_{i}") for i in range(end_d + 1)}
    d = {i: model.addVar(vtype="C", lb=0.0, ub=M_T, name=f"d_{i}") for i in range(end_d + 1)}
    t_arr = {i: model.addVar(vtype="C", lb=0.0, ub=M_T, name=f"tarr_{i}") for i in custs}

    model.addCons(a[0] == 0.0)
    model.addCons(d[0] == 0.0)
    for i in range(1, end_d + 1):
        model.addCons(d[i] >= a[i])

    for (i, j), var in x.items():
        tt = float(inst.truck_time_h[d_idx(i), d_idx(j)])
        model.addCons(a[j] >= d[i] + tt - M_T * (1.0 - var))

    for (u, k, v), var in y.items():
        model.addCons(d[v] >= d[u] + sortie_t_tot[u, k, v] - M_T * (1.0 - var))
        model.addCons(t_arr[k] >= d[u] + sortie_t_go[u, k, v] - M_T * (1.0 - var))

    for i in custs:
        model.addCons(t_arr[i] >= a[i] - M_T * (1.0 - r_t[i]))

    # 8. Urgency u_var[i] and TW penalty pi_var[i] (Eq. 7, 8, 11)
    u_var = {i: model.addVar(vtype="C", lb=inst.early_reward_floor, ub=1000.0, name=f"u_{i}") for i in custs}
    pi_var = {i: model.addVar(vtype="C", lb=0.0, ub=inst.M_hard_hkd + 1000.0, name=f"pi_{i}") for i in custs}

    for i in custs:
        u0 = float(inst.urgency_u0[i])
        te = float(inst.tw_early_h[i])
        tl = float(inst.tw_late_h[i])
        # Convex envelope on [0, tl]:
        model.addCons(u_var[i] >= inst.early_reward_floor)
        model.addCons(u_var[i] >= u0 - inst.early_reward_slope * (te - t_arr[i]))
        model.addCons(u_var[i] >= u0 + inst.a1 * (t_arr[i] - te))
        if not allow_late:
            model.addCons(t_arr[i] <= tl)
            model.addCons(pi_var[i] == 0.0)
        else:
            is_late = model.addVar(vtype="B", name=f"late_{i}")
            ov = model.addVar(vtype="C", lb=0.0, ub=M_T, name=f"ov_{i}")
            model.addCons(ov >= t_arr[i] - tl)
            model.addCons(t_arr[i] - tl <= M_T * is_late)
            if int(inst.tw_is_soft[i]) == 1:
                model.addCons(pi_var[i] >= inst.lambda_soft_hkd_per_h * ov)
                model.addCons(u_var[i] >= u0 + inst.a1 * (tl - te) * exp(inst.a2 * ov))
            else:
                model.addCons(pi_var[i] >= inst.M_hard_hkd * is_late)
                model.addCons(u_var[i] >= inst.hard_urgency_penalty * is_late)

    # 9. Three Objectives
    f1_expr = d[end_d]
    truck_energy_expr = quicksum(
        (inst.alpha_L_per_km * x[i, j] + inst.beta_L_per_km_kg * L[i, j])
        * float(inst.truck_dist_km[d_idx(i), d_idx(j)])
        * inst.y_t_hkd_per_L
        for (i, j) in x
    )
    drone_energy_expr = quicksum(sortie_energy_cost[k3] * y[k3] for k3 in y)
    oper_expr = (
        quicksum(inst.y_t_prime_hkd_per_km * float(inst.truck_dist_km[d_idx(i), d_idx(j)]) * x[i, j] for (i, j) in x)
        + quicksum(inst.y_d_prime_hkd_per_km * sortie_dist[k3] * y[k3] for k3 in y)
    )
    f2_expr = truck_energy_expr + drone_energy_expr + quicksum(pi_var[i] for i in custs) + oper_expr + inst.E_TD_fixed_hkd
    f3_expr = quicksum(u_var[i] for i in custs)

    f1_var = model.addVar(vtype="C", lb=0.0, name="f1_time")
    f2_var = model.addVar(vtype="C", lb=0.0, name="f2_cost")
    f3_var = model.addVar(vtype="C", lb=0.0, name="f3_urg")
    model.addCons(f1_var == f1_expr)
    model.addCons(f2_var == f2_expr)
    model.addCons(f3_var == f3_expr)

    if eps_time is not None:
        model.addCons(f1_var <= eps_time)
    if eps_cost is not None:
        model.addCons(f2_var <= eps_cost)
    if eps_urgency is not None:
        model.addCons(f3_var <= eps_urgency)

    # Small lexicographic tie-breaker (1e-5) to guarantee Pareto efficiency (no weakly dominated solutions)
    if primary == "time":
        model.setObjective(f1_var + 1e-6 * f2_var + 1e-5 * f3_var, "minimize")
    elif primary == "cost":
        model.setObjective(f2_var + 1e-4 * f1_var + 1e-4 * f3_var, "minimize")
    elif primary == "urgency":
        model.setObjective(f3_var + 1e-5 * f1_var + 1e-6 * f2_var, "minimize")
    else:
        raise ValueError(f"Unknown primary objective: {primary}")

    model.optimize()
    status = model.getStatus()
    if model.getNSols() == 0:
        return None

    sol = model.getBestSol()
    truck_arcs = [(i, j) for (i, j), var in x.items() if model.getSolVal(sol, var) > 0.5]
    sorties = [(u, k, v) for (u, k, v), var in y.items() if model.getSolVal(sol, var) > 0.5]

    chrom = _reconstruct_chromosome(inst, truck_arcs, sorties)
    ev = evaluate_solution(chrom, inst, allow_drone=True)
    scip_objs = (
        float(model.getSolVal(sol, f1_var)),
        float(model.getSolVal(sol, f2_var)),
        float(model.getSolVal(sol, f3_var)),
    )
    return ExactSolution(
        chrom=chrom,
        eval_res=ev,
        scip_objs=scip_objs,
        status=status,
        solve_time_s=float(model.getSolvingTime()),
        primary_obj=primary,
    )


def generate_exact_pareto_front_scip(
    inst: ProblemInstance,
    grid_steps: int = 5,
    time_limit_s: float = 30.0,
) -> List[ExactSolution]:
    """Generate reference Pareto front via 3-direction epsilon-constraint sweeps in SCIP (Section 3.4.1)."""
    # Step 1: Find extreme (anchor) points for each of the 3 objectives
    anchors: Dict[str, ExactSolution] = {}
    all_sols: List[ExactSolution] = []
    for prim in ("time", "cost", "urgency"):
        s = solve_single_objective_scip(inst, primary=prim, time_limit_s=time_limit_s)
        if s is not None:
            anchors[prim] = s
            all_sols.append(s)

    if len(anchors) < 3:
        return all_sols

    arr = np.array([s.eval_res.objectives for s in all_sols], dtype=np.float64)
    mins = arr.min(axis=0)
    maxs = arr.max(axis=0)

    t_grid = np.linspace(mins[0] + 1e-4, maxs[0], grid_steps)
    c_grid = np.linspace(mins[1] + 1e-3, maxs[1], grid_steps)
    u_grid = np.linspace(mins[2] + 1e-4, maxs[2], grid_steps)

    # Sweep 1: minimize time subject to (cost <= eps_c, urgency <= eps_u)
    total_sub = 3 * grid_steps * grid_steps
    done = 0
    for ec in c_grid:
        for eu in u_grid:
            s = solve_single_objective_scip(inst, primary="time", eps_cost=float(ec), eps_urgency=float(eu), time_limit_s=time_limit_s)
            if s is not None:
                all_sols.append(s)
            done += 1
    print(f"  SCIP sweep 1/3 (primary=time) done ({done}/{total_sub}), collected={len(all_sols)}", flush=True)

    # Sweep 2: minimize cost subject to (time <= eps_t, urgency <= eps_u)
    for et in t_grid:
        for eu in u_grid:
            s = solve_single_objective_scip(inst, primary="cost", eps_time=float(et), eps_urgency=float(eu), time_limit_s=time_limit_s)
            if s is not None:
                all_sols.append(s)
            done += 1
    print(f"  SCIP sweep 2/3 (primary=cost) done ({done}/{total_sub}), collected={len(all_sols)}", flush=True)

    # Sweep 3: minimize urgency subject to (time <= eps_t, cost <= eps_c)
    for et in t_grid:
        for ec in c_grid:
            s = solve_single_objective_scip(inst, primary="urgency", eps_time=float(et), eps_cost=float(ec), time_limit_s=time_limit_s)
            if s is not None:
                all_sols.append(s)
            done += 1
    print(f"  SCIP sweep 3/3 (primary=urgency) done ({done}/{total_sub}), collected={len(all_sols)}", flush=True)

    objs = np.array([s.eval_res.objectives for s in all_sols], dtype=np.float64)
    mask = filter_nondominated(objs, tol=1e-6)
    return [all_sols[i] for i in range(len(all_sols)) if mask[i]]

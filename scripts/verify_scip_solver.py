import json
from pathlib import Path

import pyscipopt
from pyscipopt import Model, exp, quicksum

BASE_DIR = Path(r"D:\workspace\GIS_HONGKONG")
OD_PATH = BASE_DIR / "data" / "processed" / "kowloon_truck_od_top20.json"
PARAMS_PATH = BASE_DIR / "data" / "processed" / "hk_2020_model_params.json"


def verify_minlp_support():
    """Verify SCIP supports nonlinear exponential terms (used in late-delivery urgency)."""
    m = Model("minlp_check")
    m.hideOutput()
    t = m.addVar("t", vtype="C", lb=0.0, ub=3.0)
    z = m.addVar("z", vtype="C", lb=0.0)
    m.addCons(z >= exp(1.5 * (t - 1.5)))
    m.addCons(t >= 1.7)
    m.setObjective(z + 0.1 * t, "minimize")
    m.optimize()
    assert m.getStatus() == "optimal"
    return round(m.getObjVal(), 6)


def verify_epsilon_constraint_kowloon():
    """Solve a small n=5 Kowloon truck-routing subproblem via SCIP epsilon-constraint."""
    with open(OD_PATH, encoding="utf-8") as f:
        od = json.load(f)
    with open(PARAMS_PATH, encoding="utf-8") as f:
        params = json.load(f)

    nodes = ["DEPOT", "D01", "D02", "D03", "D04", "D05"]
    n = len(nodes)
    t_mat = [[od["time_hours"][u][v] for v in nodes] for u in nodes]
    d_mat = [[od["distance_km"][u][v] for v in nodes] for u in nodes]

    econ = params["economic_parameters_hkd_2020"]
    phys = params["physical_parameters"]
    alpha = phys["alpha_L_per_km"]
    y_t = econ["y_t_HKD_per_L"]
    y_tp = econ["y_t_prime_HKD_per_km"]
    # Unit HKD cost per km (base fuel + operating)
    c_per_km = alpha * y_t + y_tp

    def solve_subproblem(eps_cost=None):
        m = Model("kowloon_eps_test")
        m.hideOutput()
        x = {(i, j): m.addVar(f"x_{i}_{j}", vtype="B") for i in range(n) for j in range(n) if i != j}
        u = {i: m.addVar(f"u_{i}", vtype="C", lb=1, ub=n - 1) for i in range(1, n)}

        for i in range(n):
            m.addCons(quicksum(x[i, j] for j in range(n) if j != i) == 1)
            m.addCons(quicksum(x[j, i] for j in range(n) if j != i) == 1)
        for i in range(1, n):
            for j in range(1, n):
                if i != j:
                    m.addCons(u[i] - u[j] + (n - 1) * x[i, j] <= n - 2)

        total_time = quicksum(t_mat[i][j] * x[i, j] for i, j in x)
        total_cost = quicksum((c_per_km * d_mat[i][j]) * x[i, j] for i, j in x)
        if eps_cost is not None:
            m.addCons(total_cost <= eps_cost)
        m.setObjective(total_time, "minimize")
        m.optimize()
        if m.getStatus() != "optimal":
            return None
        tour_t = sum(t_mat[i][j] * round(m.getVal(x[i, j])) for i, j in x)
        tour_c = sum((c_per_km * d_mat[i][j]) * round(m.getVal(x[i, j])) for i, j in x)
        return round(tour_t, 6), round(tour_c, 4)

    base = solve_subproblem()
    assert base is not None
    # Sweep epsilon bounds slightly tighter than base cost to verify trade-off handling
    results = []
    for factor in [1.05, 1.00, 0.98, 0.95]:
        res = solve_subproblem(eps_cost=base[1] * factor)
        results.append((factor, res))
    return base, results


if __name__ == "__main__":
    m = Model("ver")
    print(f"PySCIPOpt: {pyscipopt.__version__}, SCIP: {m.version()}")
    minlp_obj = verify_minlp_support()
    print(f"MINLP exponential check optimal obj: {minlp_obj}")
    base, sweep = verify_epsilon_constraint_kowloon()
    print(f"Kowloon n=5 tour optimal (time_h, cost_HKD): {base}")
    print("Epsilon-constraint sweep (cost_factor -> result):", sweep)
    print("SCIP SOLVER VERIFIED!")

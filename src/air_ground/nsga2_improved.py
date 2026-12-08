"""Improved NSGA-II with Elite Archive Memory Backtracking (Eq. 13) and Guided Metropolis Mutation (Eq. 14)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .data_loader import ProblemInstance
from .model_core import (
    Chromosome,
    EvaluationResult,
    crowding_distance,
    evaluate_solution,
    fast_nondominated_sort,
    filter_nondominated,
    repair_chromosome,
)


@dataclass
class Individual:
    chrom: Chromosome
    eval_res: EvaluationResult
    rank: int = 0
    crowding: float = 0.0

    @property
    def objs(self) -> Tuple[float, float, float]:
        return self.eval_res.objectives


@dataclass
class NSGA2Config:
    pop_size: int = 200
    max_generations: int = 250
    crossover_prob: float = 0.7
    prob_swap_invert: float = 0.5
    prob_guided_mutation: float = 0.4
    prob_boundary_flip: float = 0.1
    archive_backtrack_prob: float = 0.1
    archive_max_size: int = 200
    init_temp: float = 1.0
    cooling_rate: float = 0.985
    use_archive: bool = True
    use_guided_mutation: bool = True
    allow_drone: bool = True
    seed: int = 42


def random_chromosome(inst: ProblemInstance, rng: np.random.Generator, allow_drone: bool = True) -> Chromosome:
    """Create a random structurally feasible chromosome."""
    n = inst.n
    perm = list(rng.permutation(np.arange(1, n + 1)).astype(int))
    route = [0] + perm + [0]
    boundaries = [1] + [int(rng.random() < 0.45) for _ in range(n)] + [1]
    if allow_drone:
        drone_flags = [0] + [int(rng.random() < 0.45) for _ in range(n)] + [0]
    else:
        drone_flags = [0] * (n + 2)
    return repair_chromosome(Chromosome(route, boundaries, drone_flags), inst, allow_drone=allow_drone, rng=rng)


def single_point_crossover(
    p1: Chromosome,
    p2: Chromosome,
    inst: ProblemInstance,
    rng: np.random.Generator,
    allow_drone: bool = True,
) -> Tuple[Chromosome, Chromosome]:
    """Single-point suffix-exchange crossover on route, boundaries, and drone_flags + repair."""
    n = inst.n
    if n <= 1:
        return p1.copy(), p2.copy()
    cut = int(rng.integers(1, n))  # cut in interior customer positions [1..n-1]

    c1_route = p1.route[: cut + 1] + p2.route[cut + 1 :]
    c1_bnd = p1.boundaries[: cut + 1] + p2.boundaries[cut + 1 :]
    c1_drn = p1.drone_flags[: cut + 1] + p2.drone_flags[cut + 1 :]

    c2_route = p2.route[: cut + 1] + p1.route[cut + 1 :]
    c2_bnd = p2.boundaries[: cut + 1] + p1.boundaries[cut + 1 :]
    c2_drn = p2.drone_flags[: cut + 1] + p1.drone_flags[cut + 1 :]

    c1 = repair_chromosome(Chromosome(c1_route, c1_bnd, c1_drn), inst, allow_drone=allow_drone, rng=rng)
    c2 = repair_chromosome(Chromosome(c2_route, c2_bnd, c2_drn), inst, allow_drone=allow_drone, rng=rng)
    return c1, c2


def mutate_swap_or_invert(
    chrom: Chromosome,
    inst: ProblemInstance,
    rng: np.random.Generator,
    allow_drone: bool = True,
) -> Chromosome:
    """Standard path swap or path inversion mutation."""
    c = chrom.copy()
    n = inst.n
    if n < 2:
        return c
    i, j = sorted(rng.choice(np.arange(1, n + 1), size=2, replace=False).tolist())
    if rng.random() < 0.5:
        # Swap
        c.route[i], c.route[j] = c.route[j], c.route[i]
        c.drone_flags[i], c.drone_flags[j] = c.drone_flags[j], c.drone_flags[i]
    else:
        # Invert segment [i..j]
        c.route[i : j + 1] = c.route[i : j + 1][::-1]
        c.drone_flags[i : j + 1] = c.drone_flags[i : j + 1][::-1]
    return repair_chromosome(c, inst, allow_drone=allow_drone, rng=rng)


def mutate_boundary_flip(
    chrom: Chromosome,
    inst: ProblemInstance,
    rng: np.random.Generator,
    allow_drone: bool = True,
) -> Chromosome:
    """Randomly flip an operation boundary or drone assignment flag."""
    c = chrom.copy()
    n = inst.n
    if n < 1:
        return c
    p = int(rng.integers(1, n + 1))
    if not allow_drone:
        c.boundaries[p] = 1 - c.boundaries[p]
        return repair_chromosome(c, inst, allow_drone=False, rng=rng)

    if rng.random() < 0.5:
        c.boundaries[p] = 1 - c.boundaries[p]
        if c.boundaries[p] == 1:
            c.drone_flags[p] = 0
    else:
        if c.boundaries[p] == 0 and not inst.is_heavy[c.route[p]]:
            c.drone_flags[p] = 1 - c.drone_flags[p]
        else:
            # Make p an interior node and try assigning to drone
            c.boundaries[p] = 0
            if not inst.is_heavy[c.route[p]]:
                c.drone_flags[p] = 1
    return repair_chromosome(c, inst, allow_drone=allow_drone, rng=rng)


def mutate_guided_metropolis(
    chrom: Chromosome,
    cur_eval: EvaluationResult,
    inst: ProblemInstance,
    rng: np.random.Generator,
    temperature: float,
    allow_drone: bool = True,
) -> Tuple[Chromosome, EvaluationResult]:
    """Guided multi-dimensional cost-benefit mutation with Metropolis acceptance (Eq. 14).

    Proposes a targeted neighborhood move (drone/truck role switch, boundary shift, or
    urgent-node promotion) and evaluates normalized composite cost-benefit delta xi.
    Accepts with probability 1 if xi > 0, else exp(xi / temperature).
    """
    n = inst.n
    cand = chrom.copy()
    move_type = rng.random()

    if allow_drone and move_type < 0.55:
        # Targeted task reassignment: pick a light node and toggle drone/truck or refine segment boundary
        light_positions = [p for p in range(1, n + 1) if not inst.is_heavy[cand.route[p]]]
        if light_positions:
            p = int(rng.choice(light_positions))
            if cand.drone_flags[p] == 0:
                # Assign p to drone: ensure p is not a boundary, and adjacent boundaries exist
                cand.boundaries[p] = 0
                if p - 1 >= 1:
                    cand.boundaries[p - 1] = 1
                    cand.drone_flags[p - 1] = 0
                if p + 1 <= n:
                    cand.boundaries[p + 1] = 1
                    cand.drone_flags[p + 1] = 0
                cand.drone_flags[p] = 1
            else:
                # Reassign p back to truck
                cand.drone_flags[p] = 0
                if rng.random() < 0.5:
                    cand.boundaries[p] = 1
    elif move_type < 0.80 and n >= 2:
        # Promote a high-urgency or late node earlier in the route
        arr = cur_eval.arrival_times_h
        scores = []
        for p in range(1, n + 1):
            nd = cand.route[p]
            t_arr = arr.get(nd, 1.0)
            score = float(inst.urgency_u0[nd]) * (1.0 + max(0.0, t_arr - float(inst.tw_early_h[nd])))
            if t_arr > float(inst.tw_late_h[nd]):
                score += 5.0
            scores.append(score)
        probs = np.array(scores, dtype=np.float64)
        probs /= probs.sum()
        p = int(rng.choice(np.arange(1, n + 1), p=probs))
        if p > 1:
            target = int(rng.integers(1, p))
            node = cand.route.pop(p)
            dflag = cand.drone_flags.pop(p)
            bflag = cand.boundaries.pop(p)
            cand.route.insert(target, node)
            cand.drone_flags.insert(target, dflag)
            cand.boundaries.insert(target, bflag)
    else:
        # Local 2-opt segment reversal
        if n >= 2:
            i, j = sorted(rng.choice(np.arange(1, n + 1), size=2, replace=False).tolist())
            cand.route[i : j + 1] = cand.route[i : j + 1][::-1]
            cand.drone_flags[i : j + 1] = cand.drone_flags[i : j + 1][::-1]

    cand = repair_chromosome(cand, inst, allow_drone=allow_drone, rng=rng)
    cand_eval = evaluate_solution(cand, inst, allow_drone=allow_drone)

    # Normalized multi-dimensional cost-benefit delta xi > 0 means improvement
    w_t, w_c, w_u = rng.dirichlet([1.0, 1.0, 1.0])
    d_t = (cur_eval.f1_time_h - cand_eval.f1_time_h) / max(cur_eval.f1_time_h, 1e-6)
    d_c = (cur_eval.f2_cost_hkd - cand_eval.f2_cost_hkd) / max(cur_eval.f2_cost_hkd, 1e-6)
    d_u = (cur_eval.f3_urgency - cand_eval.f3_urgency) / max(cur_eval.f3_urgency, 1e-6)
    xi = float(w_t * d_t + w_c * d_c + w_u * d_u)

    if xi > 0.0:
        return cand, cand_eval
    prob_accept = math.exp(max(xi / max(temperature, 1e-6), -50.0))
    if rng.random() < prob_accept:
        return cand, cand_eval
    return chrom, cur_eval


def assign_rank_and_crowding(pop: List[Individual]) -> None:
    objs = np.array([ind.objs for ind in pop], dtype=np.float64)
    fronts = fast_nondominated_sort(objs)
    for r, front in enumerate(fronts):
        cd = crowding_distance(objs, front)
        for idx, cd_val in zip(front, cd):
            pop[idx].rank = r
            pop[idx].crowding = float(cd_val)


def select_truncation(pool: List[Individual], target_size: int) -> List[Individual]:
    """NSGA-II truncation selection Select(pool, N) (Eq. 13)."""
    if not pool:
        return []
    objs = np.array([ind.objs for ind in pool], dtype=np.float64)
    fronts = fast_nondominated_sort(objs)
    selected: List[Individual] = []
    for r, front in enumerate(fronts):
        cd = crowding_distance(objs, front)
        for idx, cd_val in zip(front, cd):
            pool[idx].rank = r
            pool[idx].crowding = float(cd_val)
        if len(selected) + len(front) <= target_size:
            selected.extend(pool[idx] for idx in front)
        else:
            need = target_size - len(selected)
            order = np.argsort(-cd)
            selected.extend(pool[front[k]] for k in order[:need])
            break
    return selected


def update_archive(archive: List[Individual], candidates: List[Individual], max_size: int) -> List[Individual]:
    """Maintain non-dominated external elite archive Gamma_k."""
    combined = archive + candidates
    if not combined:
        return []
    objs = np.array([ind.objs for ind in combined], dtype=np.float64)
    mask = filter_nondominated(objs)
    nd = [combined[i] for i in range(len(combined)) if mask[i]]
    if len(nd) <= max_size:
        return nd
    nd_objs = np.array([ind.objs for ind in nd], dtype=np.float64)
    cd = crowding_distance(nd_objs, list(range(len(nd))))
    order = np.argsort(-cd)[:max_size]
    return [nd[i] for i in order]


def tournament_select(pop: List[Individual], rng: np.random.Generator) -> Individual:
    i, j = rng.integers(0, len(pop), size=2)
    a, b = pop[int(i)], pop[int(j)]
    if a.rank < b.rank:
        return a
    if b.rank < a.rank:
        return b
    return a if a.crowding >= b.crowding else b


def run_nsga2(inst: ProblemInstance, cfg: Optional[NSGA2Config] = None) -> List[Individual]:
    """Run Improved NSGA-II (or ablation variant) and return non-dominated Pareto front."""
    if cfg is None:
        cfg = NSGA2Config(
            pop_size=int(inst.algo_params.get("pop_size", 200)),
            max_generations=int(inst.algo_params.get("max_generations", 250)),
            crossover_prob=float(inst.algo_params.get("crossover_prob", 0.7)),
        )

    rng = np.random.default_rng(cfg.seed)

    # Initialize population
    pop: List[Individual] = []
    for _ in range(cfg.pop_size):
        ch = random_chromosome(inst, rng, allow_drone=cfg.allow_drone)
        ev = evaluate_solution(ch, inst, allow_drone=cfg.allow_drone)
        pop.append(Individual(ch, ev))

    assign_rank_and_crowding(pop)
    archive: List[Individual] = update_archive([], pop, cfg.archive_max_size) if cfg.use_archive else []

    temp = cfg.init_temp
    for _gen in range(cfg.max_generations):
        offspring: List[Individual] = []
        while len(offspring) < cfg.pop_size:
            p1 = tournament_select(pop, rng)
            p2 = tournament_select(pop, rng)

            if rng.random() < cfg.crossover_prob:
                c1_ch, c2_ch = single_point_crossover(p1.chrom, p2.chrom, inst, rng, allow_drone=cfg.allow_drone)
            else:
                c1_ch, c2_ch = p1.chrom.copy(), p2.chrom.copy()

            for ch in (c1_ch, c2_ch):
                r_mut = rng.random()
                if cfg.use_guided_mutation:
                    if r_mut < cfg.prob_swap_invert:
                        ch = mutate_swap_or_invert(ch, inst, rng, allow_drone=cfg.allow_drone)
                        ev = evaluate_solution(ch, inst, allow_drone=cfg.allow_drone)
                    elif r_mut < cfg.prob_swap_invert + cfg.prob_guided_mutation:
                        ev0 = evaluate_solution(ch, inst, allow_drone=cfg.allow_drone)
                        ch, ev = mutate_guided_metropolis(ch, ev0, inst, rng, temp, allow_drone=cfg.allow_drone)
                    else:
                        ch = mutate_boundary_flip(ch, inst, rng, allow_drone=cfg.allow_drone)
                        ev = evaluate_solution(ch, inst, allow_drone=cfg.allow_drone)
                else:
                    # Traditional NSGA-II: only swap/invert + boundary flip
                    if r_mut < 0.85:
                        ch = mutate_swap_or_invert(ch, inst, rng, allow_drone=cfg.allow_drone)
                    else:
                        ch = mutate_boundary_flip(ch, inst, rng, allow_drone=cfg.allow_drone)
                    ev = evaluate_solution(ch, inst, allow_drone=cfg.allow_drone)

                offspring.append(Individual(ch, ev))
                if len(offspring) >= cfg.pop_size:
                    break

        # 10% archive backtracking injection into offspring (Section 3.3)
        if cfg.use_archive and archive and cfg.archive_backtrack_prob > 0:
            n_inject = max(1, int(round(cfg.pop_size * cfg.archive_backtrack_prob)))
            for _ in range(min(n_inject, len(offspring))):
                idx_rep = int(rng.integers(0, len(offspring)))
                arch_ind = archive[int(rng.integers(0, len(archive)))]
                offspring[idx_rep] = Individual(arch_ind.chrom.copy(), arch_ind.eval_res)

        if cfg.use_archive:
            archive = update_archive(archive, offspring, cfg.archive_max_size)
            # Eq. (13): Omega_{k+1} = Select(Omega_k U Offspring U Gamma_k, N)
            pop = select_truncation(pop + offspring + archive, cfg.pop_size)
        else:
            pop = select_truncation(pop + offspring, cfg.pop_size)

        temp *= cfg.cooling_rate

    final_pool = archive if (cfg.use_archive and archive) else pop
    objs = np.array([ind.objs for ind in final_pool], dtype=np.float64)
    mask = filter_nondominated(objs)
    return [final_pool[i] for i in range(len(final_pool)) if mask[i]]

"""MOEA/D and SPEA2 multi-objective baselines sharing the exact same encoding and genetic operators (Section 3.4.3)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .data_loader import ProblemInstance
from .model_core import (
    Chromosome,
    EvaluationResult,
    evaluate_solution,
    filter_nondominated,
)
from .nsga2_improved import (
    Individual,
    mutate_boundary_flip,
    mutate_swap_or_invert,
    random_chromosome,
    single_point_crossover,
)


@dataclass
class BaselineConfig:
    pop_size: int = 200
    max_generations: int = 250
    crossover_prob: float = 0.7
    allow_drone: bool = True
    seed: int = 42
    # MOEA/D specific
    moead_T: int = 20
    moead_nr: int = 2
    moead_delta: float = 0.9


def _generate_simplex_weights_3d(n_target: int) -> np.ndarray:
    """Generate ~n_target uniform 3D simplex weight vectors (Das-Dennis lattice + interior fill)."""
    # H=18 gives C(20, 2) = 190 lattice points
    H = 18
    weights = []
    for i in range(H + 1):
        for j in range(H + 1 - i):
            k = H - i - j
            weights.append([i / H, j / H, k / H])
    arr = np.array(weights, dtype=np.float64)
    if len(arr) < n_target:
        # Add evenly spaced interior weights around the center
        need = n_target - len(arr)
        extra = []
        for idx in range(need):
            ang = 2.0 * math.pi * idx / max(need, 1)
            r = 0.15 + 0.15 * ((idx % 3) / 2.0)
            w1 = max(0.05, 1.0 / 3.0 + r * math.cos(ang))
            w2 = max(0.05, 1.0 / 3.0 + r * math.sin(ang))
            w3 = max(0.05, 1.0 - w1 - w2)
            s = w1 + w2 + w3
            extra.append([w1 / s, w2 / s, w3 / s])
        arr = np.vstack([arr, np.array(extra, dtype=np.float64)])
    elif len(arr) > n_target:
        arr = arr[:n_target]
    # Replace exact 0 with tiny epsilon to avoid weak Pareto degeneracy in Tchebycheff
    arr = np.maximum(arr, 1e-4)
    arr = arr / arr.sum(axis=1, keepdims=True)
    return arr


def _standard_mutate(chrom: Chromosome, inst: ProblemInstance, rng: np.random.Generator, allow_drone: bool) -> Chromosome:
    """Standard mutation operator shared by Traditional NSGA-II, MOEA/D, and SPEA2."""
    if rng.random() < 0.85:
        return mutate_swap_or_invert(chrom, inst, rng, allow_drone=allow_drone)
    return mutate_boundary_flip(chrom, inst, rng, allow_drone=allow_drone)


def run_moead(inst: ProblemInstance, cfg: Optional[BaselineConfig] = None) -> List[Individual]:
    """MOEA/D with normalized Tchebycheff decomposition (Section 3.4.3)."""
    if cfg is None:
        cfg = BaselineConfig()
    rng = np.random.default_rng(cfg.seed)
    N = cfg.pop_size
    T = min(cfg.moead_T, N)

    weights = _generate_simplex_weights_3d(N)
    # Precompute T nearest neighbors for each weight vector
    w_dist = np.linalg.norm(weights[:, None, :] - weights[None, :, :], axis=2)
    neighbors = np.argsort(w_dist, axis=1)[:, :T]

    # Initialize population
    pop: List[Individual] = []
    objs = np.zeros((N, 3), dtype=np.float64)
    for i in range(N):
        ch = random_chromosome(inst, rng, allow_drone=cfg.allow_drone)
        ev = evaluate_solution(ch, inst, allow_drone=cfg.allow_drone)
        pop.append(Individual(ch, ev))
        objs[i] = ev.objectives

    z_min = objs.min(axis=0).copy()
    z_max = objs.max(axis=0).copy()

    def tchebycheff(obj_vec: np.ndarray, w_vec: np.ndarray, z_lo: np.ndarray, span: np.ndarray) -> float:
        return float(np.max(w_vec * np.abs(obj_vec - z_lo) / span))

    for _gen in range(cfg.max_generations):
        z_max = objs.max(axis=0)
        span = np.where(z_max - z_min > 1e-9, z_max - z_min, 1.0)

        perm_idx = rng.permutation(N)
        for i in perm_idx:
            i = int(i)
            if rng.random() < cfg.moead_delta:
                pool = neighbors[i]
            else:
                pool = np.arange(N)
            p1_i, p2_i = rng.choice(pool, size=2, replace=False)
            p1, p2 = pop[int(p1_i)], pop[int(p2_i)]

            if rng.random() < cfg.crossover_prob:
                c1_ch, _ = single_point_crossover(p1.chrom, p2.chrom, inst, rng, allow_drone=cfg.allow_drone)
            else:
                c1_ch = p1.chrom.copy()
            c1_ch = _standard_mutate(c1_ch, inst, rng, allow_drone=cfg.allow_drone)
            ev = evaluate_solution(c1_ch, inst, allow_drone=cfg.allow_drone)
            y_obj = np.array(ev.objectives, dtype=np.float64)

            # Update ideal point
            z_min = np.minimum(z_min, y_obj)
            span = np.where(z_max - z_min > 1e-9, z_max - z_min, 1.0)

            # Update up to nr neighbors
            replaced = 0
            for nb in rng.permutation(pool):
                nb = int(nb)
                g_new = tchebycheff(y_obj, weights[nb], z_min, span)
                g_old = tchebycheff(objs[nb], weights[nb], z_min, span)
                if g_new < g_old - 1e-12:
                    pop[nb] = Individual(c1_ch, ev)
                    objs[nb] = y_obj
                    replaced += 1
                    if replaced >= cfg.moead_nr:
                        break

    mask = filter_nondominated(objs)
    return [pop[i] for i in range(N) if mask[i]]


def _spea2_fitness(objs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute SPEA2 total fitness F(i) = R(i) + D(i) and normalized pairwise distance matrix."""
    m = len(objs)
    le = np.all(objs[:, None, :] <= objs[None, :, :] + 1e-9, axis=2)
    lt = np.any(objs[:, None, :] < objs[None, :, :] - 1e-9, axis=2)
    dom = le & lt
    np.fill_diagonal(dom, False)

    # Strength S(i): number of solutions i dominates
    S = np.sum(dom, axis=1).astype(np.float64)
    # Raw fitness R(i): sum of S(j) for all j that dominate i
    R = dom.T.astype(np.float64) @ S

    # Normalized objective-space Euclidean distance
    mins = objs.min(axis=0)
    maxs = objs.max(axis=0)
    span = np.where(maxs - mins > 1e-12, maxs - mins, 1.0)
    norm_objs = (objs - mins) / span
    dmat = np.linalg.norm(norm_objs[:, None, :] - norm_objs[None, :, :], axis=2)
    np.fill_diagonal(dmat, np.inf)

    k = max(1, int(math.sqrt(m)))
    if k >= m:
        k = m - 1
    kth_dist = np.partition(dmat, k - 1, axis=1)[:, k - 1]
    D = 1.0 / (kth_dist + 2.0)
    return R + D, dmat


def _spea2_environmental_selection(pool: List[Individual], archive_size: int) -> Tuple[List[Individual], np.ndarray]:
    """SPEA2 environmental selection with exact nearest-neighbor truncation."""
    objs = np.array([ind.objs for ind in pool], dtype=np.float64)
    F, dmat = _spea2_fitness(objs)

    nd_idx = np.flatnonzero(F < 1.0)
    if len(nd_idx) == archive_size:
        return [pool[i] for i in nd_idx], F[nd_idx]

    if len(nd_idx) < archive_size:
        order = np.argsort(F)[:archive_size]
        return [pool[i] for i in order], F[order]

    # Truncation: iteratively remove the point in nd_idx with minimum distance to its nearest remaining neighbor
    active = list(nd_idx.tolist())
    sub_d = dmat[np.ix_(active, active)].copy()
    while len(active) > archive_size:
        min_d = np.min(sub_d, axis=1)
        rm_local = int(np.argmin(min_d))
        active.pop(rm_local)
        sub_d = np.delete(np.delete(sub_d, rm_local, axis=0), rm_local, axis=1)

    return [pool[i] for i in active], F[active]


def run_spea2(inst: ProblemInstance, cfg: Optional[BaselineConfig] = None) -> List[Individual]:
    """SPEA2 with strength fitness, k-NN density estimation, and truncation archive (Section 3.4.3)."""
    if cfg is None:
        cfg = BaselineConfig()
    rng = np.random.default_rng(cfg.seed)
    N = cfg.pop_size

    pop: List[Individual] = []
    for _ in range(N):
        ch = random_chromosome(inst, rng, allow_drone=cfg.allow_drone)
        ev = evaluate_solution(ch, inst, allow_drone=cfg.allow_drone)
        pop.append(Individual(ch, ev))

    archive: List[Individual] = []
    arch_F = np.zeros(0, dtype=np.float64)

    for _gen in range(cfg.max_generations):
        archive, arch_F = _spea2_environmental_selection(pop + archive, N)

        # Binary tournament selection on archive + crossover + standard mutation
        offspring: List[Individual] = []
        a_len = len(archive)
        while len(offspring) < N:
            i1, j1 = rng.integers(0, a_len, size=2)
            p1 = archive[int(i1)] if arch_F[int(i1)] <= arch_F[int(j1)] else archive[int(j1)]
            i2, j2 = rng.integers(0, a_len, size=2)
            p2 = archive[int(i2)] if arch_F[int(i2)] <= arch_F[int(j2)] else archive[int(j2)]

            if rng.random() < cfg.crossover_prob:
                c1_ch, c2_ch = single_point_crossover(p1.chrom, p2.chrom, inst, rng, allow_drone=cfg.allow_drone)
            else:
                c1_ch, c2_ch = p1.chrom.copy(), p2.chrom.copy()

            for ch in (c1_ch, c2_ch):
                ch = _standard_mutate(ch, inst, rng, allow_drone=cfg.allow_drone)
                ev = evaluate_solution(ch, inst, allow_drone=cfg.allow_drone)
                offspring.append(Individual(ch, ev))
                if len(offspring) >= N:
                    break
        pop = offspring

    final_archive, _ = _spea2_environmental_selection(pop + archive, N)
    objs = np.array([ind.objs for ind in final_archive], dtype=np.float64)
    mask = filter_nondominated(objs)
    return [final_archive[i] for i in range(len(final_archive)) if mask[i]]

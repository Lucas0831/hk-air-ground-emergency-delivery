"""Single-objective GA baselines (time / cost / urgency) matching Section 3.4.4(1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .data_loader import ProblemInstance
from .model_core import Chromosome, EvaluationResult, evaluate_solution
from .nsga2_improved import (
    Individual,
    mutate_boundary_flip,
    mutate_swap_or_invert,
    random_chromosome,
    single_point_crossover,
)


@dataclass
class SingleGAConfig:
    target: str = "time"  # "time", "cost", or "urgency"
    pop_size: int = 200
    max_generations: int = 250
    crossover_prob: float = 0.7
    allow_drone: bool = True
    seed: int = 42


def _obj_val(ev: EvaluationResult, target: str) -> float:
    if target == "time":
        return ev.f1_time_h
    if target == "cost":
        return ev.f2_cost_hkd
    if target == "urgency":
        return ev.f3_urgency
    raise ValueError(f"Unknown target: {target}")


def run_single_ga(inst: ProblemInstance, cfg: Optional[SingleGAConfig] = None) -> Individual:
    """Single-objective GA sharing encoding, crossover, and standard mutation (Section 3.4.4(1)).

    Differences from Improved NSGA-II (strictly per paper Page 12):
    - Single scalar fitness (time / cost / urgency)
    - Binary tournament selection
    - Elitism preserves only the current best solution
    - Standard mutation only (swap, invert, boundary flip — no multi-objective guided mutation)
    """
    if cfg is None:
        cfg = SingleGAConfig()
    rng = np.random.default_rng(cfg.seed)
    N = cfg.pop_size
    target = cfg.target

    pop = []
    fit = np.zeros(N, dtype=np.float64)
    for i in range(N):
        ch = random_chromosome(inst, rng, allow_drone=cfg.allow_drone)
        ev = evaluate_solution(ch, inst, allow_drone=cfg.allow_drone)
        pop.append(Individual(ch, ev))
        fit[i] = _obj_val(ev, target)

    best_idx = int(np.argmin(fit))
    best_ind = Individual(pop[best_idx].chrom.copy(), pop[best_idx].eval_res)
    best_val = float(fit[best_idx])

    for _gen in range(cfg.max_generations):
        next_pop = [Individual(best_ind.chrom.copy(), best_ind.eval_res)]
        next_fit = [best_val]

        while len(next_pop) < N:
            i1, j1 = rng.integers(0, N, size=2)
            p1 = pop[int(i1)] if fit[int(i1)] <= fit[int(j1)] else pop[int(j1)]
            i2, j2 = rng.integers(0, N, size=2)
            p2 = pop[int(i2)] if fit[int(i2)] <= fit[int(j2)] else pop[int(j2)]

            if rng.random() < cfg.crossover_prob:
                c1_ch, c2_ch = single_point_crossover(p1.chrom, p2.chrom, inst, rng, allow_drone=cfg.allow_drone)
            else:
                c1_ch, c2_ch = p1.chrom.copy(), p2.chrom.copy()

            for ch in (c1_ch, c2_ch):
                if rng.random() < 0.85:
                    ch = mutate_swap_or_invert(ch, inst, rng, allow_drone=cfg.allow_drone)
                else:
                    ch = mutate_boundary_flip(ch, inst, rng, allow_drone=cfg.allow_drone)
                ev = evaluate_solution(ch, inst, allow_drone=cfg.allow_drone)
                v = _obj_val(ev, target)
                next_pop.append(Individual(ch, ev))
                next_fit.append(v)
                if v < best_val:
                    best_val = v
                    best_ind = Individual(ch.copy(), ev)
                if len(next_pop) >= N:
                    break

        pop = next_pop
        fit = np.array(next_fit, dtype=np.float64)

    return best_ind

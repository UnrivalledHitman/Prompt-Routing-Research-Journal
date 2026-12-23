"""Systematic starting-distribution sensitivity analysis for policy P4.

Evaluates P4 across:
1. Mixtures between a uniform start and a sticky single-cell default (c8 or c7).
2. Exponential skew over cells ordered by mean energy.
3. Named behavioral archetypes (cheap-default, mid-tier, thinking-heavy, skewed-c8, sticky-c8).
4. Uniform Dirichlet simplex draws over starting distributions, computing quantiles and the
   share of populations where a one-shot router beats P4.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from arbiter.eval.labels import CELL_NAMES, LabelTable, cstar_cost
from arbiter.eval.policies import P1, TOP, Detection, Outcome, continuation, ladder_outcome, mixture
from arbiter.eval.routing import mean_cell_cost, summarise


def _evaluate_weights(
    outcomes_by_cell: Sequence[Outcome],
    best: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    """Evaluate a P4 mixture from precomputed per-start-cell outcomes."""
    mixed = mixture(outcomes_by_cell, weights)
    return summarise(mixed, best)


def _cell_outcomes(
    success: np.ndarray, cost: np.ndarray, detection: Detection
) -> list[Outcome]:
    """Compute the P4 continuation outcome from each of the eight starting cells."""
    return [ladder_outcome(success, cost, continuation(i, P1), detection) for i in range(len(CELL_NAMES))]


def energy_rank_order(cost: np.ndarray) -> np.ndarray:
    """Return cell indices ordered from cheapest to costliest by mean cost."""
    return np.argsort(mean_cell_cost(cost), kind="stable")


def mixture_weights(target_cell: int, alpha: float, n_cells: int = len(CELL_NAMES)) -> np.ndarray:
    """Return ``(1 - alpha) * uniform + alpha * e_{target_cell}``."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must lie in [0, 1], got {alpha}")
    w = np.full(n_cells, (1.0 - alpha) / n_cells, dtype=float)
    w[target_cell] += alpha
    return w


def skew_weights(order: Sequence[int], gamma: float) -> np.ndarray:
    """Return weights proportional to ``gamma**rank`` along ``order``."""
    if gamma <= 0.0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    ranks = np.empty(len(order), dtype=float)
    for rank, cell in enumerate(order):
        ranks[cell] = float(rank)
    raw = np.power(gamma, ranks)
    return raw / raw.sum()


def named_archetypes() -> dict[str, np.ndarray]:
    """Return seven named starting distributions over the eight grid cells."""
    u7 = 1.0 / 7.0
    skewed_c8 = np.array([0.5 * u7] * 7 + [0.5], dtype=float)
    # Match configs/analysis.yaml's exact 7-digit representation for exact parity checks.
    skewed_c8_cfg = np.array(
        [0.0714286, 0.0714286, 0.0714286, 0.0714286, 0.0714286, 0.0714286, 0.0714284, 0.5],
        dtype=float,
    )
    _ = skewed_c8  # keep exact config sum-to-1 vector
    default_c1 = np.array([0.8] + [0.2 * u7] * 7, dtype=float)
    default_c5 = np.array([0.5 * u7] * 4 + [0.5] + [0.5 * u7] * 3, dtype=float)
    default_c7 = np.array([0.5 * u7] * 6 + [0.5, 0.5 * u7], dtype=float)
    thinking_heavy = np.array([0.05, 0.20, 0.05, 0.20, 0.05, 0.20, 0.05, 0.20], dtype=float)
    sticky_c8 = np.array([0.0] * 7 + [1.0], dtype=float)
    uniform = np.full(len(CELL_NAMES), 1.0 / len(CELL_NAMES), dtype=float)
    return {
        "default_c1_drift20": default_c1,
        "default_c5_mid": default_c5,
        "default_c7_accurate": default_c7,
        "uniform": uniform,
        "thinking_heavy": thinking_heavy,
        "skewed_c8_50": skewed_c8_cfg,
        "sticky_c8": sticky_c8,
    }


def sweep_mixtures(
    table: LabelTable,
    units: Sequence[str],
    detections: Mapping[str, Detection],
    alphas: Sequence[float] | None = None,
    targets: Sequence[tuple[str, int]] = (("c8", TOP), ("c7", 6)),
    split_label: str = "all",
) -> pd.DataFrame:
    """Sweep ``w(alpha) = (1 - alpha) * uniform + alpha * e_target`` across units & detections."""
    if alphas is None:
        alphas = np.round(np.linspace(0.0, 1.0, 21), 4)
    rows: list[dict[str, float | str]] = []
    for unit in units:
        cost = table.costs[unit]
        best = cstar_cost(table.success, cost)
        mean_cstar = float(np.nanmean(best))
        for det_name, det in detections.items():
            cell_out = _cell_outcomes(table.success, cost, det)
            for target_name, target_idx in targets:
                for alpha in alphas:
                    w = mixture_weights(target_idx, float(alpha))
                    stats = _evaluate_weights(cell_out, best, w)
                    rows.append(
                        {
                            "split": split_label,
                            "unit": unit,
                            "detection": det_name,
                            "target": target_name,
                            "alpha": float(alpha),
                            "mean_cstar": mean_cstar,
                            "relative_tax": stats["tax"] / mean_cstar,
                            **stats,
                        }
                    )
    return pd.DataFrame(rows)


def sweep_skew(
    table: LabelTable,
    units: Sequence[str],
    detections: Mapping[str, Detection],
    gammas: Sequence[float] = (0.25, 0.4, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 4.0),
    split_label: str = "all",
) -> pd.DataFrame:
    """Sweep exponential skew ``w_c ~ gamma**rank(c)`` along mean-energy cell order."""
    rows: list[dict[str, float | str]] = []
    for unit in units:
        cost = table.costs[unit]
        best = cstar_cost(table.success, cost)
        mean_cstar = float(np.nanmean(best))
        order = energy_rank_order(cost)
        for det_name, det in detections.items():
            cell_out = _cell_outcomes(table.success, cost, det)
            for gamma in gammas:
                w = skew_weights(order, float(gamma))
                stats = _evaluate_weights(cell_out, best, w)
                rows.append(
                    {
                        "split": split_label,
                        "unit": unit,
                        "detection": det_name,
                        "gamma": float(gamma),
                        "think_mass": float(w[1] + w[3] + w[5] + w[7]),
                        "mean_cstar": mean_cstar,
                        "relative_tax": stats["tax"] / mean_cstar,
                        **stats,
                    }
                )
    return pd.DataFrame(rows)


def evaluate_archetypes(
    table: LabelTable,
    units: Sequence[str],
    detections: Mapping[str, Detection],
    split_label: str = "all",
) -> pd.DataFrame:
    """Evaluate the seven named behavioral starting-distribution archetypes."""
    archetypes = named_archetypes()
    rows: list[dict[str, float | str]] = []
    for unit in units:
        cost = table.costs[unit]
        best = cstar_cost(table.success, cost)
        mean_cstar = float(np.nanmean(best))
        for det_name, det in detections.items():
            cell_out = _cell_outcomes(table.success, cost, det)
            for name, w in archetypes.items():
                stats = _evaluate_weights(cell_out, best, w)
                rows.append(
                    {
                        "split": split_label,
                        "unit": unit,
                        "detection": det_name,
                        "archetype": name,
                        "think_mass": float(w[1] + w[3] + w[5] + w[7]),
                        "w_c8": float(w[7]),
                        "mean_cstar": mean_cstar,
                        "relative_tax": stats["tax"] / mean_cstar,
                        **stats,
                    }
                )
    return pd.DataFrame(rows)


def dirichlet_sweep(
    table: LabelTable,
    unit: str,
    detection: Detection,
    n_draws: int = 5000,
    seed: int = 20260911,
    router_cost_per_solved: float | None = None,
) -> dict[str, object]:
    """Sample starting distributions uniformly on the 8-cell simplex (Dirichlet(1,...,1))."""
    cost = table.costs[unit]
    best = cstar_cost(table.success, cost)
    servable = ~np.isnan(best)
    mean_cstar = float(np.nanmean(best))

    cell_out = _cell_outcomes(table.success, cost, detection)
    cell_cost = np.stack([o.cost for o in cell_out], axis=0)  # (8, n)
    cell_solved = np.stack([o.solved for o in cell_out], axis=0)  # (8, n)
    cell_tax = np.stack([o.tax(best) for o in cell_out], axis=0)[:, servable]  # (8, n_serv)

    mean_cost_per_cell = cell_cost.mean(axis=1)  # (8,)
    mean_solved_per_cell = cell_solved.mean(axis=1)  # (8,)
    mean_tax_per_cell = cell_tax.mean(axis=1)  # (8,)

    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(len(CELL_NAMES)), size=n_draws)  # (n_draws, 8)

    # Linearity of expectation makes 5,000 exact evaluations instantaneous.
    mean_costs = weights @ mean_cost_per_cell
    solved_rates = weights @ mean_solved_per_cell
    cost_per_solved = mean_costs / solved_rates
    taxes = weights @ mean_tax_per_cell
    rel_taxes = taxes / mean_cstar
    think_mass = weights[:, [1, 3, 5, 7]].sum(axis=1)

    pcts = [5, 25, 50, 75, 95]

    def _quantiles(arr: np.ndarray) -> dict[str, float]:
        vals = np.percentile(arr, pcts)
        return {f"p{p}": float(v) for p, v in zip(pcts, vals, strict=True)}

    result: dict[str, object] = {
        "unit": unit,
        "n_prompts": len(table),
        "n_draws": n_draws,
        "seed": seed,
        "mean_cstar": mean_cstar,
        "cost_per_solved_quantiles": _quantiles(cost_per_solved),
        "relative_tax_quantiles": _quantiles(rel_taxes),
        "solved_rate_quantiles": _quantiles(solved_rates),
        "think_mass_quantiles": _quantiles(think_mass),
    }
    if router_cost_per_solved is not None:
        beats = cost_per_solved > router_cost_per_solved
        result["router_cost_per_solved"] = float(router_cost_per_solved)
        result["share_router_beats_p4"] = float(beats.mean())
        result["min_think_mass_when_router_beats_p4"] = (
            float(think_mass[beats].min()) if beats.any() else None
        )
        result["max_think_mass_when_p4_beats_router"] = (
            float(think_mass[~beats].max()) if (~beats).any() else None
        )
    return result

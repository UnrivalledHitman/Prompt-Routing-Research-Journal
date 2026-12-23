"""Unit tests for P4 starting-distribution sensitivity analysis."""

import numpy as np

from arbiter.eval.labels import LabelTable
from arbiter.eval.p4_sensitivity import (
    dirichlet_sweep,
    evaluate_archetypes,
    mixture_weights,
    named_archetypes,
    skew_weights,
    sweep_mixtures,
    sweep_skew,
)
from arbiter.eval.policies import ORACLE


def _synthetic_table() -> LabelTable:
    import pandas as pd

    prompts = pd.DataFrame(
        {
            "prompt_id": ["p0", "p1", "p2", "p3"],
            "family": ["math", "math", "code", "mcq"],
            "source": ["gsm8k", "gsm8k", "humaneval", "mmlu"],
            "subset": ["main", "main", "main", "main"],
        }
    )
    success = np.array(
        [
            [True, True, True, True, True, True, True, True],
            [False, False, True, True, True, True, True, True],
            [False, False, False, False, True, True, True, True],
            [False, False, False, False, False, False, True, False],
        ],
        dtype=bool,
    )
    energy = np.tile(np.array([50.0, 400.0, 140.0, 900.0, 260.0, 1800.0, 360.0, 2800.0]), (4, 1))
    return LabelTable(
        prompts=prompts,
        success=success,
        costs={"energy_j": energy, "tokens": energy * 0.5, "latency_s": energy * 0.01},
        capped=np.zeros((4, 8), dtype=bool),
        contaminated=np.zeros((4, 8), dtype=bool),
    )


def test_weights_sum_to_one() -> None:
    for alpha in (0.0, 0.3, 1.0):
        w = mixture_weights(7, alpha)
        assert np.isclose(w.sum(), 1.0)
        assert (w >= 0).all()
    for gamma in (0.25, 1.0, 3.0):
        w = skew_weights([0, 2, 4, 6, 1, 3, 5, 7], gamma)
        assert np.isclose(w.sum(), 1.0)
        assert (w > 0).all()
    for name, w in named_archetypes().items():
        assert np.isclose(w.sum(), 1.0), name
        assert (w >= 0).all(), name


def test_sweeps_and_dirichlet_monotone() -> None:
    table = _synthetic_table()
    mix = sweep_mixtures(table, ("energy_j",), {"oracle": ORACLE}, alphas=(0.0, 0.5, 1.0), targets=(("c8", 7),))
    assert list(mix["alpha"]) == [0.0, 0.5, 1.0]
    # Moving weight toward expensive c8 must strictly increase cost_per_solved
    assert np.all(np.diff(mix["cost_per_solved"].to_numpy()) > 0)

    skew = sweep_skew(table, ("energy_j",), {"oracle": ORACLE}, gammas=(0.5, 1.0, 2.0))
    assert np.all(np.diff(skew["cost_per_solved"].to_numpy()) > 0)

    arch = evaluate_archetypes(table, ("energy_j",), {"oracle": ORACLE})
    assert len(arch) == len(named_archetypes())

    d = dirichlet_sweep(table, "energy_j", ORACLE, n_draws=200, seed=42, router_cost_per_solved=1000.0)
    assert 0.0 <= d["share_router_beats_p4"] <= 1.0
    q = d["cost_per_solved_quantiles"]
    assert q["p5"] <= q["p25"] <= q["p50"] <= q["p75"] <= q["p95"]

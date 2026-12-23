"""Unit tests for model-switching cost propagation."""

import numpy as np
import pandas as pd

from arbiter.eval.switching import (
    build_transition_matrices,
    policy_traces,
    propagate_permutations,
    realized_ladder,
    sequence_switch_stats,
)


def test_realized_ladder_and_zero_switch_p3() -> None:
    success = np.array(
        [
            [True, True, True, True, True, True, True, True],
            [False, False, True, True, True, True, True, True],
            [False, False, False, False, False, False, False, True],
        ],
        dtype=bool,
    )
    assert realized_ladder(success[0], (0, 2, 4, 6, 7)) == (0,)
    assert realized_ladder(success[1], (0, 2, 4, 6, 7)) == (0, 2)
    assert realized_ladder(success[2], (0, 2, 4, 6, 7)) == (0, 2, 4, 6, 7)

    p3 = policy_traces(success, "P3")
    assert all(tr == (7,) for tr in p3)

    e_sw = np.full((4, 4), 25.0)
    np.fill_diagonal(e_sw, 0.0)
    t_sw = np.full((4, 4), 1.5)
    np.fill_diagonal(t_sw, 0.0)

    s_p3 = propagate_permutations(p3, e_sw, t_sw, n_perms=20, seed=0)
    assert s_p3["total_switches_per_prompt"] == 0.0
    assert s_p3["total_switch_energy_j"] == 0.0
    assert s_p3["total_switch_latency_s"] == 0.0


def test_intra_and_inter_switch_counts() -> None:
    # Prompt 0: c1 (0.6b) -> c3 (1.7b) [1 intra]; Prompt 1: c3 (1.7b) [0 inter, 0 intra]
    traces = [(0, 2), (2,)]
    e_sw = np.arange(16, dtype=float).reshape(4, 4)
    np.fill_diagonal(e_sw, 0.0)
    t_sw = np.ones((4, 4), dtype=float)
    np.fill_diagonal(t_sw, 0.0)

    # Order [0, 1]: prompt 0 ends at 1.7b (cell 2), prompt 1 starts at 1.7b (cell 2) -> 0 inter, 1 intra
    st_01 = sequence_switch_stats(traces, [0, 1], e_sw, t_sw)
    assert st_01["intra_switches_per_prompt"] == 0.5
    assert st_01["inter_switches_per_prompt"] == 0.0
    assert st_01["intra_switch_energy_j"] == e_sw[0, 1] / 2.0

    # Order [1, 0]: prompt 1 ends at 1.7b, prompt 0 starts at 0.6b -> 1 inter (1->0) + 1 intra (0->1)
    st_10 = sequence_switch_stats(traces, [1, 0], e_sw, t_sw)
    assert st_10["intra_switches_per_prompt"] == 0.5
    assert st_10["inter_switches_per_prompt"] == 0.5
    assert st_10["total_switch_energy_j"] == (e_sw[1, 0] + e_sw[0, 1]) / 2.0


def test_build_transition_matrices() -> None:
    df = pd.DataFrame(
        [
            {"kind": "size_switch", "from_size": "0.6b", "to_size": "1.7b", "mean_dyn_j": 12.0, "mean_wall_s": 0.8},
            {"kind": "size_switch", "from_size": "8b", "to_size": "0.6b", "mean_dyn_j": 30.0, "mean_wall_s": 1.2},
        ]
    )
    e, t = build_transition_matrices(df)
    assert e[0, 1] == 12.0 and t[0, 1] == 0.8
    assert e[3, 0] == 30.0 and t[3, 0] == 1.2
    assert e[0, 0] == 0.0

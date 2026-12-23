"""Unit tests for the 8,192-token counterfactual label table merger."""

import numpy as np
import pandas as pd

from arbiter.eval.cap8192 import build_cap8192_table


def test_merge_cap_reruns_replaces_only_rerun_cells() -> None:
    grades = pd.DataFrame(
        [
            {
                "prompt_id": "p1",
                "family": "math",
                "source": "gsm8k",
                "subset": "main",
                "size": s,
                "tag": f"qwen3:{s}-q4_K_M",
                "mode": m,
                "sample": 0,
                "variant": "base",
                "done_reason": "length" if (s == "8b" and m == "think") else "stop",
                "eval_count": 4096 if (s == "8b" and m == "think") else 100,
                "prompt_eval_count": 50,
                "wall_s": 40.0 if (s == "8b" and m == "think") else 1.0,
                "contaminated": False,
                "correct": False if (s == "8b" and m == "think") else True,
            }
            for s in ("0.6b", "1.7b", "4b", "8b")
            for m in ("no_think", "think")
        ]
        + [
            {
                "prompt_id": "p1",
                "family": "math",
                "source": "gsm8k",
                "subset": "main",
                "size": "8b",
                "tag": "qwen3:8b-q4_K_M",
                "mode": "think",
                "sample": 0,
                "variant": "cap8192",
                "done_reason": "stop",
                "eval_count": 5200,
                "prompt_eval_count": 50,
                "wall_s": 90.0,
                "contaminated": False,
                "correct": True,
            }
        ]
    )
    energy = pd.DataFrame(
        [
            {
                "prompt_id": "p1",
                "tag": f"qwen3:{s}-q4_K_M",
                "mode": m,
                "sample": 0,
                "variant": "base",
                "wall_s": 40.0 if (s == "8b" and m == "think") else 1.0,
                "energy_dyn_j": 3000.0 if (s == "8b" and m == "think") else 80.0,
                "energy_board_j": 3200.0 if (s == "8b" and m == "think") else 90.0,
                "energy_dyn_token_j": 3000.0 if (s == "8b" and m == "think") else 80.0,
            }
            for s in ("0.6b", "1.7b", "4b", "8b")
            for m in ("no_think", "think")
        ]
        + [
            {
                "prompt_id": "p1",
                "tag": "qwen3:8b-q4_K_M",
                "mode": "think",
                "sample": 0,
                "variant": "cap8192",
                "wall_s": 90.0,
                "energy_dyn_j": 8600.0,
                "energy_board_j": 9000.0,
                "energy_dyn_token_j": 8600.0,
            }
        ]
    )

    table, counts = build_cap8192_table(grades, energy)
    assert counts["n_base_capped"] == 1
    assert counts["n_rerun_grades_merged"] == 1
    assert counts["n_rerun_energy_merged"] == 1
    assert bool(table.success[0, 7]) is True
    assert bool(table.capped[0, 7]) is False
    assert np.isclose(table.costs["energy_j"][0, 7], 8600.0)
    assert np.isclose(table.costs["tokens"][0, 7], 5250.0)

    # Calibrated counterfactual prices 5200 rerun tokens at base 3000 / 4096 J/token
    cal_table, _ = build_cap8192_table(grades, energy, calibrate_to_base=True)
    expected_cal = 5200.0 * (3000.0 / 4096.0)
    assert np.isclose(cal_table.costs["energy_j"][0, 7], expected_cal)

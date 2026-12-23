"""Propagate measured 4x4 model-switching costs across the 243-prompt test split.

Computes intra-query and inter-query switching energy and latency averaged over 500
random arrival permutations, plus amortisation scaling (0x, 0.25x, 0.5x, 1x, 2x) and
paired comparisons against P1 and P3.

Usage::

    python scripts/analyze_switching.py
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from arbiter.data.corpus import read_corpus  # noqa: E402
from arbiter.eval import analysis  # noqa: E402
from arbiter.eval.labels import build_label_table  # noqa: E402
from arbiter.eval.policies import ORACLE, select_cells  # noqa: E402
from arbiter.eval.routing import mean_cell_cost  # noqa: E402
from arbiter.eval.switching import (  # noqa: E402
    build_transition_matrices,
    policy_traces,
    propagate_permutations,
)
from arbiter.routers.classical import FeatureBoostRouter, TfidfRouter  # noqa: E402
from arbiter.routers.neural import EmbeddingRouter  # noqa: E402


def main() -> None:
    matrix_path = REPO_ROOT / "results/processed/switching_matrix.csv"
    if not matrix_path.exists():
        raise FileNotFoundError(f"{matrix_path} missing; run scripts/run_switching_benchmark.py first")

    matrix_df = pd.read_csv(matrix_path)
    e_sw, t_sw = build_transition_matrices(matrix_df)

    cfg = yaml.safe_load((REPO_ROOT / "configs/analysis.yaml").read_text(encoding="utf-8"))
    grades = pd.read_csv(REPO_ROOT / "results/processed/grades_labelling.csv")
    energy = pd.read_csv(REPO_ROOT / "results/processed/energy_labelling.csv")
    splits = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/splits.csv")
    routers_test = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/routers_test.csv")
    baselines_test = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/baselines_test.csv")

    table_all = build_label_table(grades, energy, **cfg["token_prices"]["primary"])
    gradable = table_all.prompts["prompt_id"].isin(splits["prompt_id"]).to_numpy()
    table_all = table_all.take(gradable)
    items = {item.prompt_id: item.text for item in read_corpus(REPO_ROOT / cfg["corpus"])}

    parts = {}
    for name in ("train", "val", "test"):
        sub = table_all.take((splits["split"] == name).to_numpy())
        parts[name] = analysis.Split(sub, [items[p] for p in sub.prompts["prompt_id"]])

    test_tab = parts["test"].table
    rcfg = cfg["routers"]
    c_grid = tuple({"c": c} for c in rcfg["tfidf_c_grid"])
    ncfg = rcfg["neural"]
    specs = {
        "R1a-tfidf-lr": analysis.RouterSpec("R1a-tfidf-lr", "R1", TfidfRouter, c_grid),
        "R1a-tfidf-lr-cs": analysis.RouterSpec("R1a-tfidf-lr-cs", "R1", TfidfRouter, c_grid, cost_sensitive=True),
        "R1b-features-lightgbm": analysis.RouterSpec(
            "R1b-features-lightgbm", "R1", partial(FeatureBoostRouter, backend="lightgbm")
        ),
        "R1b-features-xgboost": analysis.RouterSpec(
            "R1b-features-xgboost", "R1", partial(FeatureBoostRouter, backend="xgboost")
        ),
        "R1c-minilm-lr-cs": analysis.RouterSpec(
            "R1c-minilm-lr-cs", "R1", partial(EmbeddingRouter, **ncfg["embedding"]), c_grid, cost_sensitive=True
        ),
    }
    taus = tuple(
        float(x)
        for x in np.round(
            np.arange(rcfg["taus"]["start"], rcfg["taus"]["stop"] + 1e-9, rcfg["taus"]["step"]), 6
        )
    )
    settings = analysis.RouterSettings(
        units=("energy_j",),
        label_unit="energy_j",
        taus=taus,
        seeds=(0,),
        detections={"oracle": ORACLE},
        recoveries=("top", "climb"),
        objective=rcfg["selection_objective"],
        cpu_power_w=rcfg["cpu_power_w"],
    )
    mean_cost = mean_cell_cost(parts["train"].table.costs["energy_j"])

    candidates: list[tuple[str, str, list[tuple[int, ...]], float, float, float, float]] = []
    for base_pol in ("P1", "P2", "P3"):
        row_e = baselines_test[
            (baselines_test["unit"] == "energy_j")
            & (baselines_test["detection"] == "oracle")
            & (baselines_test["policy"] == base_pol)
        ].iloc[0]
        row_t = baselines_test[
            (baselines_test["unit"] == "latency_s")
            & (baselines_test["detection"] == "oracle")
            & (baselines_test["policy"] == base_pol)
        ].iloc[0]
        candidates.append(
            (
                base_pol,
                "manual",
                policy_traces(test_tab.success, base_pol),
                float(row_e["solved_rate"]),
                float(row_e["mean_cost"]),
                float(row_t["mean_cost"]),
                0.0,
            )
        )

    for r_name, spec in specs.items():
        params, _ = analysis.select_params(spec, parts["train"], parts["val"], settings)
        router = analysis.fit_router(spec, params, 0, parts["train"], "energy_j")
        p_test = router.predict_proba(parts["test"].texts)
        for rec in ("top", "climb"):
            row_e = routers_test[
                (routers_test["router"] == r_name)
                & (routers_test["unit"] == "energy_j")
                & (routers_test["recovery"] == rec)
                & (routers_test["detection"] == "oracle")
                & (routers_test["seed"] == 0)
            ].iloc[0]
            row_t = routers_test[
                (routers_test["router"] == r_name)
                & (routers_test["unit"] == "latency_s")
                & (routers_test["recovery"] == rec)
                & (routers_test["detection"] == "oracle")
                & (routers_test["seed"] == 0)
            ].iloc[0]
            routed = select_cells(p_test, mean_cost, float(row_e["tau"]))
            candidates.append(
                (
                    f"{r_name} ({rec})",
                    rec,
                    policy_traces(test_tab.success, "routed", routed=routed, recovery=rec),
                    float(row_e["solved_rate"]),
                    float(row_e["net_mean_cost"]),
                    float(row_t["net_mean_cost"]),
                    float(row_e["router_cost"]),
                )
            )

    rows = []
    for name, kind, traces, solved_rate, base_e, base_t, _ in candidates:
        sw = propagate_permutations(traces, e_sw, t_sw, n_perms=500, seed=20260911)
        for scale in (0.0, 0.25, 0.5, 1.0, 2.0):
            total_e = base_e + scale * sw["total_switch_energy_j"]
            total_t = base_t + scale * sw["total_switch_latency_s"]
            rows.append(
                {
                    "policy": name,
                    "kind": kind,
                    "scale": scale,
                    "solved_rate": solved_rate,
                    "base_net_energy_j": base_e,
                    "base_net_latency_s": base_t,
                    "switch_energy_j": scale * sw["total_switch_energy_j"],
                    "switch_latency_s": scale * sw["total_switch_latency_s"],
                    "total_energy_j": total_e,
                    "total_latency_s": total_t,
                    "total_j_per_solved": total_e / solved_rate,
                    "total_s_per_solved": total_t / solved_rate,
                    **sw,
                }
            )
    out_df = pd.DataFrame(rows)
    out_csv = REPO_ROOT / "results/processed/analysis/final/switching_propagation.csv"
    out_df.to_csv(out_csv, index=False, float_format="%.6g")
    print("Wrote", out_csv)
    print(
        out_df[out_df["scale"] == 1.0][
            [
                "policy",
                "solved_rate",
                "base_net_energy_j",
                "switch_energy_j",
                "total_energy_j",
                "total_j_per_solved",
                "intra_switches_per_prompt",
                "inter_switches_per_prompt",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

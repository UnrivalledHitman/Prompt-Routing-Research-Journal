"""Compute exact model-size switch counts and break-even switching energy on the 243 test split.

Uses ``arbiter.eval.switching.policy_traces`` and ``propagate_permutations`` with a unit
(1.0 J/switch) transition matrix across 500 arrival permutations to report exact intra-query,
inter-query, and total model-size switches per prompt, plus the break-even J/switch at
which switching overhead closes or reverses the net gap between P1 and the top routers.

Usage::

    python scripts/analyze_switching_counts.py
"""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from arbiter.data.corpus import read_corpus  # noqa: E402
from arbiter.eval import analysis  # noqa: E402
from arbiter.eval.labels import build_label_table  # noqa: E402
from arbiter.eval.policies import ORACLE, select_cells  # noqa: E402
from arbiter.eval.routing import mean_cell_cost  # noqa: E402
from arbiter.eval.switching import SIZES, policy_traces, propagate_permutations  # noqa: E402
from arbiter.routers.classical import FeatureBoostRouter, TfidfRouter  # noqa: E402
from arbiter.routers.neural import EmbeddingRouter  # noqa: E402


def main() -> None:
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

    unit_e = np.ones((len(SIZES), len(SIZES)), dtype=float)
    np.fill_diagonal(unit_e, 0.0)
    unit_t = np.zeros((len(SIZES), len(SIZES)), dtype=float)

    rows = []
    for base_pol in ("P1", "P2", "P3"):
        row_e = baselines_test[
            (baselines_test["unit"] == "energy_j")
            & (baselines_test["detection"] == "oracle")
            & (baselines_test["policy"] == base_pol)
        ].iloc[0]
        traces = policy_traces(test_tab.success, base_pol)
        sw = propagate_permutations(traces, unit_e, unit_t, n_perms=500, seed=20260911)
        rows.append(
            {
                "policy": base_pol,
                "recovery": "--",
                "solved_rate": float(row_e["solved_rate"]),
                "base_net_mean_j": float(row_e["mean_cost"]),
                "base_net_j_per_solved": float(row_e["cost_per_solved"]),
                **sw,
            }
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
            routed = select_cells(p_test, mean_cost, float(row_e["tau"]))
            traces = policy_traces(test_tab.success, "routed", routed=routed, recovery=rec)
            sw = propagate_permutations(traces, unit_e, unit_t, n_perms=500, seed=20260911)
            rows.append(
                {
                    "policy": r_name,
                    "recovery": rec,
                    "solved_rate": float(row_e["solved_rate"]),
                    "base_net_mean_j": float(row_e["net_mean_cost"]),
                    "base_net_j_per_solved": float(row_e["net_cost_per_solved"]),
                    **sw,
                }
            )

    df = pd.DataFrame(rows)
    p1 = df[df["policy"] == "P1"].iloc[0]
    p3 = df[df["policy"] == "P3"].iloc[0]
    df["delta_switches_vs_p1"] = df["total_switches_per_prompt"] - p1["total_switches_per_prompt"]
    df["base_saving_vs_p1_j"] = p1["base_net_mean_j"] - df["base_net_mean_j"]
    # Break-even uniform J/switch at which E_total(policy) == E_total(P1)
    # base_saving_vs_p1_j == delta_switches_vs_p1 * J_sw  =>  J_sw* = base_saving / delta_sw
    df["breakeven_j_per_switch_vs_p1"] = np.where(
        np.abs(df["delta_switches_vs_p1"]) > 1e-9,
        df["base_saving_vs_p1_j"] / df["delta_switches_vs_p1"],
        np.nan,
    )
    df["breakeven_j_per_switch_vs_p3"] = np.where(
        df["total_switches_per_prompt"] > 1e-9,
        (p3["base_net_mean_j"] - df["base_net_mean_j"]) / df["total_switches_per_prompt"],
        np.nan,
    )

    out_dir = REPO_ROOT / "results/processed/analysis/final"
    df.to_csv(out_dir / "switching_counts_cpu.csv", index=False, float_format="%.6g")
    print(
        df[
            [
                "policy",
                "recovery",
                "base_net_mean_j",
                "intra_switches_per_prompt",
                "inter_switches_per_prompt",
                "total_switches_per_prompt",
                "delta_switches_vs_p1",
                "breakeven_j_per_switch_vs_p1",
                "breakeven_j_per_switch_vs_p3",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

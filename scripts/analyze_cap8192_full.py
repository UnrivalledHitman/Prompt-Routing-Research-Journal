"""Analyze the full 8,192-token counterfactual LabelTable against the 4,096-token baseline.

Works seamlessly both on the current partial 219-run subset and after the full 918-run
overnight execution completes.

Usage::

    python scripts/analyze_cap8192_full.py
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
from arbiter.eval.cap8192 import build_cap8192_table  # noqa: E402
from arbiter.eval.policies import ORACLE, Detection, manual_policy, routed_policy, select_cells  # noqa: E402
from arbiter.eval.routing import choose_tau, mean_cell_cost, summarise, sweep  # noqa: E402
from arbiter.routers.classical import FeatureBoostRouter, TfidfRouter  # noqa: E402


def main() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs/analysis.yaml").read_text(encoding="utf-8"))
    grades = pd.read_csv(REPO_ROOT / "results/processed/grades_labelling.csv")
    energy = pd.read_csv(REPO_ROOT / "results/processed/energy_labelling.csv")
    splits = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/splits.csv")

    table, counts = build_cap8192_table(grades, energy, **cfg["token_prices"]["primary"])
    gradable = table.prompts["prompt_id"].isin(splits["prompt_id"]).to_numpy()
    table = table.take(gradable)

    out_dir = REPO_ROOT / "results/processed/analysis/cap8192"
    out_dir.mkdir(parents=True, exist_ok=True)

    units = ("energy_j", "tokens", "latency_s")
    detections = {name: Detection(**cfg["detection"][name]) for name in ("oracle", "illustrative")}
    n_boot = 2000
    seed, level = cfg["seed"], cfg["bootstrap"]["level"]

    cells = analysis.label_summary(table, units)
    cstar = analysis.cstar_distribution(table, units)
    policies = analysis.policy_table(table, ("energy_j",), detections, cfg["p4_start_weights"], n_boot, seed, level)
    mode_sig = analysis.mode_signature(table, "energy_j", n_boot, seed, level)

    cells.to_csv(out_dir / "cap8192_cells.csv", index=False, float_format="%.6g")
    cstar.to_csv(out_dir / "cap8192_cstar.csv", index=False, float_format="%.6g")
    policies.to_csv(out_dir / "cap8192_tax_policies.csv", index=False, float_format="%.6g")
    mode_sig.to_csv(out_dir / "cap8192_mode_signature.csv", index=False, float_format="%.6g")

    # Scale-matched (calibrated) counterfactual: prices merged cap8192 tokens at base J/token
    cal_table, _ = build_cap8192_table(
        grades, energy, **cfg["token_prices"]["primary"], calibrate_to_base=True
    )
    cal_table = cal_table.take(cal_table.prompts["prompt_id"].isin(splits["prompt_id"]).to_numpy())
    cal_cells = analysis.label_summary(cal_table, ("energy_j",))
    cal_policies = analysis.policy_table(
        cal_table, ("energy_j",), detections, cfg["p4_start_weights"], n_boot, seed, level
    )
    cal_mode = analysis.mode_signature(cal_table, "energy_j", n_boot, seed, level)
    cal_cells.to_csv(out_dir / "cap8192_cells_calibrated.csv", index=False, float_format="%.6g")
    cal_policies.to_csv(out_dir / "cap8192_tax_policies_calibrated.csv", index=False, float_format="%.6g")
    cal_mode.to_csv(out_dir / "cap8192_mode_signature_calibrated.csv", index=False, float_format="%.6g")

    # Test-split router vs. P1 comparison under 8,192-token labels (CPU routers)
    items = {item.prompt_id: item.text for item in read_corpus(REPO_ROOT / cfg["corpus"])}
    parts = {}
    for name in ("train", "val", "test"):
        sub = table.take((splits["split"] == name).to_numpy())
        parts[name] = analysis.Split(sub, [items[p] for p in sub.prompts["prompt_id"]])
    rcfg = cfg["routers"]
    c_grid = tuple({"c": c} for c in rcfg["tfidf_c_grid"])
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
    specs = [
        analysis.RouterSpec("R1a-tfidf-lr", "R1", TfidfRouter, c_grid),
        analysis.RouterSpec("R1a-tfidf-lr-cs", "R1", TfidfRouter, c_grid, cost_sensitive=True),
        analysis.RouterSpec("R1b-features-lightgbm", "R1", partial(FeatureBoostRouter, backend="lightgbm")),
        analysis.RouterSpec("R1b-features-xgboost", "R1", partial(FeatureBoostRouter, backend="xgboost")),
    ]
    mean_cost = mean_cell_cost(parts["train"].table.costs["energy_j"])
    v_best = analysis.cstar_cost(parts["val"].table.success, parts["val"].table.costs["energy_j"])
    v_cstar = analysis.minimum_sufficient(parts["val"].table.success, parts["val"].table.costs["energy_j"])
    t_best = analysis.cstar_cost(parts["test"].table.success, parts["test"].table.costs["energy_j"])
    p1_test = summarise(manual_policy(parts["test"].table.success, parts["test"].table.costs["energy_j"], "P1", ORACLE), t_best)
    router_rows = [{"policy": "P1", "recovery": "--", "tau": float("nan"), **p1_test}]
    routers_orig = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/routers_test.csv")
    for spec in specs:
        params, _ = analysis.select_params(spec, parts["train"], parts["val"], settings)
        router = analysis.fit_router(spec, params, 0, parts["train"], "energy_j")
        p_val = router.predict_proba(parts["val"].texts)
        p_test = router.predict_proba(parts["test"].texts)
        for rec in ("top", "climb"):
            overhead = float(
                routers_orig[
                    (routers_orig["router"] == spec.name)
                    & (routers_orig["unit"] == "energy_j")
                    & (routers_orig["recovery"] == rec)
                    & (routers_orig["detection"] == "oracle")
                    & (routers_orig["seed"] == 0)
                ]["router_cost"].iloc[0]
            )
            vf = sweep(
                p_val,
                parts["val"].table.success,
                parts["val"].table.costs["energy_j"],
                mean_cost,
                v_cstar,
                v_best,
                taus,
                rec,
                ORACLE,
                overhead,
            )
            tau = choose_tau(vf, settings.objective)
            routed = select_cells(p_test, mean_cost, tau)
            out = routed_policy(parts["test"].table.success, parts["test"].table.costs["energy_j"], routed, rec, ORACLE)
            router_rows.append(
                {"policy": spec.name, "recovery": rec, "tau": tau, **summarise(out, t_best, overhead)}
            )
    pd.DataFrame(router_rows).to_csv(out_dir / "cap8192_routers.csv", index=False, float_format="%.6g")

    coverage = counts["n_rerun_grades_merged"] / max(1, counts["n_base_capped"])
    summary = {
        **counts,
        "coverage_of_capped": coverage,
        "is_complete_918": counts["n_rerun_grades_merged"] >= counts["n_base_capped"],
        "n_prompts": len(table),
    }
    (out_dir / "cap8192_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Cap-8192 analysis complete:", json.dumps(summary, indent=2))
    print("\nCells (scope=all):")
    print(
        cells[cells["scope"] == "all"][
            ["cell", "accuracy", "cap_rate", "mean_energy_j", "energy_j_per_solved"]
        ].to_string(index=False)
    )
    print("\nPolicies (scope=all, oracle, energy_j):")
    print(
        policies[(policies["scope"] == "all") & (policies["detection"] == "oracle")][
            ["policy", "solved_rate", "cost_per_solved", "tax", "relative_tax"]
        ].to_string(index=False)
    )
    print("\nMode signature (scope=all, energy_j):")
    print(
        mode_sig[mode_sig["scope"] == "all"][
            ["size", "acc_no_think", "acc_think", "think_over_no_think", "think_over_size_step"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

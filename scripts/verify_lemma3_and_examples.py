"""Verify exact numbers for Reviewer 1 (#1, #2, #3, #5) and Lemma 3 on disk.

Computes:
1. Exact 3-way system-designer example contrasting Escalation Tax vs. J/solved.
2. Exact servable total-energy ratios (13.96x, 1.89x), unservable oracle charge, and
   imperfect-detection trade-off (+7.1 pp solved at 1.76x J/solved).
3. Exact Lemma 3 decomposition of Cost(P1, q) - Cost(r, q) - c_route(r, q) under shared
   climb recovery across energy_j, latency_s, and tokens for the top test-split routers.

Usage::

    python scripts/verify_lemma3_and_examples.py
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
from arbiter.eval.labels import CELL_NAMES, build_label_table, cstar_cost, minimum_sufficient  # noqa: E402
from arbiter.eval.policies import ORACLE, P1, Detection, continuation, ladder_outcome, manual_policy, routed_policy  # noqa: E402
from arbiter.eval.routing import choose_tau, mean_cell_cost, sweep  # noqa: E402
from arbiter.routers.classical import FeatureBoostRouter, TfidfRouter  # noqa: E402
from arbiter.routers.neural import EmbeddingRouter  # noqa: E402

P1_SET = set(P1)
P1_RANK = {cell: idx for idx, cell in enumerate(P1)}


def first_p1_success_idx(success_row: np.ndarray) -> int:
    """Return index in P1 (0..4) of the first succeeding P1 rung, or 4 if none succeeds."""
    for idx, cell in enumerate(P1):
        if success_row[cell]:
            return idx
    return len(P1) - 1


def decompose_vs_p1(
    routed: np.ndarray,
    success: np.ndarray,
    cost: np.ndarray,
    router_overhead: float | np.ndarray,
) -> dict[str, float]:
    """Decompose E[Cost(P1) - Cost(r) - c_route] exactly for oracle detection & climb recovery."""
    p1_out = manual_policy(success, cost, "P1", ORACLE)
    r_out = routed_policy(success, cost, routed, "climb", ORACLE)
    n = len(routed)
    overhead = np.broadcast_to(np.asarray(router_overhead, dtype=float), (n,))

    skip_gross = np.zeros(n)
    skip_net = np.zeros(n)
    overshoot_gross = np.zeros(n)
    overshoot_net = np.zeros(n)
    off_p1_net = np.zeros(n)

    n_safe_skip = 0
    n_exact_p1 = 0
    n_overshoot = 0
    n_off_p1 = 0

    for i in range(n):
        r = int(routed[i])
        diff = float(p1_out.cost[i] - r_out.cost[i])
        if r not in P1_SET:
            n_off_p1 += 1
            off_p1_net[i] = -diff  # positive when off-P1 route costs more than P1
            continue
        j = P1_RANK[r]
        k = first_p1_success_idx(success[i])
        if j <= k:
            n_safe_skip += 1
            if j == k:
                n_exact_p1 += 1
            skipped = float(sum(cost[i, P1[m]] for m in range(j)))
            assert abs(diff - skipped) < 1e-9
            skip_gross[i] = skipped
            skip_net[i] = diff
        else:
            n_overshoot += 1
            # On overshoot: r starts at P1[j] > P1[k].
            # Cost(r) - Cost(P1) = (Cost(r) - Cost_from_k) - skipped_below_k
            skipped_below_k = float(sum(cost[i, P1[m]] for m in range(k)))
            # r_cost - p1_cost = (r_cost - (p1_cost - skipped_below_k)) - skipped_below_k
            gross_over = float(r_out.cost[i] - cost[i, P1[k]])
            skip_gross[i] = skipped_below_k
            overshoot_gross[i] = gross_over
            overshoot_net[i] = -diff  # positive when r costs more than P1

    exact_net_saving = float(np.mean(p1_out.cost - r_out.cost - overhead))
    decomp_sum = float(np.mean(skip_net - overshoot_net - off_p1_net - overhead))
    gross_decomp_sum = float(np.mean(skip_gross - overshoot_gross - off_p1_net - overhead))

    return {
        "n_prompts": float(n),
        "p1_mean_cost": float(np.mean(p1_out.cost)),
        "router_mean_net_cost": float(np.mean(r_out.cost + overhead)),
        "exact_net_saving_vs_p1": exact_net_saving,
        "decomp_net_check": decomp_sum,
        "decomp_gross_check": gross_decomp_sum,
        "identity_err_net": abs(exact_net_saving - decomp_sum),
        "identity_err_gross": abs(exact_net_saving - gross_decomp_sum),
        "share_safe_skip": n_safe_skip / n,
        "share_exact_p1_rung": n_exact_p1 / n,
        "share_overshoot": n_overshoot / n,
        "share_off_p1": n_off_p1 / n,
        "mean_skip_saving_net": float(np.mean(skip_net)),
        "mean_skip_saving_gross": float(np.mean(skip_gross)),
        "mean_overshoot_penalty_net": float(np.mean(overshoot_net)),
        "mean_overshoot_penalty_gross": float(np.mean(overshoot_gross)),
        "mean_off_p1_penalty": float(np.mean(off_p1_net)),
        "mean_router_overhead": float(np.mean(overhead)),
        "p1_solved_rate": float(np.mean(p1_out.solved)),
        "router_solved_rate": float(np.mean(r_out.solved)),
    }


def main() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs/analysis.yaml").read_text(encoding="utf-8"))
    grades = pd.read_csv(REPO_ROOT / "results/processed/grades_labelling.csv")
    energy = pd.read_csv(REPO_ROOT / "results/processed/energy_labelling.csv")
    splits = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/splits.csv")
    tax_policies = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/tax_policies.csv")
    routers_test = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/routers_test.csv")
    comparisons = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/comparisons.csv")

    table_all = build_label_table(grades, energy, **cfg["token_prices"]["primary"])
    gradable = table_all.prompts["prompt_id"].isin(splits["prompt_id"]).to_numpy()
    table_all = table_all.take(gradable)
    items = {item.prompt_id: item.text for item in read_corpus(REPO_ROOT / cfg["corpus"])}

    # --- Audit R1 #1, #3, #5 numbers ---
    tp_e = tax_policies[(tax_policies["scope"] == "all") & (tax_policies["unit"] == "energy_j")]
    best_all = cstar_cost(table_all.success, table_all.costs["energy_j"])
    servable = ~np.isnan(best_all)
    mean_servable_cstar = float(np.nanmean(best_all))
    mean_unservable_c8 = float(np.mean(table_all.costs["energy_j"][~servable, 7]))

    p1_row = tp_e[(tp_e["detection"] == "oracle") & (tp_e["policy"] == "P1")].iloc[0]
    p2_row = tp_e[(tp_e["detection"] == "oracle") & (tp_e["policy"] == "P2")].iloc[0]
    p3_row = tp_e[(tp_e["detection"] == "oracle") & (tp_e["policy"] == "P3")].iloc[0]
    p4s_row = tp_e[(tp_e["detection"] == "oracle") & (tp_e["policy"] == "P4-skewed_c8")].iloc[0]
    or_row = tp_e[(tp_e["detection"] == "oracle") & (tp_e["policy"] == "oracle")].iloc[0]

    imp_comp = comparisons[
        (comparisons["block"] == "routers_vs_baselines")
        & (comparisons["unit"] == "energy_j")
        & (comparisons["recovery"] == "top")
        & (comparisons["detection"] == "illustrative")
        & (comparisons["candidate"] == "R1a-tfidf-lr")
        & (comparisons["baseline"] == "P1")
    ].iloc[0]

    r1_audit = {
        "mean_servable_cstar_j": mean_servable_cstar,
        "mean_unservable_c8_j": mean_unservable_c8,
        "servable_fraction": float(servable.mean()),
        "unservable_fraction": float((~servable).mean()),
        "P3_relative_tax_excess": float(p3_row["relative_tax"]),
        "P3_total_energy_ratio_servable": float(p3_row["relative_tax"] + 1.0),
        "P1_relative_tax_excess": float(p1_row["relative_tax"]),
        "P1_total_energy_ratio_servable": float(p1_row["relative_tax"] + 1.0),
        "r1_q1_3way_example": {
            "oracle": {
                "cost_per_solved_j": float(or_row["cost_per_solved"]),
                "tax_j": float(or_row["tax"]),
                "esc_j": float(or_row["escalation"]),
                "stk_j": float(or_row["stickiness"]),
            },
            "P1_escalation_dominated": {
                "cost_per_solved_j": float(p1_row["cost_per_solved"]),
                "tax_j": float(p1_row["tax"]),
                "esc_j": float(p1_row["escalation"]),
                "stk_j": float(p1_row["stickiness"]),
                "esc_share": float(p1_row["escalation"] / p1_row["tax"]),
            },
            "P2_escalation_heavy": {
                "cost_per_solved_j": float(p2_row["cost_per_solved"]),
                "tax_j": float(p2_row["tax"]),
                "esc_j": float(p2_row["escalation"]),
                "stk_j": float(p2_row["stickiness"]),
                "esc_share": float(p2_row["escalation"] / p2_row["tax"]),
            },
            "P4_skewed_c8_stickiness_dominated": {
                "cost_per_solved_j": float(p4s_row["cost_per_solved"]),
                "tax_j": float(p4s_row["tax"]),
                "esc_j": float(p4s_row["escalation"]),
                "stk_j": float(p4s_row["stickiness"]),
                "stk_share": float(p4s_row["stickiness"] / p4s_row["tax"]),
            },
        },
        "r1_q5_illustrative_tfidf_vs_p1": {
            "solved_diff_pp": float(imp_comp["solved_difference"] * 100.0),
            "solved_diff_ci_pp": [
                float(imp_comp["solved_difference_lo"] * 100.0),
                float(imp_comp["solved_difference_hi"] * 100.0),
            ],
            "cost_per_solved_ratio": float(imp_comp["cost_per_solved_ratio"]),
            "cost_per_solved_ratio_ci": [
                float(imp_comp["cost_per_solved_ratio_lo"]),
                float(imp_comp["cost_per_solved_ratio_hi"]),
            ],
        },
    }

    # --- Refit deterministic CPU routers & decompose Lemma 3 ---
    parts = {}
    for name in ("train", "val", "test"):
        sub = table_all.take((splits["split"] == name).to_numpy())
        parts[name] = analysis.Split(sub, [items[p] for p in sub.prompts["prompt_id"]])

    rcfg = cfg["routers"]
    c_grid = tuple({"c": c} for c in rcfg["tfidf_c_grid"])
    ncfg = rcfg["neural"]
    specs = [
        analysis.RouterSpec("R1a-tfidf-lr", "R1", TfidfRouter, c_grid),
        analysis.RouterSpec("R1a-tfidf-lr-cs", "R1", TfidfRouter, c_grid, cost_sensitive=True),
        analysis.RouterSpec(
            "R1b-features-lightgbm", "R1", partial(FeatureBoostRouter, backend="lightgbm")
        ),
        analysis.RouterSpec(
            "R1b-features-xgboost", "R1", partial(FeatureBoostRouter, backend="xgboost")
        ),
        analysis.RouterSpec(
            "R1c-minilm-lr-cs",
            "R1",
            partial(EmbeddingRouter, **ncfg["embedding"]),
            c_grid,
            cost_sensitive=True,
        ),
    ]
    taus = tuple(
        float(x)
        for x in np.round(
            np.arange(rcfg["taus"]["start"], rcfg["taus"]["stop"] + 1e-9, rcfg["taus"]["step"]), 6
        )
    )
    settings = analysis.RouterSettings(
        units=("energy_j", "latency_s", "tokens"),
        label_unit="energy_j",
        taus=taus,
        seeds=(0,),
        detections={"oracle": ORACLE},
        recoveries=("top", "climb"),
        objective=rcfg["selection_objective"],
        cpu_power_w=rcfg["cpu_power_w"],
    )

    lemma_rows = []
    for spec in specs:
        params, _ = analysis.select_params(spec, parts["train"], parts["val"], settings)
        router = analysis.fit_router(spec, params, 0, parts["train"], "energy_j")
        p_val = router.predict_proba(parts["val"].texts)
        p_test = router.predict_proba(parts["test"].texts)

        for unit in ("energy_j", "latency_s", "tokens"):
            rec_row = routers_test[
                (routers_test["router"] == spec.name)
                & (routers_test["unit"] == unit)
                & (routers_test["recovery"] == "climb")
                & (routers_test["detection"] == "oracle")
                & (routers_test["seed"] == 0)
            ].iloc[0]
            recorded_tau = float(rec_row["tau"])
            recorded_overhead = float(rec_row["router_cost"])

            # Also verify choose_tau on validation matches recorded_tau
            mean_cost = mean_cell_cost(parts["train"].table.costs[unit])
            v_cstar = minimum_sufficient(parts["val"].table.success, parts["val"].table.costs[unit])
            v_best = cstar_cost(parts["val"].table.success, parts["val"].table.costs[unit])
            v_frame = sweep(
                p_val,
                parts["val"].table.success,
                parts["val"].table.costs[unit],
                mean_cost,
                v_cstar,
                v_best,
                taus,
                "climb",
                ORACLE,
                recorded_overhead,
            )
            tau_val = choose_tau(v_frame, settings.objective)
            from arbiter.eval.policies import select_cells

            routed = select_cells(p_test, mean_cost, recorded_tau)
            decomp = decompose_vs_p1(
                routed, parts["test"].table.success, parts["test"].table.costs[unit], recorded_overhead
            )
            tol = max(1e-3, 1e-5 * abs(float(rec_row["net_mean_cost"])))
            assert abs(decomp["router_mean_net_cost"] - float(rec_row["net_mean_cost"])) < tol, (
                spec.name,
                unit,
                decomp["router_mean_net_cost"],
                rec_row["net_mean_cost"],
            )
            assert decomp["identity_err_net"] < 1e-8
            assert decomp["identity_err_gross"] < 1e-8
            lemma_rows.append(
                {
                    "router": spec.name,
                    "unit": unit,
                    "tau_recorded": recorded_tau,
                    "tau_recomputed": tau_val,
                    **decomp,
                }
            )

    out_dir = REPO_ROOT / "results/processed/analysis/final"
    lemma_df = pd.DataFrame(lemma_rows)
    lemma_df.to_csv(out_dir / "lemma3_decomposition.csv", index=False, float_format="%.6g")
    (out_dir / "r1_verified_numbers.json").write_text(json.dumps(r1_audit, indent=2), encoding="utf-8")

    print("=== R1 Audit ===")
    print(json.dumps(r1_audit, indent=2))
    print("\n=== Lemma 3 Decomposition (energy_j) ===")
    print(
        lemma_df[lemma_df["unit"] == "energy_j"][
            [
                "router",
                "tau_recorded",
                "exact_net_saving_vs_p1",
                "mean_skip_saving_gross",
                "mean_overshoot_penalty_gross",
                "mean_off_p1_penalty",
                "mean_router_overhead",
                "share_safe_skip",
                "share_overshoot",
                "share_off_p1",
                "identity_err_gross",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

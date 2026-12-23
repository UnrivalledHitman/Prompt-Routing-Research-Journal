"""Run P4 starting-distribution sensitivity analysis and generate its figure.

Usage::

    python scripts/run_p4_sensitivity.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from arbiter.eval.labels import build_label_table  # noqa: E402
from arbiter.eval.p4_sensitivity import (  # noqa: E402
    dirichlet_sweep,
    evaluate_archetypes,
    sweep_mixtures,
    sweep_skew,
)
from arbiter.eval.policies import Detection  # noqa: E402


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "legend.fontsize": 6.5,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )


def make_figure(
    mix: pd.DataFrame,
    skew: pd.DataFrame,
    dirichlet: dict,
    router_top_j: float,
    router_climb_j: float,
    p1_j: float,
    oracle_j: float,
    out_paths: list[Path],
) -> None:
    """Plot P4 energy per solved prompt over c8-mixture alpha and energy-rank skew gamma."""
    _style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.35), sharey=True)

    # Panel A: mixture toward c8 and toward c7 (test split, oracle detection, energy_j)
    sub_c8 = mix[(mix["split"] == "test") & (mix["unit"] == "energy_j") & (mix["detection"] == "oracle") & (mix["target"] == "c8")]
    sub_c7 = mix[(mix["split"] == "test") & (mix["unit"] == "energy_j") & (mix["detection"] == "oracle") & (mix["target"] == "c7")]
    ax1.plot(sub_c8["alpha"], sub_c8["cost_per_solved"], color="C0", lw=1.6, label=r"Mix toward $c_8$ (8B think)")
    ax1.plot(sub_c7["alpha"], sub_c7["cost_per_solved"], color="C2", lw=1.4, ls="--", label=r"Mix toward $c_7$ (8B no-think)")

    # Break-even alpha where P4(alpha) crosses router_top_j
    idx = np.where(sub_c8["cost_per_solved"].to_numpy() >= router_top_j)[0]
    if len(idx) > 0 and idx[0] > 0:
        i1 = idx[0]
        i0 = i1 - 1
        a0, a1 = sub_c8["alpha"].iloc[i0], sub_c8["alpha"].iloc[i1]
        y0, y1 = sub_c8["cost_per_solved"].iloc[i0], sub_c8["cost_per_solved"].iloc[i1]
        alpha_star = a0 + (router_top_j - y0) * (a1 - a0) / (y1 - y0)
        ax1.axvline(alpha_star, color="0.5", ls=":", lw=0.9)
        ax1.annotate(
            rf"$\alpha^*\approx{alpha_star:.2f}$",
            xy=(alpha_star, router_top_j),
            xytext=(alpha_star + 0.04, router_top_j - 420),
            fontsize=6.5,
            color="0.25",
        )

    for ax in (ax1, ax2):
        q = dirichlet["cost_per_solved_quantiles"]
        ax.axhspan(q["p25"], q["p75"], color="0.88", alpha=0.6, label="Dirichlet IQR" if ax is ax1 else None)
        ax.axhline(router_top_j, color="C3", ls="-.", lw=1.1, label=r"TF-IDF+LR (top rec.)" if ax is ax1 else None)
        ax.axhline(router_climb_j, color="C1", ls=":", lw=1.2, label=r"TF-IDF+LR CS (climb rec.)" if ax is ax1 else None)
        ax.axhline(p1_j, color="0.3", ls="--", lw=1.0, label="P1 (frugal climb)" if ax is ax1 else None)
        ax.axhline(oracle_j, color="black", ls="-", lw=0.8, label="Oracle" if ax is ax1 else None)

    ax1.set_xlabel(r"Sticky weight $\alpha$ in $(1-\alpha)U + \alpha e_k$")
    ax1.set_ylabel("Energy per solved prompt (J)")
    ax1.set_xlim(0.0, 1.0)
    ax1.legend(loc="upper left", frameon=False, fontsize=5.8)

    # Panel B: exponential rank skew gamma
    sub_skew = skew[(skew["split"] == "test") & (skew["unit"] == "energy_j") & (skew["detection"] == "oracle")]
    ax2.plot(sub_skew["gamma"], sub_skew["cost_per_solved"], color="C4", lw=1.6, marker="o", ms=3, label=r"Skew $w_c \propto \gamma^{\mathrm{rank}(c)}$")
    ax2.set_xscale("log")
    ax2.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0])
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel(r"Cost-rank skew $\gamma$ (log scale; $\gamma=1$ uniform)")
    ax2.legend(loc="upper left", frameon=False, fontsize=5.8)

    fig.tight_layout()
    for p in out_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs/analysis.yaml").read_text(encoding="utf-8"))
    grades = pd.read_csv(REPO_ROOT / "results/processed/grades_labelling.csv")
    energy = pd.read_csv(REPO_ROOT / "results/processed/energy_labelling.csv")
    splits = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/splits.csv")
    routers_test = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/routers_test.csv")
    baselines_test = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/baselines_test.csv")

    table_all = build_label_table(grades, energy, **cfg["token_prices"]["primary"])
    # Keep only the 1,200 gradable prompts (same as usable() in run_analysis.py)
    gradable = table_all.prompts["prompt_id"].isin(splits["prompt_id"]).to_numpy()
    table_all = table_all.take(gradable)
    test_ids = set(splits.loc[splits["split"] == "test", "prompt_id"])
    table_test = table_all.take(table_all.prompts["prompt_id"].isin(test_ids).to_numpy())

    detections = {name: Detection(**cfg["detection"][name]) for name in ("oracle", "illustrative")}
    units = ("energy_j", "latency_s", "tokens")

    mix = pd.concat(
        [
            sweep_mixtures(table_all, units, detections, split_label="all"),
            sweep_mixtures(table_test, units, detections, split_label="test"),
        ],
        ignore_index=True,
    )
    skew = pd.concat(
        [
            sweep_skew(table_all, units, detections, split_label="all"),
            sweep_skew(table_test, units, detections, split_label="test"),
        ],
        ignore_index=True,
    )
    archetypes = pd.concat(
        [
            evaluate_archetypes(table_all, units, detections, split_label="all"),
            evaluate_archetypes(table_test, units, detections, split_label="test"),
        ],
        ignore_index=True,
    )

    r_top = float(
        routers_test[
            (routers_test["router"] == "R1a-tfidf-lr")
            & (routers_test["unit"] == "energy_j")
            & (routers_test["recovery"] == "top")
            & (routers_test["detection"] == "oracle")
            & (routers_test["seed"] == 0)
        ]["net_cost_per_solved"].iloc[0]
    )
    r_climb = float(
        routers_test[
            (routers_test["router"] == "R1a-tfidf-lr-cs")
            & (routers_test["unit"] == "energy_j")
            & (routers_test["recovery"] == "climb")
            & (routers_test["detection"] == "oracle")
            & (routers_test["seed"] == 0)
        ]["net_cost_per_solved"].iloc[0]
    )
    p1_j = float(
        baselines_test[
            (baselines_test["unit"] == "energy_j")
            & (baselines_test["detection"] == "oracle")
            & (baselines_test["policy"] == "P1")
        ]["cost_per_solved"].iloc[0]
    )
    oracle_j = float(
        baselines_test[
            (baselines_test["unit"] == "energy_j")
            & (baselines_test["detection"] == "oracle")
            & (baselines_test["policy"] == "oracle")
        ]["cost_per_solved"].iloc[0]
    )

    dir_test = dirichlet_sweep(table_test, "energy_j", detections["oracle"], router_cost_per_solved=r_top)
    dir_test_ill = dirichlet_sweep(
        table_test,
        "energy_j",
        detections["illustrative"],
        router_cost_per_solved=float(
            routers_test[
                (routers_test["router"] == "R1a-tfidf-lr")
                & (routers_test["unit"] == "energy_j")
                & (routers_test["recovery"] == "top")
                & (routers_test["detection"] == "illustrative")
                & (routers_test["seed"] == 0)
            ]["net_cost_per_solved"].iloc[0]
        ),
    )
    dir_all = dirichlet_sweep(table_all, "energy_j", detections["oracle"])

    out_dir = REPO_ROOT / "results/processed/analysis/final"
    mix.to_csv(out_dir / "p4_sensitivity_mix.csv", index=False, float_format="%.6g")
    skew.to_csv(out_dir / "p4_sensitivity_skew.csv", index=False, float_format="%.6g")
    archetypes.to_csv(out_dir / "p4_sensitivity_archetypes.csv", index=False, float_format="%.6g")
    summary = {
        "test_oracle_energy_j": dir_test,
        "test_illustrative_energy_j": dir_test_ill,
        "all_oracle_energy_j": dir_all,
    }
    (out_dir / "p4_sensitivity_dirichlet.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    make_figure(
        mix,
        skew,
        dir_test,
        r_top,
        r_climb,
        p1_j,
        oracle_j,
        [
            REPO_ROOT / "results/figures/p4_sensitivity_energy_j.pdf",
            REPO_ROOT / "paper-suscom/figures/Figure_S7.pdf",
        ],
    )
    print("P4 sensitivity complete.")
    print("Archetypes (all, oracle, energy_j):")
    print(
        archetypes[
            (archetypes["split"] == "all")
            & (archetypes["unit"] == "energy_j")
            & (archetypes["detection"] == "oracle")
        ][["archetype", "solved_rate", "cost_per_solved", "tax", "escalation", "stickiness", "relative_tax"]].to_string(
            index=False
        )
    )
    print("Dirichlet test (oracle, energy_j):", json.dumps(dir_test, indent=2))


if __name__ == "__main__":
    main()

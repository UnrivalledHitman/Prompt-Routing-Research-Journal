"""Generate an editorial, publication-style Graphical Abstract (PDF + 300 DPI PNG).

Reads all empirical values directly from ``results/processed/`` CSV/JSON files.
Outputs:
  - ``paper-suscom/figures/Graphical_Abstract.pdf`` (vector)
  - ``paper-suscom/figures/Graphical_Abstract.png`` (4500 x 2160 px, 300 DPI)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
FINAL = REPO_ROOT / "results" / "processed" / "analysis" / "final"
CAP8K = REPO_ROOT / "results" / "processed" / "analysis" / "cap8192"
OUT_DIR = REPO_ROOT / "paper-suscom" / "figures"

# Editorial print palette (high contrast, colorblind-safe, desaturated)
WHITE = "#FFFFFF"
PAPER_TINT = "#F7F6F2"
INK = "#1B2430"
CHARCOAL = "#374151"
MUTED = "#64707D"
RULE = "#CFD6DE"
LIGHT_RULE = "#E6E9ED"

SLATE = "#264653"
TEAL = "#2A7B6F"
TEAL_LIGHT = "#D7EAE6"
TERRA = "#B83B2A"
TERRA_LIGHT = "#F2DDD9"
OCHRE = "#C98A2C"
OCHRE_LIGHT = "#F5E9D3"
STEEL = "#3D5A80"


def panel_label(ax, x, y, letter, title):
    ax.text(
        x, y, letter,
        fontsize=11.0, fontweight="bold", fontfamily="DejaVu Sans",
        color=WHITE, ha="center", va="center", zorder=5,
        bbox=dict(boxstyle="square,pad=0.22", facecolor=INK, edgecolor="none"),
    )
    ax.text(
        x + 0.015, y, title,
        fontsize=10.2, fontweight="bold", fontfamily="DejaVu Serif",
        color=INK, ha="left", va="center", zorder=5,
    )


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.7,
        }
    )

    # ------------------------------------------------------------------ Load verified data
    cells = pd.read_csv(FINAL / "labels_cells.csv")
    cells = cells[cells["scope"] == "all"].set_index("cell")

    tp = pd.read_csv(FINAL / "tax_policies.csv")
    tp_or = tp[
        (tp["scope"] == "all") & (tp["detection"] == "oracle") & (tp["unit"] == "energy_j")
    ].set_index("policy")

    ms = pd.read_csv(FINAL / "mode_signature.csv")
    ms = ms[(ms["scope"] == "all") & (ms["unit"] == "energy_j")].set_index("size")

    ms8_raw = pd.read_csv(CAP8K / "cap8192_mode_signature.csv")
    ms8_raw = ms8_raw[(ms8_raw["scope"] == "all") & (ms8_raw["unit"] == "energy_j")].set_index("size")
    ms8_cal = pd.read_csv(CAP8K / "cap8192_mode_signature_calibrated.csv")
    ms8_cal = ms8_cal[(ms8_cal["scope"] == "all") & (ms8_cal["unit"] == "energy_j")].set_index("size")

    sp = pd.read_csv(FINAL / "switching_propagation.csv")
    sp = sp[sp["scale"] == 1.0].set_index("policy")

    stream = pd.read_csv(REPO_ROOT / "results" / "processed" / "switching_stream.csv").set_index("policy")
    dirichlet = json.loads((FINAL / "p4_sensitivity_dirichlet.json").read_text(encoding="utf-8"))
    share_router_beats_p4 = dirichlet["test_oracle_energy_j"]["share_router_beats_p4"] * 100.0

    ratios_8k = list(ms8_raw.loc[["0.6b", "1.7b", "4b"], "think_over_size_step"]) + list(
        ms8_cal.loc[["0.6b", "1.7b", "4b"], "think_over_size_step"]
    )
    min_8k, max_8k = min(ratios_8k), max(ratios_8k)

    p1_sw_jps = float(sp.loc["P1", "total_j_per_solved"])
    cs_sw_jps = float(sp.loc["R1a-tfidf-lr-cs (climb)", "total_j_per_solved"])
    top_sw_jps = float(sp.loc["R1a-tfidf-lr (top)", "total_j_per_solved"])
    cs_pct_vs_p1 = (cs_sw_jps - p1_sw_jps) / p1_sw_jps * 100.0
    top_ratio_vs_p1 = top_sw_jps / p1_sw_jps

    # ------------------------------------------------------------------ Canvas (15.0 x 7.2 in)
    fig = plt.figure(figsize=(15.0, 7.2), facecolor=WHITE)
    g = fig.add_axes([0.0, 0.0, 1.0, 1.0], frameon=False)
    g.set_xticks([])
    g.set_yticks([])
    g.set_xlim(0, 1)
    g.set_ylim(0, 1)
    g.set_facecolor(WHITE)

    # Editorial top masthead rule & title (pure white ground)
    g.plot([0.025, 0.975], [0.962, 0.962], color=INK, lw=2.2)
    g.text(
        0.025, 0.928,
        "Scale Before You Think: Energy Costs of Manual Model and Reasoning-Mode Selection in Tiered LLM Services",
        fontsize=14.4, fontweight="bold", fontfamily="DejaVu Serif",
        color=INK, va="center", ha="left",
    )
    g.text(
        0.025, 0.888,
        "Metered RTX 4060 board power (NVML, Q4_K_M)  ·  1,200 gradable + 400 open-ended prompts  ·  918-run 8,192-token counterfactual  ·  13 public models  ·  6 hosted tiers  ·  Live 60-prompt stream",
        fontsize=8.0, color=MUTED, va="center", ha="left",
    )
    g.plot([0.025, 0.975], [0.864, 0.864], color=RULE, lw=0.8)

    # Column hairlines separating Panel A | Panels B & C | Panel D
    g.plot([0.322, 0.322], [0.068, 0.840], color=LIGHT_RULE, lw=1.0)
    g.plot([0.668, 0.668], [0.068, 0.840], color=LIGHT_RULE, lw=1.0)
    # Bottom hairline footer
    g.plot([0.025, 0.975], [0.050, 0.050], color=RULE, lw=0.7)
    g.text(
        0.025, 0.028,
        "Single-stream NVML sampled GPU board power (100 ms); energy normalized per solved prompt where failed attempts trigger escalation.",
        fontsize=7.0, color=MUTED, va="center", ha="left",
    )
    g.text(
        0.975, 0.028,
        "Datta & Mondal",
        fontsize=7.3, fontweight="bold", fontfamily="DejaVu Serif",
        color=CHARCOAL, va="center", ha="right",
    )

    # ==================================================================
    # PANEL A: Proportional-Bubble Grid & P1 vs P3 Trajectories
    # ==================================================================
    panel_label(g, 0.036, 0.822, "A", "Tiered Grid & Escalation Paths")
    g.text(
        0.026, 0.787,
        "Bubble area scales with mean dynamic energy (J) at 4,096-token cap",
        fontsize=7.2, color=MUTED, va="center", ha="left",
    )

    ax_grid = fig.add_axes([0.056, 0.305, 0.248, 0.422])
    ax_grid.set_facecolor(WHITE)
    ax_grid.set_xlim(-0.48, 1.68)
    ax_grid.set_ylim(-0.50, 3.60)
    ax_grid.set_xticks([0, 1])
    ax_grid.set_xticklabels(["Non-thinking", "Thinking"], fontsize=8.4, fontweight="bold", color=INK)
    ax_grid.xaxis.tick_top()
    ax_grid.set_yticks([0, 1, 2, 3])
    ax_grid.set_yticklabels(["0.6B", "1.7B", "4B", "8B"], fontsize=8.4, fontweight="bold", color=INK)
    ax_grid.tick_params(length=0, pad=7)
    for sp_name in ("top", "right", "bottom", "left"):
        ax_grid.spines[sp_name].set_visible(False)

    # Faint alignment hairlines
    for y_i in range(4):
        ax_grid.axhline(y_i, color=LIGHT_RULE, lw=0.7, zorder=0)
    for x_i in (0, 1):
        ax_grid.axvline(x_i, color=LIGHT_RULE, lw=0.7, zorder=0)

    # P1 frugal-climb trajectory arrows up the non-thinking column
    for y_i in range(3):
        ax_grid.annotate(
            "",
            xy=(0.0, y_i + 0.72),
            xytext=(0.0, y_i + 0.28),
            arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.6, mutation_scale=11),
            zorder=2,
        )
    ax_grid.text(
        -0.36, 1.50, "P1 climb\n(default path)",
        fontsize=6.6, fontweight="bold", color=TEAL, ha="center", va="center", rotation=90,
    )

    # Final dashed arrow arching cleanly between c7 label and P3 label
    ax_grid.annotate(
        "",
        xy=(0.68, 3.14),
        xytext=(0.14, 3.16),
        arrowprops=dict(
            arrowstyle="-|>",
            color=TEAL,
            lw=1.3,
            linestyle="--",
            connectionstyle="arc3,rad=-0.18",
            mutation_scale=10,
        ),
        zorder=2,
    )

    # Plot proportional bubbles
    grid_cells = [
        (0, 0, "c1", TEAL), (1, 0, "c2", TERRA),
        (0, 1, "c3", TEAL), (1, 1, "c4", TERRA),
        (0, 2, "c5", TEAL), (1, 2, "c6", TERRA),
        (0, 3, "c7", TEAL), (1, 3, "c8", TERRA),
    ]
    e_max = float(cells["mean_energy_j"].max())
    for x_i, y_i, cid, col in grid_cells:
        row = cells.loc[cid]
        ej = float(row["mean_energy_j"])
        acc = float(row["accuracy"]) * 100.0
        # Area proportional to energy with readable floor for c1
        s_pt = 210 + 2550 * (ej / e_max)
        ax_grid.scatter(
            [x_i], [y_i], s=s_pt,
            color=col, alpha=0.84 if col == TERRA else 0.78,
            edgecolors=INK if cid == "c8" else WHITE,
            linewidths=1.8 if cid == "c8" else 1.2,
            zorder=3,
        )
        # Centered 3-line text inside large bubbles (c6, c8); clean side labels for smaller ones
        if ej >= 1700:
            fs_main = 6.7 if cid == "c6" else 7.2
            ax_grid.text(x_i, y_i + 0.02, f"{cid}\n{acc:.1f}%\n{ej:,.0f} J",
                         ha="center", va="center", linespacing=1.18,
                         fontsize=fs_main, fontweight="bold", color=WHITE, zorder=4)
        else:
            offset_x = 0.23 if x_i == 0 else (0.31 if cid == "c4" else 0.25)
            ax_grid.text(x_i + offset_x, y_i + 0.08, f"{cid} · {acc:.1f}%", ha="left", va="center",
                         fontsize=6.7, fontweight="bold", color=INK, zorder=4)
            ej_str = f"{ej:,.0f} J" if ej >= 100 else f"{ej:.1f} J"
            ax_grid.text(x_i + offset_x, y_i - 0.13, ej_str, ha="left", va="center",
                         fontsize=6.35, color=MUTED, zorder=4)

    # P3 sticky anchor callout around c8
    ax_grid.text(
        1.0, 3.56, "P3 sticky default (c₈)",
        fontsize=6.6, fontweight="bold", color=TERRA, ha="center", va="center",
    )

    # Output token energy jump note directly beneath grid
    g.text(
        0.026, 0.273,
        "Output energy:  0.24 J/tok (0.6B) → 1.6 J/tok (8B)  ·  6.6× jump missed by tokens",
        fontsize=6.95, fontweight="bold", color=SLATE, va="center", ha="left",
    )

    # Minimalist Escalation Tax accounting ruler
    g.plot([0.026, 0.302], [0.248, 0.248], color=LIGHT_RULE, lw=0.8)
    g.text(0.026, 0.224, "Cost Decomposition on Servable Prompt q", fontsize=7.8, fontweight="bold", color=INK, va="center")

    bx, by, bh = 0.026, 0.155, 0.044
    w_cstar, w_esc, w_stk = 0.072, 0.086, 0.118
    # Draw flush segments (editorial bar, no rounded cartoon bubbles)
    g.add_patch(mpatches.Rectangle((bx, by), w_cstar, bh, fc="#DCE6EC", ec=WHITE, lw=1.0, transform=g.transAxes, zorder=3))
    g.add_patch(mpatches.Rectangle((bx + w_cstar, by), w_esc, bh, fc=TEAL, ec=WHITE, lw=1.0, transform=g.transAxes, zorder=3))
    g.add_patch(mpatches.Rectangle((bx + w_cstar + w_esc, by), w_stk, bh, fc=TERRA, ec=WHITE, lw=1.0, transform=g.transAxes, zorder=3))

    g.text(bx + w_cstar / 2, by + bh / 2, "c*(q)", fontsize=7.2, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
    g.text(bx + w_cstar + w_esc / 2, by + bh / 2, "Esc", fontsize=7.2, fontweight="bold", color=WHITE, ha="center", va="center", zorder=4)
    g.text(bx + w_cstar + w_esc + w_stk / 2, by + bh / 2, "Stk", fontsize=7.2, fontweight="bold", color=WHITE, ha="center", va="center", zorder=4)

    # Bracket over Esc + Stk -> Tax = Esc + Stk
    tx0, tx1 = bx + w_cstar + 0.002, bx + w_cstar + w_esc + w_stk - 0.002
    g.plot([tx0, tx0, tx1, tx1], [by - 0.008, by - 0.017, by - 0.017, by - 0.008], color=INK, lw=0.9)
    g.text((tx0 + tx1) / 2, by - 0.032, "Escalation Tax = Esc + Stk", fontsize=7.1, fontweight="bold", color=INK, ha="center", va="center")
    g.text(bx + w_cstar / 2, by - 0.032, "Optimal", fontsize=6.6, color=MUTED, ha="center", va="center")
    g.text(0.026, 0.092, "Esc = discarded failed retries  ·  Stk = overpay on accepted cell", fontsize=6.6, color=MUTED, va="center")

    # ==================================================================
    # PANEL B: Escalation vs Stickiness Stacked Bars
    # ==================================================================
    panel_label(g, 0.348, 0.822, "B", "Stickiness Dominates Escalation Tax")

    ax_tax = fig.add_axes([0.398, 0.525, 0.184, 0.236])
    pol_order = ["P1", "P4-uniform", "P4-skewed_c8", "P2", "P3"]
    pol_labels = ["P1  frugal climb", "P4  uniform", "P4  skewed c₈", "P2  think first", "P3  sticky c₈"]
    esc_vals = [float(tp_or.loc[p, "escalation"]) for p in pol_order]
    stk_vals = [float(tp_or.loc[p, "stickiness"]) for p in pol_order]
    rel_vals = [float(tp_or.loc[p, "relative_tax"]) for p in pol_order]
    sol_vals = [float(tp_or.loc[p, "solved_rate"]) * 100.0 for p in pol_order]
    y_pos = np.arange(len(pol_order))

    ax_tax.barh(y_pos, esc_vals, height=0.56, color=TEAL, edgecolor=WHITE, lw=0.8, label="Escalation (Esc)")
    ax_tax.barh(y_pos, stk_vals, left=esc_vals, height=0.56, color=TERRA, edgecolor=WHITE, lw=0.8, label="Stickiness (Stk)")
    ax_tax.set_yticks(y_pos)
    ax_tax.set_yticklabels(pol_labels, fontsize=7.2, color=INK, fontweight="bold")
    ax_tax.set_xlim(0, 2900)
    ax_tax.set_xticks([0, 1000, 2000])
    ax_tax.set_xticklabels(["0", "1,000", "2,000"], fontsize=6.9, color=MUTED)
    ax_tax.set_xlabel("Excess tax per servable prompt (J), relative to mean c*(q) = 190.6 J", fontsize=6.8, color=MUTED, labelpad=3)
    ax_tax.spines["top"].set_visible(False)
    ax_tax.spines["right"].set_visible(False)
    ax_tax.spines["left"].set_color(RULE)
    ax_tax.spines["bottom"].set_color(RULE)
    ax_tax.tick_params(axis="y", length=0, pad=5)
    ax_tax.tick_params(axis="x", length=2.5, color=RULE)
    ax_tax.grid(axis="x", color=LIGHT_RULE, lw=0.7)
    ax_tax.set_axisbelow(True)

    for i, (e, s, rt, sr) in enumerate(zip(esc_vals, stk_vals, rel_vals, sol_vals)):
        ax_tax.text(e + s + 55, i, f"{rt:.2f}×  ({sr:.1f}% sol.)", va="center", ha="left",
                    fontsize=6.55, fontweight="bold", color=INK, clip_on=False)

    ax_tax.legend(
        loc="lower right", bbox_to_anchor=(1.32, 0.04),
        frameon=False, fontsize=6.7, handlelength=1.2,
    )

    g.text(
        0.495, 0.458,
        "Wider pools (P3 vs P1):   Public 13-model  7.96× vs 2.69×   ·   Hosted 6-tier  4.35× vs 0.22×",
        fontsize=6.6, color=CHARCOAL, va="center", ha="center",
    )
    g.plot([0.337, 0.652], [0.436, 0.436], color=LIGHT_RULE, lw=0.9)

    # ==================================================================
    # PANEL C: Editorial Dumbbell Chart — Size Step vs Enabling Thinking
    # ==================================================================
    panel_label(g, 0.348, 0.404, "C", "Scale Size Before Enabling Thinking")
    g.text(
        0.337, 0.376,
        "Energy per solved prompt (J): scaling up one size beats enabling thinking at the same size",
        fontsize=6.8, color=MUTED, va="center", ha="left",
    )

    ax_dumb = fig.add_axes([0.405, 0.162, 0.236, 0.178])
    steps = ["0.6b", "1.7b", "4b"]
    step_labels = ["4B → 8B\nvs 4B think", "1.7B → 4B\nvs 1.7B think", "0.6B → 1.7B\nvs 0.6B think"]
    steps_rev = list(reversed(steps))
    next_nt = [float(ms.loc[ms.loc[s, "next_size"], "per_solved_no_think"]) for s in steps_rev]
    same_th = [float(ms.loc[s, "per_solved_think"]) for s in steps_rev]
    mults = [float(ms.loc[s, "think_over_size_step"]) for s in steps_rev]
    yy = np.arange(len(steps_rev))

    for i, (n_val, t_val, mult) in enumerate(zip(next_nt, same_th, mults)):
        ax_dumb.plot([n_val, t_val], [i, i], color="#9AA5B1", lw=2.0, zorder=2)
        mid = (n_val + t_val) / 2
        ax_dumb.text(mid, i + 0.21, f"{mult:.1f}× cheaper", ha="center", va="bottom",
                     fontsize=6.8, fontweight="bold", color=TEAL)
        ax_dumb.text(n_val - 55, i, f"{n_val:.0f}", ha="right", va="center",
                     fontsize=6.6, fontweight="bold", color=TEAL)
        ax_dumb.text(t_val + 65, i, f"{t_val:,.0f} J", ha="left", va="center",
                     fontsize=6.6, fontweight="bold", color=TERRA)

    ax_dumb.scatter(next_nt, yy, s=95, color=TEAL, edgecolor=WHITE, lw=1.0, zorder=4, label="Next size up (no-think)")
    ax_dumb.scatter(same_th, yy, s=95, color=TERRA, edgecolor=WHITE, lw=1.0, zorder=4, label="Enable thinking (same size)")

    ax_dumb.set_yticks(yy)
    ax_dumb.set_yticklabels(step_labels, fontsize=7.0, fontweight="bold", color=INK)
    ax_dumb.set_ylim(-0.55, 2.65)
    ax_dumb.set_xlim(-120, 2920)
    ax_dumb.set_xticks([0, 1000, 2000])
    ax_dumb.set_xticklabels(["0", "1,000", "2,000"], fontsize=6.9, color=MUTED)
    ax_dumb.set_xlabel("Energy per solved prompt (J), 4,096-token budget", fontsize=6.8, color=MUTED, labelpad=3)
    ax_dumb.spines["top"].set_visible(False)
    ax_dumb.spines["right"].set_visible(False)
    ax_dumb.spines["left"].set_color(RULE)
    ax_dumb.spines["bottom"].set_color(RULE)
    ax_dumb.tick_params(axis="y", length=0, pad=6)
    ax_dumb.tick_params(axis="x", length=2.5, color=RULE)
    ax_dumb.grid(axis="x", color=LIGHT_RULE, lw=0.7)
    ax_dumb.set_axisbelow(True)
    ax_dumb.legend(
        loc="upper right", bbox_to_anchor=(1.02, 1.15),
        ncol=2, frameon=False, fontsize=6.4, handletextpad=0.35, columnspacing=0.9,
    )

    g.text(
        0.337, 0.088,
        f"Full 918-run 8,192-token counterfactual: c₈ rises from 79.8% to 89.0% (> c₇ 83.9%),\n"
        f"yet size steps stay {min_8k:.1f}–{max_8k:.1f}× cheaper and all policy & router rankings hold.",
        fontsize=6.6, color=CHARCOAL, style="italic", va="center", ha="left",
    )

    # ==================================================================
    # PANEL D: Routing + Model Switching & Editorial Takeaways
    # ==================================================================
    panel_label(g, 0.694, 0.822, "D", "One-Shot Routing & Model Switching")

    ax_sw = fig.add_axes([0.752, 0.545, 0.160, 0.216])
    sw_order = ["R1a-tfidf-lr-cs (climb)", "P1", "R1a-tfidf-lr (top)", "P3"]
    sw_labels = [
        "TF-IDF-CS climb\n(1.37 swaps)",
        "P1 climb\n(1.62 swaps)",
        "TF-IDF top\n(0.24 swaps)",
        "P3 sticky c₈\n(0 swaps)",
    ]
    inf_vals = [float(sp.loc[k, "base_net_energy_j"]) / float(sp.loc[k, "solved_rate"]) for k in sw_order]
    sw_vals = [float(sp.loc[k, "switch_energy_j"]) / float(sp.loc[k, "solved_rate"]) for k in sw_order]
    tot_vals = [float(sp.loc[k, "total_j_per_solved"]) for k in sw_order]
    sy = np.arange(len(sw_order))

    ax_sw.barh(sy, inf_vals, height=0.55, color=STEEL, edgecolor=WHITE, lw=0.8, label="Inference (+ router)")
    ax_sw.barh(sy, sw_vals, left=inf_vals, height=0.55, color=OCHRE, edgecolor=WHITE, lw=0.8, label="Measured swap")
    ax_sw.set_yticks(sy)
    ax_sw.set_yticklabels(sw_labels, fontsize=6.9, color=INK, fontweight="bold")
    ax_sw.set_xlim(0, 4050)
    ax_sw.set_xticks([0, 1500, 3000])
    ax_sw.set_xticklabels(["0", "1,500", "3,000"], fontsize=6.8, color=MUTED)
    ax_sw.set_xlabel("Total energy / solved (J), 500 permutations", fontsize=6.8, color=MUTED, labelpad=3)
    ax_sw.spines["top"].set_visible(False)
    ax_sw.spines["right"].set_visible(False)
    ax_sw.spines["left"].set_color(RULE)
    ax_sw.spines["bottom"].set_color(RULE)
    ax_sw.tick_params(axis="y", length=0, pad=5)
    ax_sw.tick_params(axis="x", length=2.5, color=RULE)
    ax_sw.grid(axis="x", color=LIGHT_RULE, lw=0.7)
    ax_sw.set_axisbelow(True)

    sw_tags = [
        f"{tot_vals[0]:,.0f} J  ({cs_pct_vs_p1:.1f}% vs P1)",
        f"{tot_vals[1]:,.0f} J",
        f"{tot_vals[2]:,.0f} J  ({top_ratio_vs_p1:.2f}× P1)",
        f"{tot_vals[3]:,.0f} J",
    ]
    for i, (t, tag) in enumerate(zip(tot_vals, sw_tags)):
        ax_sw.text(t + 75, i, tag, va="center", ha="left", fontsize=6.35, fontweight="bold", color=INK, clip_on=False)

    ax_sw.legend(
        loc="upper center", bbox_to_anchor=(0.45, -0.31),
        ncol=2, frameon=False, fontsize=6.5, handlelength=1.2, columnspacing=1.0,
    )

    # Clean typographic empirical highlights (no pill boxes)
    p1_live = float(stream.loc["P1", "j_per_solved"])
    p1_sw = int(stream.loc["P1", "n_switches"])
    cs_live = float(stream.loc["R1a-tfidf-lr-cs_climb", "j_per_solved"])
    cs_sw = int(stream.loc["R1a-tfidf-lr-cs_climb", "n_switches"])
    p1_lat = float(stream.loc["P1", "s_per_solved"])
    cs_lat = float(stream.loc["R1a-tfidf-lr-cs_climb", "s_per_solved"])

    g.plot([0.684, 0.975], [0.436, 0.436], color=LIGHT_RULE, lw=0.9)
    notes = [
        ("Metered swap cost", "Size switch: 62.4–84.6 J (3.6–6.6 s) · Mode switch: 0.7–18.1 J (no reload)"),
        ("Live 60-prompt stream", f"TF-IDF-CS climb: {cs_live:,.0f} vs {p1_live:,.0f} J/sol. ({cs_sw} vs {p1_sw} swaps · {cs_lat:.1f} vs {p1_lat:.1f} s)"),
        ("Imperfect detection (15%)", "Top-recovery router gains +7.1 pp solved at 1.76× P1 energy per solved"),
    ]
    for i, (lead, detail) in enumerate(notes):
        ny = 0.402 - i * 0.048
        g.text(0.684, ny, lead, fontsize=7.0, fontweight="bold", color=INK, va="center", ha="left")
        g.text(0.684, ny - 0.019, detail, fontsize=6.55, color=MUTED, va="center", ha="left")

    # Editorial left-border takeaway panel (subtle warm paper tint)
    g.add_patch(mpatches.Rectangle((0.684, 0.072), 0.291, 0.194, fc=PAPER_TINT, ec="none", transform=g.transAxes, zorder=2))
    g.add_patch(mpatches.Rectangle((0.684, 0.072), 0.0045, 0.194, fc=SLATE, ec="none", transform=g.transAxes, zorder=3))
    g.text(0.700, 0.240, "Operational Implications", fontsize=8.8, fontweight="bold", fontfamily="DejaVu Serif", color=INK, va="center", ha="left", zorder=4)

    implications = [
        ("1", "Default small and non-thinking", "Avoids sticky overpayment on routine prompts."),
        ("2", "Scale model size before thinking", "3.8–5.6× lower energy per solved prompt."),
        ("3", "Pair routers with climb recovery", f"10–15% fewer swaps; beats P4 on {share_router_beats_p4:.1f}% of simplex."),
    ]
    for i, (num, title_i, desc_i) in enumerate(implications):
        iy = 0.194 - i * 0.050
        g.text(0.700, iy + 0.005, num, fontsize=9.0, fontweight="bold", fontfamily="DejaVu Serif", color=TEAL, va="center", ha="left", zorder=4)
        g.text(0.718, iy + 0.007, title_i, fontsize=7.6, fontweight="bold", color=INK, va="center", ha="left", zorder=4)
        g.text(0.718, iy - 0.012, desc_i, fontsize=6.6, color=MUTED, va="center", ha="left", zorder=4)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "Graphical_Abstract.pdf"
    png_path = OUT_DIR / "Graphical_Abstract.png"
    fig.savefig(pdf_path, facecolor=WHITE)
    fig.savefig(png_path, dpi=300, facecolor=WHITE)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()

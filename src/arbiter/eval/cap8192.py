"""Counterfactual 8,192-token label table and policy/router recomputation.

Merges base (sample=0, variant='base') generations with 8,192-token reruns
(sample=0, variant='cap8192') so every capped base cell that was rerun receives its
8,192-token correctness, token count, latency, and attributed dynamic GPU energy.
Also supports a scale-matched (calibrated) energy table in which each merged
``cap8192`` rerun's dynamic energy is scaled by the base cell's mean J/output-token,
eliminating cross-runtime/driver energy-scale differences.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from arbiter.eval.labels import LabelTable, build_label_table


def merge_cap_reruns(
    grades: pd.DataFrame,
    energy: pd.DataFrame | None,
    variant: str = "cap8192",
    calibrate_to_base: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, int]]:
    """Return merged (grades, energy, counts) where ``variant`` rows replace matching base rows."""
    base_g = grades[(grades["sample"] == 0) & (grades["variant"] == "base")].copy()
    rerun_g = grades[(grades["sample"] == 0) & (grades["variant"] == variant)].copy()
    keys = ["prompt_id", "tag", "mode", "sample"]

    if rerun_g.duplicated(keys).any():
        raise ValueError(f"duplicate keys in {variant} grades")

    rerun_idx = rerun_g.set_index(keys)
    base_idx = base_g.set_index(keys)
    overlap = base_idx.index.intersection(rerun_idx.index)

    merged_g = base_idx.copy()
    for col in rerun_idx.columns:
        if col != "variant" and col in merged_g.columns:
            merged_g.loc[overlap, col] = rerun_idx.loc[overlap, col]
    merged_g = merged_g.reset_index()

    merged_e: pd.DataFrame | None = None
    n_energy_replaced = 0
    if energy is not None:
        base_e = energy[(energy["sample"] == 0) & (energy["variant"] == "base")].copy()
        rerun_e = energy[(energy["sample"] == 0) & (energy["variant"] == variant)].copy()
        rerun_e = rerun_e[rerun_e["energy_dyn_j"].notna()].copy()
        if rerun_e.duplicated(keys).any():
            raise ValueError(f"duplicate keys in {variant} energy")
        if calibrate_to_base:
            # Compute per-(tag, mode) mean dynamic J per output token on base (0.34.0 / 616.56)
            bg = base_g.merge(
                base_e[[*keys, "energy_dyn_j"]], on=keys, how="inner", validate="one_to_one"
            )
            bg = bg[bg["energy_dyn_j"].notna() & (bg["eval_count"] > 0)]
            j_per_tok = (
                bg.groupby(["tag", "mode"])["energy_dyn_j"].sum()
                / bg.groupby(["tag", "mode"])["eval_count"].sum()
            ).to_dict()
            # Price each merged cap8192 rerun at eval_count_rerun * base_j_per_tok
            rerun_tok = rerun_g.set_index(keys)["eval_count"]
            cal_vals = []
            for row in rerun_e.itertuples():
                k = (row.prompt_id, row.tag, row.mode, row.sample)
                tok = float(rerun_tok.get(k, np.nan))
                rate = j_per_tok.get((row.tag, row.mode), np.nan)
                cal_vals.append(tok * rate if np.isfinite(tok) and np.isfinite(rate) else row.energy_dyn_j)
            rerun_e["energy_dyn_j"] = cal_vals

        re_idx = rerun_e.set_index(keys)
        be_idx = base_e.set_index(keys)
        e_overlap = be_idx.index.intersection(re_idx.index)
        n_energy_replaced = len(e_overlap)
        merged_e_idx = be_idx.copy()
        for col in re_idx.columns:
            if col != "variant" and col in merged_e_idx.columns:
                merged_e_idx.loc[e_overlap, col] = re_idx.loc[e_overlap, col]
        merged_e = merged_e_idx.reset_index()

    counts = {
        "n_base_rows": len(base_g),
        "n_base_capped": int((base_g["done_reason"] == "length").sum()),
        "n_rerun_grades_merged": len(overlap),
        "n_rerun_energy_merged": n_energy_replaced,
    }
    return merged_g, merged_e, counts


def build_cap8192_table(
    grades: pd.DataFrame,
    energy: pd.DataFrame | None,
    price_in: float = 1.0,
    price_out: float = 1.0,
    variant: str = "cap8192",
    calibrate_to_base: bool = False,
) -> tuple[LabelTable, dict[str, int]]:
    """Build the 8,192-token counterfactual LabelTable and return merge counts."""
    mg, me, counts = merge_cap_reruns(
        grades, energy, variant=variant, calibrate_to_base=calibrate_to_base
    )
    table = build_label_table(
        mg, me, sample=0, variant="base", price_in=price_in, price_out=price_out
    )
    return table, counts

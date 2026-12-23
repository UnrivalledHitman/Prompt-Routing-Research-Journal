"""Model-switching cost propagation over prompt sequences and policies.

Computes intra-query and inter-query model-size switching counts, switching energy, and
switching latency across arrival permutations of a prompt sequence, using a measured
4x4 transition matrix over model sizes (0.6b, 1.7b, 4b, 8b).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from arbiter.eval.labels import CELLS
from arbiter.eval.policies import P1, P2, P3, TOP, continuation

SIZES = ("0.6b", "1.7b", "4b", "8b")
CELL_SIZE_IDX = tuple(SIZES.index(size) for size, _ in CELLS)


def realized_ladder(
    success_row: np.ndarray,
    ladder: Sequence[int],
) -> tuple[int, ...]:
    """Return the exact sequence of cells attempted on a prompt under oracle detection."""
    tried: list[int] = []
    for pos, cell in enumerate(ladder):
        tried.append(int(cell))
        if success_row[cell] or pos == len(ladder) - 1:
            break
    return tuple(tried)


def policy_traces(
    success: np.ndarray,
    policy: str,
    routed: np.ndarray | None = None,
    recovery: str = "climb",
) -> list[tuple[int, ...]]:
    """Return the attempted cell tuple per prompt for P1, P2, P3, or a routed policy."""
    n = success.shape[0]
    if policy == "P1":
        return [realized_ladder(success[i], P1) for i in range(n)]
    if policy == "P2":
        return [realized_ladder(success[i], P2) for i in range(n)]
    if policy == "P3":
        return [realized_ladder(success[i], P3) for i in range(n)]
    if policy == "routed":
        if routed is None:
            raise ValueError("routed policy requires routed cell indices")
        traces: list[tuple[int, ...]] = []
        for i in range(n):
            r = int(routed[i])
            if recovery == "top":
                lad = (r,) if r == TOP else (r, TOP)
            elif recovery == "climb":
                lad = continuation(r, P1)
            else:
                raise ValueError(f"unknown recovery {recovery}")
            traces.append(realized_ladder(success[i], lad))
        return traces
    raise ValueError(f"unknown policy {policy}")


def sequence_switch_stats(
    traces: Sequence[tuple[int, ...]],
    order: Sequence[int],
    switch_energy: np.ndarray,
    switch_latency: np.ndarray,
) -> dict[str, float]:
    """Compute exact intra-query and inter-query switches for a given arrival order."""
    intra_switches = 0
    inter_switches = 0
    intra_e = 0.0
    inter_e = 0.0
    intra_t = 0.0
    inter_t = 0.0

    prev_size: int | None = None
    for idx in order:
        trace = traces[idx]
        first_size = CELL_SIZE_IDX[trace[0]]
        if prev_size is not None and prev_size != first_size:
            inter_switches += 1
            inter_e += float(switch_energy[prev_size, first_size])
            inter_t += float(switch_latency[prev_size, first_size])
        cur = first_size
        for cell in trace[1:]:
            nxt = CELL_SIZE_IDX[cell]
            if nxt != cur:
                intra_switches += 1
                intra_e += float(switch_energy[cur, nxt])
                intra_t += float(switch_latency[cur, nxt])
                cur = nxt
        prev_size = cur

    n = len(order)
    return {
        "n_prompts": float(n),
        "intra_switches_per_prompt": intra_switches / n,
        "inter_switches_per_prompt": inter_switches / n,
        "total_switches_per_prompt": (intra_switches + inter_switches) / n,
        "intra_switch_energy_j": intra_e / n,
        "inter_switch_energy_j": inter_e / n,
        "total_switch_energy_j": (intra_e + inter_e) / n,
        "intra_switch_latency_s": intra_t / n,
        "inter_switch_latency_s": inter_t / n,
        "total_switch_latency_s": (intra_t + inter_t) / n,
    }


def propagate_permutations(
    traces: Sequence[tuple[int, ...]],
    switch_energy: np.ndarray,
    switch_latency: np.ndarray,
    n_perms: int = 500,
    seed: int = 20260911,
) -> dict[str, float]:
    """Average switching cost across ``n_perms`` seeded arrival permutations."""
    n = len(traces)
    rng = np.random.default_rng(seed)
    rows = []
    base = np.arange(n)
    for _ in range(n_perms):
        perm = rng.permutation(base)
        rows.append(sequence_switch_stats(traces, perm, switch_energy, switch_latency))
    frame = pd.DataFrame(rows)
    out: dict[str, float] = {}
    for col in frame.columns:
        if col == "n_prompts":
            continue
        out[col] = float(frame[col].mean())
        out[f"{col}_sd"] = float(frame[col].std(ddof=1))
    return out


def build_transition_matrices(matrix_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Convert aggregated switch matrix DataFrame into (4, 4) energy_j and latency_s arrays."""
    e = np.zeros((len(SIZES), len(SIZES)), dtype=float)
    t = np.zeros((len(SIZES), len(SIZES)), dtype=float)
    for row in matrix_df.itertuples():
        if row.from_size == row.to_size:
            continue
        i = SIZES.index(row.from_size)
        j = SIZES.index(row.to_size)
        e[i, j] = float(row.mean_dyn_j)
        t[i, j] = float(row.mean_wall_s)
    return e, t

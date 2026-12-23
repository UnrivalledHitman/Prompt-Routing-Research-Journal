"""Live GPU model-switching benchmark and driver energy-drift sanity check.

Reuses the telemetry, GPU guard, mains-power, and Ollama utilities from
``arbiter.labeling.harness`` and ``arbiter.energy.telemetry``.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import ollama
import pandas as pd
import pynvml

from arbiter.data.corpus import PromptItem, read_corpus
from arbiter.energy.telemetry import TelemetryRecorder, integrate_energy, load_telemetry
from arbiter.eval.labels import CELLS, build_label_table
from arbiter.eval.policies import P1, P3, TOP, continuation
from arbiter.eval.switching import SIZES, realized_ladder
from arbiter.labeling.harness import (
    MODES,
    GpuGuard,
    KeepAwake,
    ac_online,
    cell_seed,
    gpu_placement,
    is_loaded,
    load_config,
    power_contaminated,
    tail_contaminated,
    unload,
    utc_now,
    verify_models,
    wait_for_server,
)
from arbiter.utils.jsonl import append_jsonl

LOGGER = logging.getLogger("arbiter.switching")


def _measure_idle(
    recorder: TelemetryRecorder,
    guard: GpuGuard,
    seconds: float,
    max_util: float,
    max_gap_s: float,
    reason: str,
) -> float:
    """Measure idle GPU board power in watts over ``seconds``."""
    for attempt in range(1, 4):
        guard.raise_if_failed()
        guard.wait_for_mains(reason)
        ac_readings = [ac_online()]
        start = time.perf_counter()
        time.sleep(seconds)
        end = time.perf_counter()
        ac_readings.append(ac_online())
        samples = recorder.window(start, end)
        utils = [s.util_pct for s in samples if s.util_pct is not None]
        powers = [s.power_mw for s in samples if s.power_mw is not None]
        stall_s = recorder.longest_stall_s(start, end)
        on_battery, stalled = power_contaminated(ac_readings, stall_s, max_gap_s)
        util = statistics.fmean(utils) if utils else None
        if not ((util is not None and util > max_util) or on_battery or stalled) or attempt == 3:
            if powers:
                return statistics.fmean(powers) / 1000.0
            raise RuntimeError(f"no power samples during {reason}")
        guard.wait_until_idle(15.0, reason)
    raise AssertionError("unreachable")


def _warmup_one(client: ollama.Client, tag: str, num_ctx: int, keep_alive: str, seed: int) -> None:
    """Load and warm up ``tag`` cleanly."""
    client.chat(
        model=tag,
        messages=[{"role": "user", "content": "Reply with OK."}],
        think=False,
        options={"num_predict": 16, "num_ctx": num_ctx, "seed": seed},
        keep_alive=keep_alive,
    )


def _unload_all(client: ollama.Client, models: Sequence[dict[str, Any]], keep_tag: str | None = None) -> None:
    for m in models:
        if m["tag"] != keep_tag and is_loaded(client, m["tag"]):
            unload(client, m["tag"])


def _integrate_window(
    csv_path: Path,
    start: float,
    end: float,
    baseline_w: float,
) -> tuple[float, float]:
    """Integrate board and dynamic energy (J) over ``[start, end]`` from a telemetry CSV."""
    t, power_w = load_telemetry(csv_path)
    board_j = integrate_energy(t, power_w, start, end)
    dyn_j = board_j - baseline_w * (end - start)
    return float(board_j), float(dyn_j)


def run_driver_drift_check(
    cfg: dict[str, Any],
    client: ollama.Client,
    items: Sequence[PromptItem],
    raw_dir: Path,
    energy_csv: Path,
    grades_csv: Path,
) -> dict[str, Any]:
    """Run 20 pilot prompts on 0.6b & 8b in both modes and compare J/output-token vs driver 616.56."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Pick 5 pilot prompts from each of the 4 families (same prompt_ids & seeds as base sample 0)
    pilot_by_fam: dict[str, list[PromptItem]] = {}
    for it in items:
        if it.subset == "pilot":
            pilot_by_fam.setdefault(it.family, []).append(it)
    chosen: list[PromptItem] = []
    for fam in sorted(pilot_by_fam):
        chosen.extend(pilot_by_fam[fam][:5])

    grades = pd.read_csv(grades_csv)
    energy = pd.read_csv(energy_csv)
    base = grades[(grades["sample"] == 0) & (grades["variant"] == "base")].merge(
        energy[["prompt_id", "tag", "mode", "sample", "variant", "energy_dyn_j", "baseline_w"]],
        on=["prompt_id", "tag", "mode", "sample", "variant"],
        how="inner",
    )

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    tel_path = raw_dir / f"drift_{stamp}.csv"
    recorder = TelemetryRecorder(tel_path, float(cfg["telemetry"]["interval_ms"]) / 1000.0)
    recorder.start()
    guard = GpuGuard(recorder, cfg["gpu_guard"])
    max_util = float(cfg["gpu_guard"]["max_util_pct"])
    max_gap = float(cfg["window"]["max_gap_s"])
    tail_s = float(cfg["window"]["tail_s"])

    rows = []
    try:
        for spec in cfg["models"]:
            if spec["size"] not in ("0.6b", "8b"):
                continue
            tag = spec["tag"]
            _unload_all(client, cfg["models"])
            guard.wait_until_idle(15.0, f"drift load {tag}")
            _warmup_one(client, tag, int(cfg["num_ctx"]), cfg["keep_alive"], int(cfg["seed"]))
            time.sleep(3.0)
            base_w = _measure_idle(recorder, guard, 20.0, max_util, max_gap, f"drift idle {tag}")
            for mode in MODES:
                guard.wait_for_mains(f"drift {tag} {mode}")
                start = time.perf_counter()
                eval_sum = 0
                wall_sum = 0.0
                for it in chosen:
                    seed = cell_seed(int(cfg["seed"]), it.prompt_id, tag, mode, 0, "base")
                    opts = {**cfg["decoding"][mode], "seed": seed, "num_ctx": int(cfg["num_ctx"])}
                    t0 = time.perf_counter()
                    resp = client.chat(
                        model=tag,
                        messages=[{"role": "user", "content": it.text}],
                        think=mode == "think",
                        options=opts,
                        keep_alive=cfg["keep_alive"],
                    )
                    wall_sum += time.perf_counter() - t0
                    eval_sum += resp.eval_count or 0
                time.sleep(tail_s)
                end = time.perf_counter()
                rows.append(
                    {
                        "size": spec["size"],
                        "tag": tag,
                        "mode": mode,
                        "start": start,
                        "end": end,
                        "base_w": base_w,
                        "eval_tokens": eval_sum,
                        "wall_s": wall_sum,
                    }
                )
            unload(client, tag)
    finally:
        time.sleep(1.5)
        recorder.stop()

    chosen_ids = {it.prompt_id for it in chosen}
    summary = []
    for r in rows:
        board_j, dyn_j = _integrate_window(tel_path, r["start"], r["end"], r["base_w"])
        j_tok_new = dyn_j / r["eval_tokens"] if r["eval_tokens"] else float("nan")
        old_sub = base[
            (base["prompt_id"].isin(chosen_ids))
            & (base["size"] == r["size"])
            & (base["mode"] == r["mode"])
        ]
        old_tok = float(old_sub["eval_count"].sum())
        old_dyn = float(old_sub["energy_dyn_j"].sum())
        j_tok_old = old_dyn / old_tok if old_tok else float("nan")
        summary.append(
            {
                "size": r["size"],
                "mode": r["mode"],
                "n_prompts": len(chosen),
                "j_per_token_old_616": j_tok_old,
                "j_per_token_new_621": j_tok_new,
                "ratio_new_over_old": j_tok_new / j_tok_old if j_tok_old else float("nan"),
                "old_tokens": old_tok,
                "new_tokens": r["eval_tokens"],
                "baseline_w_new": r["base_w"],
                "board_j": board_j,
                "dyn_j": dyn_j,
            }
        )
    return {
        "driver": str(pynvml.nvmlSystemGetDriverVersion()),
        "utc": utc_now(),
        "cells": summary,
    }


def run_switch_matrix(
    cfg: dict[str, Any],
    client: ollama.Client,
    raw_dir: Path,
    n_trials: int = 5,
) -> pd.DataFrame:
    """Measure all 12 size transitions (and 4 mode switches) over ``n_trials`` trials each."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    tel_path = raw_dir / f"matrix_{stamp}.csv"
    out_jsonl = raw_dir / "matrix.jsonl"

    models_by_size = {m["size"]: m for m in cfg["models"]}
    recorder = TelemetryRecorder(tel_path, float(cfg["telemetry"]["interval_ms"]) / 1000.0)
    recorder.start()
    guard = GpuGuard(recorder, cfg["gpu_guard"])
    max_util = float(cfg["gpu_guard"]["max_util_pct"])
    max_gap = float(cfg["window"]["max_gap_s"])
    tail_s = float(cfg["window"]["tail_s"])

    # Measure bare idle power (no model loaded) so switching energy includes load overhead above idle.
    _unload_all(client, cfg["models"])
    guard.wait_until_idle(15.0, "switch matrix bare idle")
    bare_idle_w = _measure_idle(recorder, guard, 20.0, max_util, max_gap, "bare idle")

    raw_events: list[dict[str, Any]] = []
    try:
        # 1. All 12 ordered size switches m_i -> m_j (evicting m_i to enforce single-model residency)
        pairs = [(a, b) for a in SIZES for b in SIZES if a != b]
        for trial in range(n_trials):
            for from_size, to_size in pairs:
                from_spec = models_by_size[from_size]
                to_spec = models_by_size[to_size]
                _unload_all(client, cfg["models"])
                guard.wait_until_idle(10.0, f"prime {from_size}")
                _warmup_one(client, from_spec["tag"], int(cfg["num_ctx"]), cfg["keep_alive"], int(cfg["seed"]))
                guard.wait_until_idle(5.0, f"ready {from_size}->{to_size}")
                guard.wait_for_mains(f"switch {from_size}->{to_size}")

                t_start = time.perf_counter()
                unload(client, from_spec["tag"])
                resp = client.chat(
                    model=to_spec["tag"],
                    messages=[{"role": "user", "content": "Reply with OK."}],
                    think=False,
                    options={"num_predict": 1, "num_ctx": int(cfg["num_ctx"]), "seed": int(cfg["seed"])},
                    keep_alive=cfg["keep_alive"],
                )
                t_gen_end = time.perf_counter()
                time.sleep(tail_s)
                t_end = time.perf_counter()

                placement = gpu_placement(client, to_spec["tag"])
                stall_s = recorder.longest_stall_s(t_start, t_end)
                tail_samples = recorder.window(t_end - 2.0, t_end)
                busy, tail_util = tail_contaminated(tail_samples, max_util)
                ev = {
                    "kind": "size_switch",
                    "trial": trial,
                    "from_size": from_size,
                    "to_size": to_size,
                    "start_perf": t_start,
                    "gen_end_perf": t_gen_end,
                    "end_perf": t_end,
                    "wall_s": t_gen_end - t_start,
                    "load_duration_s": (getattr(resp, "load_duration", 0) or 0) * 1e-9,
                    "total_duration_s": (getattr(resp, "total_duration", 0) or 0) * 1e-9,
                    "placement": placement,
                    "bare_idle_w": bare_idle_w,
                    "stall_s": stall_s,
                    "tail_util": tail_util,
                    "contaminated": busy or stall_s > max_gap,
                    "timestamp_utc": utc_now(),
                }
                raw_events.append(ev)

        # 2. Mode switches within each size (no_think -> think and think -> no_think, 1 token)
        for trial in range(n_trials):
            for size in SIZES:
                spec = models_by_size[size]
                _unload_all(client, cfg["models"])
                guard.wait_until_idle(10.0, f"mode switch {size}")
                _warmup_one(client, spec["tag"], int(cfg["num_ctx"]), cfg["keep_alive"], int(cfg["seed"]))
                for mode in ("think", "no_think"):
                    guard.wait_until_idle(5.0, f"mode {size} {mode}")
                    t_start = time.perf_counter()
                    resp = client.chat(
                        model=spec["tag"],
                        messages=[{"role": "user", "content": "Reply with OK."}],
                        think=(mode == "think"),
                        options={"num_predict": 1, "num_ctx": int(cfg["num_ctx"]), "seed": int(cfg["seed"])},
                        keep_alive=cfg["keep_alive"],
                    )
                    t_gen_end = time.perf_counter()
                    time.sleep(tail_s)
                    t_end = time.perf_counter()
                    raw_events.append(
                        {
                            "kind": "mode_switch",
                            "trial": trial,
                            "from_size": size,
                            "to_size": size,
                            "to_mode": mode,
                            "start_perf": t_start,
                            "gen_end_perf": t_gen_end,
                            "end_perf": t_end,
                            "wall_s": t_gen_end - t_start,
                            "load_duration_s": (getattr(resp, "load_duration", 0) or 0) * 1e-9,
                            "total_duration_s": (getattr(resp, "total_duration", 0) or 0) * 1e-9,
                            "placement": gpu_placement(client, spec["tag"]),
                            "bare_idle_w": bare_idle_w,
                            "stall_s": recorder.longest_stall_s(t_start, t_end),
                            "contaminated": False,
                            "timestamp_utc": utc_now(),
                        }
                    )
        _unload_all(client, cfg["models"])
    finally:
        time.sleep(1.5)
        recorder.stop()

    t_arr, p_arr = load_telemetry(tel_path)
    for ev in raw_events:
        board_j = integrate_energy(t_arr, p_arr, ev["start_perf"], ev["end_perf"])
        dyn_j = board_j - ev["bare_idle_w"] * (ev["end_perf"] - ev["start_perf"])
        ev["board_j"] = float(board_j)
        ev["dyn_j"] = float(max(0.0, dyn_j))
    append_jsonl(out_jsonl, raw_events)

    df = pd.DataFrame(raw_events)
    clean = df[~df["contaminated"]].copy()
    agg = (
        clean.groupby(["kind", "from_size", "to_size"], as_index=False)
        .agg(
            n_trials=("dyn_j", "count"),
            mean_dyn_j=("dyn_j", "mean"),
            std_dyn_j=("dyn_j", "std"),
            median_dyn_j=("dyn_j", "median"),
            mean_board_j=("board_j", "mean"),
            mean_wall_s=("wall_s", "mean"),
            std_wall_s=("wall_s", "std"),
            mean_load_s=("load_duration_s", "mean"),
        )
    )
    return agg


def select_stream_prompts(splits_csv: Path, corpus_path: Path, n_per_family: int = 20, seed: int = 20260911) -> list[PromptItem]:
    """Select 60 stratified test-split prompts in deterministic arrival order."""
    splits = pd.read_csv(splits_csv)
    test_ids = set(splits.loc[splits["split"] == "test", "prompt_id"])
    items = [it for it in read_corpus(corpus_path) if it.prompt_id in test_ids]
    rng = np.random.default_rng(seed)
    by_fam: dict[str, list[PromptItem]] = {}
    for it in sorted(items, key=lambda x: x.prompt_id):
        by_fam.setdefault(it.family, []).append(it)
    chosen: list[PromptItem] = []
    for fam in sorted(by_fam):
        idx = rng.permutation(len(by_fam[fam]))[:n_per_family]
        chosen.extend(by_fam[fam][int(i)] for i in idx)
    order = rng.permutation(len(chosen))
    return [chosen[int(i)] for i in order]


def run_live_stream(
    cfg: dict[str, Any],
    client: ollama.Client,
    stream_items: Sequence[PromptItem],
    policy_traces_map: dict[str, list[tuple[int, ...]]],
    raw_dir: Path,
) -> pd.DataFrame:
    """Replay the 60-prompt arrival stream live under NVML metering for each policy."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    tel_path = raw_dir / f"stream_{stamp}.csv"
    out_jsonl = raw_dir / "stream.jsonl"

    models_by_size = {m["size"]: m for m in cfg["models"]}
    recorder = TelemetryRecorder(tel_path, float(cfg["telemetry"]["interval_ms"]) / 1000.0)
    recorder.start()
    guard = GpuGuard(recorder, cfg["gpu_guard"])
    max_util = float(cfg["gpu_guard"]["max_util_pct"])
    max_gap = float(cfg["window"]["max_gap_s"])
    tail_s = float(cfg["window"]["tail_s"])

    _unload_all(client, cfg["models"])
    guard.wait_until_idle(15.0, "stream bare idle")
    bare_idle_w = _measure_idle(recorder, guard, 20.0, max_util, max_gap, "stream bare idle")

    policy_rows: list[dict[str, Any]] = []
    try:
        for policy_name, traces in policy_traces_map.items():
            _unload_all(client, cfg["models"])
            guard.wait_until_idle(15.0, f"stream start {policy_name}")
            guard.wait_for_mains(f"stream {policy_name}")

            current_size: str | None = None
            n_switches = 0
            n_requests = 0
            t_start = time.perf_counter()

            for item, trace in zip(stream_items, traces, strict=True):
                for cell_idx in trace:
                    size, mode = CELLS[cell_idx]
                    spec = models_by_size[size]
                    tag = spec["tag"]
                    if current_size is not None and current_size != size:
                        unload(client, models_by_size[current_size]["tag"])
                        n_switches += 1
                    current_size = size
                    seed = cell_seed(int(cfg["seed"]), item.prompt_id, tag, mode, 0, "base")
                    opts = {**cfg["decoding"][mode], "seed": seed, "num_ctx": int(cfg["num_ctx"])}
                    client.chat(
                        model=tag,
                        messages=[{"role": "user", "content": item.text}],
                        think=(mode == "think"),
                        options=opts,
                        keep_alive=cfg["keep_alive"],
                    )
                    n_requests += 1

            t_gen_end = time.perf_counter()
            time.sleep(tail_s)
            t_end = time.perf_counter()
            stall_s = recorder.longest_stall_s(t_start, t_end)
            tail_samples = recorder.window(t_end - 2.0, t_end)
            busy, tail_util = tail_contaminated(tail_samples, max_util)
            ev = {
                "policy": policy_name,
                "n_prompts": len(stream_items),
                "n_requests": n_requests,
                "n_switches": n_switches,
                "start_perf": t_start,
                "gen_end_perf": t_gen_end,
                "end_perf": t_end,
                "wall_s": t_gen_end - t_start,
                "bare_idle_w": bare_idle_w,
                "stall_s": stall_s,
                "tail_util": tail_util,
                "contaminated": busy or stall_s > max_gap,
                "timestamp_utc": utc_now(),
            }
            policy_rows.append(ev)
            LOGGER.info(
                "stream %s: %d reqs, %d switches, %.1f s",
                policy_name,
                n_requests,
                n_switches,
                ev["wall_s"],
            )
        _unload_all(client, cfg["models"])
    finally:
        time.sleep(1.5)
        recorder.stop()

    t_arr, p_arr = load_telemetry(tel_path)
    for ev in policy_rows:
        board_j = integrate_energy(t_arr, p_arr, ev["start_perf"], ev["end_perf"])
        dyn_j = board_j - ev["bare_idle_w"] * (ev["end_perf"] - ev["start_perf"])
        ev["board_j"] = float(board_j)
        ev["dyn_j"] = float(dyn_j)
    append_jsonl(out_jsonl, policy_rows)
    return pd.DataFrame(policy_rows)

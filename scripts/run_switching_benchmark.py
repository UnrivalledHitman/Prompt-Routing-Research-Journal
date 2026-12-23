"""Run live model-switching benchmark and driver energy-drift check on Ollama + NVML.

Usage::

    python scripts/run_switching_benchmark.py --trials 5 --stream-per-family 20
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import ollama  # noqa: E402
import pandas as pd  # noqa: E402
import pynvml  # noqa: E402
import yaml  # noqa: E402

from arbiter.data.corpus import read_corpus  # noqa: E402
from arbiter.eval import analysis  # noqa: E402
from arbiter.eval.labels import build_label_table, cstar_cost, minimum_sufficient  # noqa: E402
from arbiter.eval.policies import ORACLE, select_cells  # noqa: E402
from arbiter.eval.routing import choose_tau, mean_cell_cost, sweep  # noqa: E402
from arbiter.eval.switching import policy_traces  # noqa: E402
from arbiter.labeling.harness import load_config, verify_models, wait_for_server  # noqa: E402
from arbiter.labeling.switching import (  # noqa: E402
    run_driver_drift_check,
    run_live_stream,
    run_switch_matrix,
    select_stream_prompts,
)
from arbiter.routers.classical import TfidfRouter  # noqa: E402
from arbiter.utils.power import KeepAwake  # noqa: E402

LOGGER = logging.getLogger("arbiter.run_switching")


def build_stream_policy_traces(
    stream_ids: list[str],
    cfg_analysis: dict,
) -> tuple[dict[str, list[tuple[int, ...]]], dict[str, float]]:
    """Compute exact P3, P1, TF-IDF+LR (top) and TF-IDF+LR-CS (climb) traces for the 60 stream prompts."""
    grades = pd.read_csv(REPO_ROOT / "results/processed/grades_labelling.csv")
    energy = pd.read_csv(REPO_ROOT / "results/processed/energy_labelling.csv")
    splits = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/splits.csv")
    routers_test = pd.read_csv(REPO_ROOT / "results/processed/analysis/final/routers_test.csv")

    table_all = build_label_table(grades, energy, **cfg_analysis["token_prices"]["primary"])
    gradable = table_all.prompts["prompt_id"].isin(splits["prompt_id"]).to_numpy()
    table_all = table_all.take(gradable)
    items = {item.prompt_id: item.text for item in read_corpus(REPO_ROOT / cfg_analysis["corpus"])}

    parts = {}
    for name in ("train", "val", "test"):
        sub = table_all.take((splits["split"] == name).to_numpy())
        parts[name] = analysis.Split(sub, [items[p] for p in sub.prompts["prompt_id"]])

    rcfg = cfg_analysis["routers"]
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

    mean_cost = mean_cell_cost(parts["train"].table.costs["energy_j"])
    pos = {pid: i for i, pid in enumerate(parts["test"].table.prompts["prompt_id"])}
    idx = np.array([pos[pid] for pid in stream_ids], dtype=int)
    stream_success = parts["test"].table.success[idx]

    traces: dict[str, list[tuple[int, ...]]] = {
        "P3": policy_traces(stream_success, "P3"),
        "P1": policy_traces(stream_success, "P1"),
    }
    solved_rates: dict[str, float] = {
        "P3": float(np.mean([stream_success[i, tr[-1]] for i, tr in enumerate(traces["P3"])])),
        "P1": float(np.mean([stream_success[i, tr[-1]] for i, tr in enumerate(traces["P1"])])),
    }

    for r_name, cs, rec in (
        ("R1a-tfidf-lr", False, "top"),
        ("R1a-tfidf-lr-cs", True, "climb"),
    ):
        spec = analysis.RouterSpec(r_name, "R1", TfidfRouter, c_grid, cost_sensitive=cs)
        params, _ = analysis.select_params(spec, parts["train"], parts["val"], settings)
        router = analysis.fit_router(spec, params, 0, parts["train"], "energy_j")
        tau = float(
            routers_test[
                (routers_test["router"] == r_name)
                & (routers_test["unit"] == "energy_j")
                & (routers_test["recovery"] == rec)
                & (routers_test["detection"] == "oracle")
                & (routers_test["seed"] == 0)
            ]["tau"].iloc[0]
        )
        p_test = router.predict_proba(parts["test"].texts)
        routed_all = select_cells(p_test, mean_cost, tau)
        routed_stream = routed_all[idx]
        key = f"{r_name}_{rec}"
        traces[key] = policy_traces(stream_success, "routed", routed=routed_stream, recovery=rec)
        solved_rates[key] = float(
            np.mean([stream_success[i, tr[-1]] for i, tr in enumerate(traces[key])])
        )
    return traces, solved_rates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--stream-per-family", type=int, default=20)
    parser.add_argument("--skip-drift", action="store_true")
    parser.add_argument("--skip-matrix", action="store_true")
    parser.add_argument("--skip-stream", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s"
    )
    cfg = load_config(REPO_ROOT / "configs/labelling.yaml")
    cfg_analysis = yaml.safe_load((REPO_ROOT / "configs/analysis.yaml").read_text(encoding="utf-8"))
    raw_dir = REPO_ROOT / "results/raw/switching"
    raw_dir.mkdir(parents=True, exist_ok=True)

    client = ollama.Client(host=cfg["ollama_host"], timeout=cfg["request_timeout_s"])
    wait_for_server(client, cfg["server"])
    _, problems = verify_models(cfg, client)
    if problems:
        raise RuntimeError("model verification failed:\n  " + "\n  ".join(problems))

    pynvml.nvmlInit()
    try:
        with KeepAwake():
            if not args.skip_drift:
                items = read_corpus(REPO_ROOT / cfg["corpus"])
                drift = run_driver_drift_check(
                    cfg,
                    client,
                    items,
                    raw_dir,
                    REPO_ROOT / "results/processed/energy_labelling.csv",
                    REPO_ROOT / "results/processed/grades_labelling.csv",
                )
                (REPO_ROOT / "results/processed/driver_621_drift.json").write_text(
                    json.dumps(drift, indent=2), encoding="utf-8"
                )
                LOGGER.info("wrote driver_621_drift.json")

            if not args.skip_matrix:
                mat = run_switch_matrix(cfg, client, raw_dir, n_trials=args.trials)
                mat.to_csv(
                    REPO_ROOT / "results/processed/switching_matrix.csv",
                    index=False,
                    float_format="%.6g",
                )
                LOGGER.info("wrote switching_matrix.csv")

            if not args.skip_stream:
                stream_items = select_stream_prompts(
                    REPO_ROOT / "results/processed/analysis/final/splits.csv",
                    REPO_ROOT / cfg["corpus"],
                    n_per_family=args.stream_per_family,
                )
                traces, solved_rates = build_stream_policy_traces(
                    [it.prompt_id for it in stream_items], cfg_analysis
                )
                stream_df = run_live_stream(cfg, client, stream_items, traces, raw_dir)
                stream_df["solved_rate"] = stream_df["policy"].map(solved_rates)
                stream_df["j_per_solved"] = stream_df["dyn_j"] / (
                    stream_df["n_prompts"] * stream_df["solved_rate"]
                )
                stream_df["s_per_solved"] = stream_df["wall_s"] / (
                    stream_df["n_prompts"] * stream_df["solved_rate"]
                )
                stream_df.to_csv(
                    REPO_ROOT / "results/processed/switching_stream.csv",
                    index=False,
                    float_format="%.6g",
                )
                LOGGER.info("wrote switching_stream.csv")
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()

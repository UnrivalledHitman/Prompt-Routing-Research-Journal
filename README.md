# Scale Before You Think

Experimental harness, energy telemetry, routing baselines, and analysis code
for **Scale Before You Think: Energy Costs of Manual Model and Reasoning-Mode
Selection in Tiered LLM Services**.

This `main` branch contains the codebase, configurations, processed analysis
outputs, and unit tests. Journal-specific LaTeX manuscript sources live on
dedicated branches (such as `paper/jpdc` and `paper/fgcs`).

## Requirements

- **Python** `>=3.11,<3.12`
- **`uv`** for dependency management (see `pyproject.toml` and `uv.lock`)
- **NVIDIA GPU with NVML** (`nvidia-ml-py`) for board-power telemetry runs
- **Ollama** for serving local quantized Qwen3 model tiers

## Repository Structure

```text
configs/            YAML configs for corpus, labelling, public/hosted arms, and analysis
results/processed/  Processed CSV/JSON tables and analysis outputs
scripts/            End-to-end experiment, telemetry, evaluation, and plotting scripts
src/arbiter/
  data/             Stratified corpus construction
  energy/           NVML telemetry, energy attribution, and carbon accounting
  eval/             Grading, policies, cascades, routing, sensitivity, switching, cap8192
  hosted/           Hosted reasoning-effort batching and pricing
  labeling/         Local model labelling harness and switching benchmark runner
  routers/          Classical, neural/encoder, and LLM routers
  utils/            JSONL and power utilities
tests/              Pytest unit test suite
```

## Quickstart

Install dependencies (including dev tools) and run the test suite:

```powershell
uv sync --extra dev
.\.venv\Scripts\pytest.exe -q
```

## Key Analysis Scripts

- `scripts/build_corpus.py` — Build the stratified evaluation corpus.
- `scripts/run_labelling.py` / `scripts/grade_labelling.py` — Run and grade the local 8-cell Qwen3 grid with NVML power metering.
- `scripts/run_analysis.py` — Compute cell statistics, escalation-tax policies, mode signatures, and router comparisons.
- `scripts/run_p4_sensitivity.py` — Sensitivity sweep across P4 starting distributions (archetypes, mix, skew, Dirichlet draws).
- `scripts/verify_lemma3_and_examples.py` — Exact decomposition verifying Lemma 3.
- `scripts/run_switching_benchmark.py` / `scripts/analyze_switching.py` — Measure 4x4 model/mode swap overhead and sequential stream energy.
- `scripts/analyze_cap8192_full.py` — Analyze the complete 918-run 8,192-token thinking-budget counterfactual.
- `scripts/make_figures.py` / `scripts/make_tables.py` / `scripts/make_graphical_abstract.py` — Regenerate publication figures, tables, and the graphical abstract.

# NeuroRoute

NeuroRoute is an adaptive AI inference system for hackathon challenge **SNH-AI-02**. It builds an execution graph for each query, selects a model tier, and adds retrieval, arithmetic, or verification when the route calls for it. It tracks cost and latency across attempts and stops scheduling work when the budget is exhausted.

## Inference pipeline

```text
Input → Complexity Estimator → Model/Tool Graph Generation → Execution
      → Confidence Check → Escalation or Termination
```

The estimator can use a prompted model, local heuristics, or a trained classifier. Retrieval uses a local MiniLM and FAISS index. Model calls share one cache and telemetry wrapper. Low-risk answers stop requesting extra confidence samples once they reach their configured threshold.

## Replay deployment

Use Python 3.11. From the repository root on Windows PowerShell, run these commands.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

For hosted Replay, install `requirements.txt` and set `app/streamlit_app.py` as the entry point. Replay, saved Compare, and Results use bundled files and work without provider credentials or an embedding index. `pip install .[dashboard]` installs the same dashboard dependency set.

## Live and development setup

Install the full dependencies into the project's virtual environment for Live mode, index rebuilding, benchmark commands, and development checks.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-full.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\python.exe -m bench.probe_large --help
.\.venv\Scripts\python.exe -m bench.run_bench --help
```

The tests run offline without API credentials. Set `NEUROROUTE_MOCK=1` in `.env` or your shell to use deterministic mock responses. The client caches responses in `data/cache/` and retains the original tokens, latency, and cost on a cache hit. Live uses the estimator in `config/settings.yaml`. Set the provider variables named in `config/models.yaml` in the environment, `.env`, or a local `.streamlit/secrets.toml` based on `.streamlit/secrets.toml.example`. The image and audio upload demonstrates the modality routing decision.

### Demo walkthrough

1. In **Workbench → Replay**, click **Direct answer**. Show the answer, confidence samples, and confidence-based stop.
2. Click **With retrieval** and open **Retrieved evidence**. In **Compare**, use the same Cedar Harbor run to compare the boarding location across systems.
3. Back in **Workbench → Replay**, click **Escalation**. Switch from **Initial plan** to **Escalation 1**. Show the added retrieval node and the cost-budget stop.
4. In **Results**, compare the original rescored run with the frozen v2 evaluation. The v2 charts and cost projections open by default. The replay queries come from earlier recorded demo runs.

## Evaluation

The benchmark runs NeuroRoute alongside always-small, always-large, and a fixed retrieval-plus-medium pipeline on the same labeled items. Plans and call telemetry are recorded in `results/raw/`. Reports include accuracy, cost, latency, calibration, and stop reasons. See the [benchmark commands](bench/README.md), the [document policy training comparison](results/document-routing-2026-12-08/training.md), the [full test evaluation](results/document-routing-2026-12-08/summary.md), and the [original rescored summary](results/summary.md).

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/neuroroute/` | Core package, including `estimator/` and `nodes/` |
| `app/` | Application entry points |
| `config/` | Model registry, prices, and routing settings |
| `data/` | Example and benchmark inputs |
| `bench/` | Benchmark and reporting scripts |
| `results/` | Raw logs, saved traces, and generated reports |
| `tests/` | Automated tests |

Before connecting a provider, check the tiers and prices in `config/models.yaml`. Process environment variables take precedence over `.env` values. Git ignores local credentials and caches. The project rules are in [AGENTS.md](AGENTS.md).

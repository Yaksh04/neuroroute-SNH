# NeuroRoute

NeuroRoute is an adaptive AI inference system for hackathon challenge **SNH-AI-02**. It builds an execution graph for each query, selects a model tier, and adds retrieval, arithmetic, or verification when the route calls for it. It tracks cost and latency across attempts and stops scheduling work when the budget is exhausted.

## Inference pipeline

```text
Input → Complexity Estimator → Model/Tool Graph Generation → Execution
      → Confidence Check → Escalation or Termination
```

The estimator can use a prompted model, local heuristics, or a trained classifier. Retrieval uses a local MiniLM and FAISS index. Model calls share one cache and telemetry wrapper. Low-risk answers stop requesting extra confidence samples once they reach their configured threshold.

## Development setup

Use Python 3.11. From the repository root on Windows PowerShell, run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check .
```

Use the virtual environment's Python from the repository root. Benchmark entry points use module names.

```powershell
.\.venv\Scripts\python.exe -m bench.probe_large --help
.\.venv\Scripts\python.exe -m bench.run_bench --help
```

The tests run offline without API credentials. Set `NEUROROUTE_MOCK=1` in `.env` or your shell before creating an `LLMClient` to use deterministic mock responses. The client caches responses in `data/cache/`. Cache hits retain the original tokens, latency, and cost with `cached=True`.

## Streamlit dashboard

After installing the requirements, launch the dashboard from the repository root.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Replay opens saved runs from `results/` without API keys. Use Compare for the four-system view and Results for benchmark charts and cost projections. Live mode uses the estimator in `config/settings.yaml` and the provider variables named in `config/models.yaml`, set in the process environment, `.env`, or `.streamlit/secrets.toml`. The optional image and audio upload passes the file type to a demo node.

### Demo walkthrough

1. In **Workbench → Replay**, choose the saved question about the capital of France. Show the direct answer, confidence samples, and confidence-based stop.
2. In **Compare → Replay**, choose the Cedar Harbor bus question. Inspect the retrieval node and compare the boarding location with the two direct-model answers.
3. Back in **Workbench → Replay**, select the eight-digit integers question. Switch from **Initial plan** to **Escalation 1**. Show the added retrieval node and the cost-budget stop.
4. In **Results**, pick `document-routing-2026-12-08` for the full test evaluation of the configuration in `selected.yaml`. The replay queries come from earlier recorded demo runs.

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

Before connecting a provider, check the tiers and prices in `config/models.yaml`, then copy `.env.example` to `.env` and set the required variables. Process environment variables take precedence over `.env` values. Git ignores `.env`. The project rules are in [AGENTS.md](AGENTS.md).

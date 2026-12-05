# NeuroRoute

NeuroRoute is an adaptive AI inference system for hackathon challenge **SNH-AI-02**. It is designed to build an execution graph for each input, choosing a model, deciding whether to use retrieval, tools, a verifier, or vision or audio processing, and setting a budget and stopping criteria.

The repository currently contains the shared data types, model registry, token cost calculation, and cached LLM client. The inference pipeline and benchmarks are planned.

## Planned pipeline

```text
Input → Complexity Estimator → Model/Tool Graph Generation → Execution
      → Confidence Check → Escalation or Termination
```

The hackathon demo will use at least three computational components and show dynamic routing, confidence estimation, cost and latency tracking, and automatic escalation. Benchmarks will compare NeuroRoute with a fixed pipeline. Raw benchmark outputs will be stored as JSONL in `results/`, and scripts will generate tables and charts from those logs.

## Development setup

Use Python 3.11. From the repository root on Windows PowerShell, run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\ruff.exe check .
```

The tests run offline without API credentials. Set `NEUROROUTE_MOCK=1` in `.env` or your shell before creating an `LLMClient` to use deterministic mock responses. The client caches responses in `data/cache/`. Cache hits retain the original tokens, latency, and cost with `cached=True`.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/neuroroute/` | Core package, including `estimator/` and `nodes/` |
| `app/` | Application entry points |
| `config/` | Model registry with placeholder provider settings and prices |
| `data/` | Example and benchmark inputs |
| `bench/` | Benchmark and reporting scripts |
| `results/` | Raw JSONL benchmark logs |
| `tests/` | Automated tests |

Before connecting a provider, replace the placeholders in `config/models.yaml`, then copy `.env.example` to `.env` and fill in the required settings locally. Process environment variables take precedence over `.env` values. Git ignores `.env`. The project rules are in [AGENTS.md](AGENTS.md).

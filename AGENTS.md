# NeuroRoute (SNH-AI-02)

## Goal

For every input, dynamically generate an execution graph that selects the model, decides whether to use retrieval, a tool, a verifier, or vision or audio processing, and sets the budget and stopping criteria. Run the graph, check confidence, and automatically escalate or terminate.

```text
Input -> Complexity Estimator -> Model/Tool Graph Generation -> Execution -> Confidence Check -> Escalation/Termination
```

## Hackathon requirements

- Demonstrate at least three computational components, dynamic routing, confidence estimation, cost and latency tracking, and automatic escalation.
- Show measurable improvement over a fixed pipeline.

## Development rules

- Use Python 3.11, type hints, dataclasses or Pydantic, pytest, and Ruff.
- Read model names and prices from `config/models.yaml` and API keys from `.env`. Never hardcode them.
- Route every LLM call through one wrapper that records token usage, latency, and cost. The wrapper must support response caching and a mock mode so tests run offline.
- Write raw benchmark outputs as JSONL logs in `results/`. Regenerate all tables and charts by script from those logs. Never hand-write or hardcode result numbers.
- Keep functions small and readable. The project owner must be able to explain all of the code.

## After each task

Run pytest and Ruff, give a short summary listing the files changed, then stop and wait for the next instruction. Work only on tasks the project owner requests.

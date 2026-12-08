# NeuroRoute

[Open the deployed NeuroRoute demo](https://neuroroute-snh.streamlit.app/)

An LLM-backed assistant can become expensive when every query goes through the same inference pipeline. A simple factual question, a document lookup, and a math problem benefit from different work. NeuroRoute, built for **SNH-AI-02**, chooses a model and supporting steps for each query, measures cost and latency, and decides whether to escalate or return an answer.

## Architecture

```mermaid
flowchart LR
    Input([Query and optional attachment]) --> Estimator[Estimate difficulty, risk, and modality]
    Estimator --> Planner[Generate an execution graph and budget]
    Planner --> Execute[Execute nodes in dependency order]
    Execute --> Check{Check confidence, failures, and budget}
    Check -->|Another attempt is warranted| Escalate[Revise the graph]
    Escalate --> Execute
    Check -->|Stop criteria met| Stop([Return best available answer and trace])
```

## Problem-statement decisions

| Decision | Module and function | Behavior |
| --- | --- | --- |
| Which model | [planner.py](src/neuroroute/planner.py) `generate_plan`, `_answer_tier` | Select a tier from estimated difficulty and the configured limits. |
| Whether to retrieve | [planner.py](src/neuroroute/planner.py) `generate_plan` and [orchestrator.py](src/neuroroute/orchestrator.py) `_probe_retrieval`, `_escalate` | Add retrieval when the estimator requests it or a relevant probe supports escalation. |
| Whether to use vision or audio | [features.py](src/neuroroute/estimator/features.py) `_attachment_modality` and [planner.py](src/neuroroute/planner.py) `generate_plan` | Select an image or audio placeholder from the input modality. |
| Whether to use an external tool | [planner.py](src/neuroroute/planner.py) `generate_plan` and [calculator_node.py](src/neuroroute/nodes/calculator_node.py) `CalculatorNode.run` | Add a safe local arithmetic tool when the estimator requests it. |
| Whether to verify | [planner.py](src/neuroroute/planner.py) `generate_plan` and [orchestrator.py](src/neuroroute/orchestrator.py) `_escalate` | Schedule verification by risk, difficulty, or the escalation policy. |
| How much to spend | [planner.py](src/neuroroute/planner.py) `generate_plan` and [executor.py](src/neuroroute/executor.py) `_budget_stop_reason` | Set and enforce cost, latency, and escalation limits. |
| When to stop | [confidence.py](src/neuroroute/confidence.py) `combine_confidence` and [orchestrator.py](src/neuroroute/orchestrator.py) `_stop_reason` | Combine observed confidence signals and check the risk threshold, budget, answer stability, and escalation cap. |

The vision and audio route is a decision-only demo. No vision or audio model is attached.

## Results

The table is copied from [docs/results_table.md](docs/results_table.md). The source reports are [v1 rescored](results/summary.md) and [v2 frozen](results/document-routing-2026-12-08/summary.md). Fixed pipeline always runs retrieval plus the medium model.

<!-- results-table:start -->

| Run | System | Accuracy | Mean cost per query | P95 latency | Total tokens |
| --- | --- | --- | --- | --- | --- |
| v1 rescored | Always small | 68.3% (41/60) | $0.000166 | 31.698 s | 34,665 |
| v1 rescored | Always large | 48.3% (29/60) | $0.000280 | 24.714 s | 11,264 |
| v1 rescored | Fixed pipeline | 90.0% (54/60) | $0.000260 | 20.209 s | 39,189 |
| v1 rescored | NeuroRoute | 78.3% (47/60) | $0.000350 | 29.735 s | 85,624 |
| v2 frozen | Always small | 70.0% (42/60) | $0.000145 | 3.671 s | 30,924 |
| v2 frozen | Always large | 63.3% (38/60) | $0.000409 | 1.439 s | 14,494 |
| v2 frozen | Fixed pipeline | 91.7% (55/60) | $0.000283 | 2.706 s | 41,960 |
| v2 frozen | NeuroRoute | 90.0% (54/60) | $0.000222 | 4.586 s | 45,147 |

<!-- results-table:end -->

<!-- result-summary:start -->

Each system ran on the same 60 test items. In v2, NeuroRoute reached comparable accuracy at lower mean cost than the fixed pipeline. Its p95 latency was higher, and it used more total tokens.

<!-- result-summary:end -->

## What we found and fixed

<!-- findings:start -->

- **Estimator-call stalls dominated v1 failures.** In 10/13 incorrect NeuroRoute runs, the estimator consumed the latency budget before any execution node ran. The v1 telemetry could not separate provider request time from backoff. [V1 diagnostics](results/diagnostics.md)
- **ARC digit labels skewed scoring.** The corrected scorer maps digits `1` through `4` to `A` through `D`. Rescoring changed 4 system-item verdicts on 1 item. [Rescored v1 log](results/raw/live-test-2026-12-06.rescored.jsonl)
- **Large-tier output order mattered.** On the same training questions, large scored 5/15 with answer-first output and 11/15 with reasoning-first output. Small scored 15/15 with its current schema. The large tier serves as a baseline and can verify answers. The escalation ladder caps answer generation at medium because large still trailed small in this probe. [Schema probe](results/probe_large.jsonl) · [Frozen settings](results/document-routing-2026-12-08/selected.yaml)
- **Budget checks separate retry sleep from execution time.** With `budget_excludes_backoff` enabled, the executor uses measured latency excluding recorded backoff when enforcing the cap. Wall-clock latency is still logged for user-facing comparisons. [Executor](src/neuroroute/executor.py)

<!-- findings:end -->

## Limitations

<!-- sample-limit:start -->

- **Small evaluation.** The 60-item test set gives a limited view of quality and tail latency.

<!-- sample-limit:end -->

- **Source dependence.** The retrieval-only classifier's accuracy varies with dataset identity. The source holdouts below use merged route labels and separately train on the two retained sources. [Estimator report](results/estimator_report.md)

<!-- holdout-results:start -->

| Held-out source | Five-fold CV | CV by retained source | Held-out accuracy | Held-out majority |
| --- | --- | --- | --- | --- |
| arc_easy | 93.3% (56/60) | gsm8k 96.7%, squad 90.0% | 86.7% (26/30) | 100.0% |
| squad | 98.3% (59/60) | arc_easy 100.0%, gsm8k 96.7% | 10.0% (3/30) | 10.0% |
| gsm8k | 91.7% (55/60) | arc_easy 96.7%, squad 86.7% | 96.7% (29/30) | 96.7% |

<!-- holdout-results:end -->

<!-- sensitivity:start -->

- **Sensitivity check.** The questionable GSM8K gold label `gsm8k-1309` stays in the main table. The listed amounts sum to 2180. The supplied gold answer is 2280. Excluding just that item, v1 gives NeuroRoute 47/59 versus Fixed pipeline 54/59 and v2 gives NeuroRoute 54/59 versus Fixed pipeline 55/59. [V1 sensitivity report](results/summary.md#sensitivity-analysis)

<!-- sensitivity:end -->

- **Provider limits.** Free-tier rate limits and retries affect observed wall-clock latency.
- **Estimator configuration.** Live defaults to the prompted estimator, while the frozen v2 evaluation used the fast estimator. Replay is the reference demo. [Live settings](config/settings.yaml) · [Frozen settings](results/document-routing-2026-12-08/selected.yaml)

## Third-party models, APIs and datasets

This inventory covers the configured models, inference provider, datasets, and direct project dependencies. Model licenses cover the published weights. Access to hosted inference follows the provider terms in the table.

| Model, API, dataset, or library | Purpose | License |
| --- | --- | --- |
| `openai/gpt-oss-20b` | Small model tier and prompted estimator | [Apache-2.0](https://github.com/openai/gpt-oss/blob/main/LICENSE) |
| `openai/gpt-oss-120b` | Medium model tier | [Apache-2.0](https://github.com/openai/gpt-oss/blob/main/LICENSE) |
| `qwen/qwen3.8-27b` | Large baseline and configured verifier | [Apache-2.0](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/LICENSE) |
| `sentence-transformers/all-MiniLM-L6-v2` | Local passage and query embeddings | [Apache-2.0](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Groq OpenAI-compatible API | Hosted model inference | [Groq Services Agreement](https://console.groq.com/docs/legal/services-agreement) and [Acceptable Use and Responsible AI Policy](https://console.groq.com/docs/legal/ai-policy) |
| ARC-Easy (`allenai/ai2_arc`) | Multiple-choice science evaluation | [CC BY-SA 4.0](https://huggingface.co/datasets/allenai/ai2_arc) |
| SQuAD v1.1 (`rajpurkar/squad`) | Document questions and retrieval passages | [CC BY-SA 4.0](https://huggingface.co/datasets/rajpurkar/squad) |
| GSM8K (`openai/gsm8k`) | Math word-problem evaluation | [MIT](https://huggingface.co/datasets/openai/gsm8k) |
| OpenAI Python SDK | Calls the OpenAI-compatible provider | [Apache-2.0](https://github.com/openai/openai-python/blob/main/LICENSE) |
| Sentence Transformers | Loads the embedding model and encodes text | [Apache-2.0](https://github.com/huggingface/sentence-transformers/blob/main/LICENSE) |
| PyTorch | Runs local embedding inference | [BSD-3-Clause](https://github.com/pytorch/pytorch/blob/main/LICENSE) for PyTorch core, with separate notices for bundled components |
| FAISS (`faiss-cpu`) | Searches the local vector index | [MIT](https://github.com/facebookresearch/faiss/blob/main/LICENSE) |
| NumPy | Handles embeddings and numerical arrays | [BSD-3-Clause](https://numpy.org/doc/stable/license.html) for NumPy core, with separate notices for bundled components |
| scikit-learn | Trains and evaluates the fast route classifier | [BSD-3-Clause](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) |
| Joblib | Saves and loads the trained classifier | [BSD-3-Clause](https://github.com/joblib/joblib/blob/main/LICENSE.txt) |
| Hugging Face Datasets | Prepares source dataset subsets | [Apache-2.0](https://github.com/huggingface/datasets/blob/main/LICENSE) |
| PyYAML | Reads model and routing configuration | [MIT](https://github.com/yaml/pyyaml/blob/main/LICENSE) |
| python-dotenv | Loads local environment settings | [BSD-3-Clause](https://github.com/theskumar/python-dotenv/blob/main/LICENSE) |
| SQLite | Stores cached responses through Python `sqlite3` | [Public domain](https://www.sqlite.org/copyright.html) |
| Streamlit | Serves the Replay, Compare, and Results screens | [Apache-2.0](https://github.com/streamlit/streamlit/blob/develop/LICENSE) |
| Python `graphviz` package | Supports execution-graph rendering in the dashboard | [MIT](https://github.com/xflr6/graphviz/blob/master/LICENSE.txt) |
| Altair | Plots confidence by attempt | [BSD-3-Clause](https://github.com/vega/altair/blob/main/LICENSE) |
| pandas | Builds dashboard tables | [BSD-3-Clause](https://github.com/pandas-dev/pandas/blob/main/LICENSE) |
| Matplotlib | Generates saved benchmark charts | [Matplotlib License](https://matplotlib.org/stable/project/license.html) (PSF-based) |
| HTTPX | Provides simulated HTTP responses in tests | [BSD-3-Clause](https://github.com/encode/httpx/blob/master/LICENSE.md) |
| pytest | Runs the test suite | [MIT](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |
| Ruff | Checks Python lint and formatting | [MIT](https://github.com/astral-sh/ruff/blob/main/LICENSE) |
| setuptools | Builds and installs the package | [MIT](https://github.com/pypa/setuptools/blob/main/LICENSE) |

The bundled evaluation data samples and reformats ARC-Easy by Clark et al., SQuAD by Rajpurkar et al., and GSM8K by Cobbe et al. The ARC-Easy and SQuAD excerpts are distributed under CC BY-SA 4.0, and the GSM8K subset is distributed under MIT. The source links above identify each dataset. [Dataset preparation](scripts/download_data.py)

The fictional [starter demo corpus](data/corpus/starter.jsonl) is part of NeuroRoute's own work and is covered by the [project MIT license](LICENSE).

## AI-assisted development

NeuroRoute was built with Codex assistance. The architecture, experiments, and analysis are the author's.

## How to run

### Replay

From the repository root in PowerShell, use Python 3.11. Replay uses saved traces and works without credentials or an embedding index.

```powershell
py -3.11 -m venv '.venv'
& '.\.venv\Scripts\python.exe' -m pip install -r 'requirements.txt'
& '.\.venv\Scripts\python.exe' -m streamlit run 'app/streamlit_app.py'
```

In Workbench, choose **Direct answer**, **With retrieval**, or **Escalation**. Compare can replay the same document query across all four systems. Results opens on the frozen v2 report. [Replay deployment audit](docs/replay-deployment-audit.md)

The app opens in Replay. A deployment using `app/streamlit_app.py` installs the lightweight `requirements.txt`. Use `deploy/streamlit_app.py` for the Live-capable Cloud profile, or follow the local setup below.

### Live and benchmark

Install the full dependencies. For live providers, set `GROQ_BASE_URL` and `GROQ_API_KEY` in the environment or `.env`. The dashboard also supports local Streamlit secrets. Use the [secrets template](.streamlit/secrets.toml.example) for variable names.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r 'requirements-full.txt'
New-Item -ItemType Directory -Force -Path '.cache/evaluation-corpus' | Out-Null
Copy-Item -LiteralPath 'data/raw/squad_contexts.jsonl' -Destination '.cache/evaluation-corpus/'
& $python -m data.ingest --corpus '.cache/evaluation-corpus'
& $python -m bench.build_route_labels 'results/raw/train-labels.jsonl'
Copy-Item -LiteralPath 'results/document-routing-2026-12-08/selected.yaml' -Destination '.cache/estimator-rebuild.yaml'
& $python -m bench.train_estimator --settings '.cache/estimator-rebuild.yaml'
```

The commands build the FAISS index in `data/cache/` and train the classifier from the saved training log. Training records its fitted threshold in the scratch settings file. The original [frozen v2 settings](results/document-routing-2026-12-08/selected.yaml) and the [artifact hashes](results/document-routing-2026-12-08/reproducibility.json) describe the recorded evaluation. Restart the app and choose **Live** to use the configured provider. [Benchmark options](bench/README.md)

For Streamlit Community Cloud with Live enabled, use **Python 3.11** and the `deploy/streamlit_app.py` entrypoint. Add `GROQ_BASE_URL` and `GROQ_API_KEY` in **Advanced settings → Secrets**. The first Live query loads the embedding model and, on a fresh host, builds an index from the bundled passages. [Streamlit deployment settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## How to reproduce the results

With the full dependencies installed, regenerate the reports and README from the committed raw logs. This path uses saved responses.

```powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m bench.analyze --log-file 'results/raw/live-test-2026-12-06.rescored.jsonl' --exclude-items 'gsm8k-1309' --exclude-reason 'gsm8k-1309=The listed amounts sum to 2180. The supplied gold answer is 2280.' --output 'results'
& $python -m bench.analyze --log-file 'results/raw/document-routing-full-2026-12-08.jsonl' --output 'results/document-routing-2026-12-08'
& $python 'scripts/render_readme_results.py' --update-readme
```

To run a fresh live evaluation, first rebuild the local artifacts above and set the provider credentials. A new run ID gives each system a fresh response cache on its first invocation. Independent model responses and rate limits can change the outcome.

```powershell
$python = '.\.venv\Scripts\python.exe'
$runId = 'document-routing-reproduction'
$frozen = 'results/document-routing-2026-12-08/selected.yaml'
$env:NEUROROUTE_MOCK = '0'
& $python -m bench.run_bench --split 'test' --run-id $runId --settings $frozen --warm-retriever --sleep-between 1 --max-daily-tokens 220000
& $python -m bench.analyze --log-file "results/raw/${runId}.jsonl" --output "results/${runId}"
```

Run the offline tests, Ruff, and submission checks with [scripts/check_submission.ps1](scripts/check_submission.ps1).

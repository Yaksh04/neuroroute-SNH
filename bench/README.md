# NeuroRoute benchmark

Run from the repository root with the project dependencies, model configuration, and local corpus index in place. The builder reads the existing files in `data/raw/` and uses `benchmark_seed` from `config/settings.yaml`.

```sh
python -m bench.build_dataset
python -m bench.run_bench --split test --run-id evaluation --sleep-between 1 --max-daily-tokens 100000
python -m bench.analyze results/raw/evaluation.jsonl
```

The runner defaults to all four systems on the test split. Select a subset with `--systems always_small,neuroroute`, `--difficulty easy|moderate|hard`, or `--limit N`. Use `--split train` for tuning. Add `--use-judge` to send text scoring misses to the cached large-tier judge. Judge usage appears separately in the log and counts toward the token cap.

Resume with the same `--run-id` and filters. Completed system/item pairs are skipped. After reaching the cap, raise or omit `--max-daily-tokens` to resume because usage is cumulative for that run file. Use one runner per run ID. Each system has its own cache for a run, and a row's `cached` flag indicates at least one cached call. Cost and token totals count fresh system calls. Latency includes local execution and cache lookup time.

Analysis uses test rows from the supplied logs and writes `summary.csv`, `summary.md`, and four PNG charts under `results/`. With overlapping logs, the most recent row for each system/item pair is used. Pass specific logs to select a comparison and run with `NEUROROUTE_MOCK=1` and a separate run ID for offline smoke testing.

## Local route estimator

Collect both baseline results for each training item, then build labels and fit the classifier.

```sh
python -m bench.run_bench --split train --systems always_small,fixed_pipeline --run-id train-labels
python -m bench.build_route_labels results/raw/train-labels.jsonl
python -m bench.train_estimator
python -m bench.run_bench --systems neuroroute --estimator fast --run-id fast-evaluation
```

The trainer writes `data/estimator.joblib` and updates `fallback_threshold` using five-fold out-of-fold predictions. It selects the threshold with the widest coverage at 90% or higher accuracy among accepted routes, or uses `1.0` if no threshold meets that target. `--holdout-source arc_easy|squad|gsm8k` evaluates a source held out from both fitting and threshold selection. The trainer accepts `--output` and `--settings` paths for separate holdout artifacts.

The benchmark records the chosen estimator, local route confidence, fallback cost, and whether the prompted estimator was used. Its final summary reports the fast estimator's fallback rate.

Use `--merge-verify` when building labels to train a retrieval-only classifier. To compare the three source holdouts without saving a deployment model, repeat `--holdout-source` in one trainer invocation.

```sh
python -m bench.audit_labels
python -m bench.build_route_labels results/raw/train-labels.jsonl --merge-verify --output data/route_labels.merged.jsonl
python -m bench.train_estimator --labels data/route_labels.merged.jsonl --holdout-source arc_easy --holdout-source squad --holdout-source gsm8k
```

Use `--fresh-cache DIR` with a new run ID to measure a cold run. The directory must be empty and stores response caches for the systems and optional judge.

## Conditional sampling evaluation

`confidence.samples` in `config/settings.yaml` caps the number of additional answers. Set `confidence.gate_low_risk_samples` to `false` for a fixed-count comparison. When enabled, the gate stops sampling low-risk answers once the current confidence reaches the stop threshold.

The `sampling-train-2026-12-08-*` logs compare zero samples, one sample, two samples, and a gated cap of two on the same nine training items. The mixed evaluation compares all four systems on the same 18 test items, with six per difficulty. Both selections use `benchmark_seed` to sample from ID-sorted buckets. The runs used separate empty response caches, a warmed local retriever, and the fast estimator for NeuroRoute. Regenerate the mixed report with:

```sh
python -m bench.analyze --log-file results/raw/sampling-mixed-2026-12-08.jsonl --output results/sampling-mixed-2026-12-08
```

## Document routing study

The study compares the existing fast estimator with the same estimator using conditional review for confident text retrieval routes. The selection script checks both logs against the complete training document split. It selects conditional review if it lowers cost and matches or improves training accuracy. It writes the chosen configuration to `selected.yaml` before the test run.

Run either training arm with its saved settings file and a new run ID. To select from the new logs, copy `control.yaml` and `conditional.yaml` into a fresh output directory and pass that directory to the selection script.

```sh
python -m bench.run_bench --split train --difficulty moderate --systems neuroroute --run-id document-control-reproduction --settings results/document-routing-2026-12-08/control.yaml --warm-retriever --sleep-between 0.75
python -m bench.run_bench --split train --difficulty moderate --systems neuroroute --run-id document-conditional-reproduction --settings results/document-routing-2026-12-08/conditional.yaml --warm-retriever --sleep-between 0.75
```

```sh
python -m bench.select_document_policy results/raw/document-train-2026-12-08-control.jsonl results/raw/document-train-2026-12-08-conditional.jsonl --output results/document-routing-2026-12-08
python -m bench.run_bench --split test --run-id document-routing-reproduction --settings results/document-routing-2026-12-08/selected.yaml --warm-retriever --sleep-between 1
python -m bench.analyze --log-file results/raw/document-routing-reproduction.jsonl --output results/document-routing-reproduction
```

Use a new run ID for empty per-system response caches. The runner records a settings fingerprint and rejects a resume with different settings. `--warm-retriever` loads the local index and runs one local embedding before timing queries. For the recorded charts and settings, see [the full evaluation](../results/document-routing-2026-12-08/summary.md) and its [artifact inventory](../results/document-routing-2026-12-08/reproducibility.json).

### Rebuild the local artifacts

Use the SQuAD contexts supplied in `data/raw/` and the saved training baseline log. Run these PowerShell commands from the repository root.

```powershell
New-Item -ItemType Directory -Force .cache/evaluation-corpus | Out-Null
Copy-Item data/raw/squad_contexts.jsonl .cache/evaluation-corpus/
.\.venv\Scripts\python.exe -m data.ingest --corpus .cache/evaluation-corpus
.\.venv\Scripts\python.exe -m bench.build_route_labels results/raw/train-labels.jsonl
Copy-Item results/document-routing-2026-12-08/selected.yaml .cache/estimator-rebuild.yaml
.\.venv\Scripts\python.exe -m bench.train_estimator --settings .cache/estimator-rebuild.yaml
```

The trainer writes `data/estimator.joblib`. It puts the fitted fallback threshold in the scratch settings file. Keep `selected.yaml` as the snapshot used by the recorded benchmark. Replay runs directly from the saved traces.

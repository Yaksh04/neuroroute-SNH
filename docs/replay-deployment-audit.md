# Replay deployment audit

A clean Python 3.11 environment installed `requirements.txt` and rendered Replay Workbench, saved Compare, and Results with Streamlit AppTest. The check covered all eight v1 and v2 chart selections and the cost projections. `torch`, `sentence_transformers`, `faiss`, and `openai` were absent. The temporary environment was removed.

The inventory covers 36 repository runtime files, including Python module sources. Together they occupy **2,133,360 bytes** (2.13 MB) in the working tree. The largest file is `results/raw/document-routing-full-2026-12-08.jsonl` at 486,308 bytes. Every file is below 20 MB.

Every listed path exists in `HEAD` and the Git index and passed `git check-ignore --no-index`. The Git column identifies source files with working-tree edits.

| Runtime file | Bytes | Git |
| --- | ---: | --- |
| `.streamlit/config.toml` | 190 | Committed |
| `app/__init__.py` | 0 | Committed |
| `app/streamlit_app.py` | 20,473 | Committed path, local edits |
| `app/trace_view.py` | 12,349 | Committed path, local edits |
| `bench/__init__.py` | 0 | Committed |
| `bench/_jsonl.py` | 812 | Committed |
| `config/settings.yaml` | 1,106 | Committed |
| `data/benchmark.jsonl` | 55,824 | Committed |
| `results/calibration_reliability.png` | 97,254 | Committed |
| `results/cost_vs_accuracy.png` | 39,650 | Committed |
| `results/demo-document-trace.json` | 15,493 | Committed |
| `results/demo-query-live.jsonl` | 52,462 | Committed |
| `results/demo-tricky-trace.json` | 16,397 | Committed |
| `results/document-routing-2026-12-08/calibration_reliability.png` | 64,505 | Committed |
| `results/document-routing-2026-12-08/conditional.yaml` | 890 | Committed |
| `results/document-routing-2026-12-08/control.yaml` | 891 | Committed |
| `results/document-routing-2026-12-08/cost_vs_accuracy.png` | 31,849 | Committed |
| `results/document-routing-2026-12-08/latency_by_difficulty.png` | 31,901 | Committed |
| `results/document-routing-2026-12-08/neuroroute_stop_reasons.png` | 21,226 | Committed |
| `results/document-routing-2026-12-08/reproducibility.json` | 1,804 | Committed |
| `results/document-routing-2026-12-08/selected.yaml` | 891 | Committed |
| `results/document-routing-2026-12-08/summary.csv` | 3,371 | Committed |
| `results/latency_by_difficulty.png` | 30,180 | Committed |
| `results/neuroroute_stop_reasons.png` | 20,358 | Committed |
| `results/raw/document-routing-full-2026-12-08.jsonl` | 486,308 | Committed |
| `results/raw/document-train-2026-12-08-conditional.jsonl` | 108,476 | Committed |
| `results/raw/document-train-2026-12-08-control.jsonl` | 125,827 | Committed |
| `results/raw/live-test-2026-12-06.jsonl` | 185,385 | Committed |
| `results/raw/sampling-mixed-2026-12-08.jsonl` | 139,315 | Committed |
| `results/raw/sampling-train-2026-12-08-gated.jsonl` | 28,885 | Committed |
| `results/raw/sampling-train-2026-12-08-one.jsonl` | 29,572 | Committed |
| `results/raw/sampling-train-2026-12-08-two.jsonl` | 35,164 | Committed |
| `results/raw/sampling-train-2026-12-08-zero.jsonl` | 23,856 | Committed |
| `results/raw/train-labels.jsonl` | 292,086 | Committed |
| `results/raw/v2-test.jsonl` | 155,259 | Committed |
| `results/summary.csv` | 3,351 | Committed |

The ignore rules cover `.env`, `.env.*`, `.streamlit/secrets.toml`, credential files, private-key file extensions, and `data/cache*`. `git ls-files` found no credential or cache paths in the index after the four `data/cache_v2/` SQLite files were removed from it. Those four local files are present on disk. A filename-only scan found no matching credential signatures in tracked content.

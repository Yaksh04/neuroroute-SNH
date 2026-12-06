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

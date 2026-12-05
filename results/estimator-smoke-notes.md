# Estimator smoke notes for the README

Both estimators classified the same 10 hand-picked queries. Expected labels cover selected routing fields. This small smoke set measures label sanity and estimator overhead.

- The prompted estimator used `openai/gpt-oss-20b` and returned 10/10 estimates without fallback.
- Selected labels matched on 7/10 queries for the heuristic and 8/10 for the prompted estimator.
- Prompted call latency averaged 856.4 ms, with a median of 743.2 ms and a range of 503.6–2018.6 ms. The heuristic averaged 0.214 ms locally.
- From recorded token usage and configured rates, prompted calls had an estimated mean cost of $0.00015672 and a total recorded cost of $0.00156719. The heuristic made 0 model calls.

Labels show difficulty, risk, retrieval, and tool in that order. Prompted latency comes from the call record and excludes pacing between queries.

| Query | Category | Heuristic | Prompted | Call status | Prompted ms | Estimated USD |
| --- | --- | --- | --- | --- | ---: | ---: |
| capital | easy | 0.14 / low / no / no | 0.00 / low / no / no | ok | 2018.6 | 0.00012645 |
| square | easy | 0.13 / low / no / no | 0.00 / low / no / no | ok | 726.0 | 0.00013600 |
| observatory-bus | document | 0.29 / low / no / no | 0.30 / low / yes / no | ok | 744.9 | 0.00016153 |
| library-dropbox | document | 0.30 / low / yes / no | 0.00 / low / yes / no | ok | 741.6 | 0.00014748 |
| storm-diversion | document | 0.33 / low / yes / no | 0.50 / low / yes / no | ok | 835.6 | 0.00015464 |
| arithmetic | math | 0.47 / low / no / yes | 0.00 / low / no / yes | ok | 668.1 | 0.00013872 |
| percentage-concept | math | 0.28 / low / no / no | 0.00 / low / no / no | ok | 503.6 | 0.00012857 |
| digit-count | math | 0.41 / low / no / no | 0.70 / low / no / no | ok | 741.4 | 0.00018030 |
| double-dose | risky | 0.31 / high / yes / no | 1.00 / high / yes / no | ok | 828.2 | 0.00019748 |
| rent-agreement | risky | 0.21 / low / no / no | 0.60 / medium / yes / no | ok | 756.1 | 0.00019602 |

## Label differences

- **observatory-bus (heuristic)** — `needs_retrieval` expected `True`, got `False`.
- **digit-count (heuristic)** — `needs_tool` expected `True`, got `False`.
- **digit-count (prompted)** — `needs_tool` expected `True`, got `False`.
- **rent-agreement (heuristic)** — `risk` expected `high`, got `low`, `needs_retrieval` expected `True`, got `False`.
- **rent-agreement (prompted)** — `risk` expected `high`, got `medium`.

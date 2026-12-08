# NeuroRoute benchmark

Test split only. Rates and shares are fractions.

## Raw logs

| Run ID | SHA-256 |
| --- | --- |
| sampling-mixed-2026-12-08 | 756868fab0391f33be07e83b02bcb3b57727a5d8f6f6d424f292e771833bf2a2 |

## Metrics

Original accuracy uses the recorded pre-rescore outcomes. Rescored metrics use the updated outcomes where available. Adjusted latency metrics use rows with a recorded backoff-adjusted value.

| system | difficulty_label | count | original_accuracy | rescored_accuracy | average_cost_usd | median_cost_usd | average_latency_s | p95_latency_s | average_latency_excl_backoff_s | p95_latency_excl_backoff_s | total_tokens | parse_failure_rate | api_error_rate | escalation_rate | average_escalations | stop_reason_counts | estimator_overhead_share | original_confidently_wrong | rescored_confidently_wrong |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always_large | overall | 18 | 0.555556 | — | 0.000417156 | 0.0004172 | 0.722029 | 1.40219 | 0.722029 | 1.40219 | 4438 | 0 | 0 | 0 | 0 | {"completed": 18} | — | 4 | — |
| always_large | easy | 6 | 1 | — | 0.000357867 | 0.0003288 | 0.640391 | 1.11876 | 0.640391 | 1.11876 | 1516 | 0 | 0 | 0 | 0 | {"completed": 6} | — | 0 | — |
| always_large | moderate | 6 | 0 | — | 0.000414533 | 0.0003952 | 0.863083 | 1.66539 | 0.863083 | 1.66539 | 1301 | 0 | 0 | 0 | 0 | {"completed": 6} | — | 2 | — |
| always_large | hard | 6 | 0.666667 | — | 0.000479067 | 0.0004936 | 0.662614 | 0.834618 | 0.662614 | 0.834618 | 1621 | 0 | 0 | 0 | 0 | {"completed": 6} | — | 2 | — |
| always_small | overall | 18 | 0.666667 | — | 0.000158505 | 9.34e-05 | 1.16151 | 1.99516 | 1.16151 | 1.99516 | 9963 | 0.0555556 | 0 | 0 | 0 | {"completed": 18} | — | 4 | — |
| always_small | easy | 6 | 1 | — | 9.18067e-05 | 6.895e-05 | 0.956784 | 1.46065 | 0.956784 | 1.46065 | 2250 | 0 | 0 | 0 | 0 | {"completed": 6} | — | 0 | — |
| always_small | moderate | 6 | 0.166667 | — | 0.000282183 | 0.00017113 | 1.61261 | 3.1498 | 1.61261 | 3.1498 | 5348 | 0.166667 | 0 | 0 | 0 | {"completed": 6} | — | 3 | — |
| always_small | hard | 6 | 0.833333 | — | 0.000101525 | 7.975e-05 | 0.915138 | 1.23536 | 0.915138 | 1.23536 | 2365 | 0 | 0 | 0 | 0 | {"completed": 6} | — | 1 | — |
| fixed_pipeline | overall | 18 | 0.888889 | — | 0.000254208 | 0.00024726 | 1.1283 | 2.04822 | 1.1283 | 2.04822 | 11260 | 0 | 0 | 0 | 0 | {"completed": 18} | — | 2 | — |
| fixed_pipeline | easy | 6 | 1 | — | 0.000254275 | 0.00024948 | 1.22282 | 2.12244 | 1.22282 | 2.12244 | 3801 | 0 | 0 | 0 | 0 | {"completed": 6} | — | 0 | — |
| fixed_pipeline | moderate | 6 | 1 | — | 0.000241083 | 0.00023244 | 0.928337 | 1.02282 | 0.928337 | 1.02282 | 3522 | 0 | 0 | 0 | 0 | {"completed": 6} | — | 0 | — |
| fixed_pipeline | hard | 6 | 0.666667 | — | 0.000267265 | 0.00026973 | 1.23374 | 1.8019 | 1.23374 | 1.8019 | 3937 | 0 | 0 | 0 | 0 | {"completed": 6} | — | 2 | — |
| neuroroute | overall | 18 | 0.888889 | — | 0.000231743 | 0.000108185 | 1.42819 | 2.92273 | 1.42819 | 2.92273 | 13735 | 0 | 0 | 0 | 0 | {"confidence_threshold": 17, "no_escalation_available": 1} | 0.166072 | 2 | — |
| neuroroute | easy | 6 | 1 | — | 0.000101167 | 6.895e-05 | 0.905804 | 1.27562 | 0.905804 | 1.27562 | 2406 | 0 | 0 | 0 | 0 | {"confidence_threshold": 6} | 0 | 0 | — |
| neuroroute | moderate | 6 | 0.833333 | — | 0.000492478 | 0.000375585 | 2.46731 | 3.11757 | 2.46731 | 3.11757 | 8963 | 0 | 0 | 0 | 0 | {"confidence_threshold": 5, "no_escalation_available": 1} | 0.234443 | 1 | — |
| neuroroute | hard | 6 | 0.833333 | — | 0.000101585 | 7.975e-05 | 0.911467 | 1.2418 | 0.911467 | 1.2418 | 2366 | 0 | 0 | 0 | 0 | {"confidence_threshold": 6} | 0 | 1 | — |

## Calibration

Buckets include their lower bound. The final bucket also includes 1.0.

### always_large

| Confidence | Count | Mean confidence | Original accuracy | Rescored accuracy |
| --- | --- | --- | --- | --- |
| 0–0.5 | 4 | 0.05 | 0 | — |
| 0.5–0.7 | 0 | — | — | — |
| 0.7–0.9 | 0 | — | — | — |
| 0.9–1 | 14 | 0.995 | 0.714286 | — |

### always_small

| Confidence | Count | Mean confidence | Original accuracy | Rescored accuracy |
| --- | --- | --- | --- | --- |
| 0–0.5 | 1 | 0 | 0 | — |
| 0.5–0.7 | 1 | 0.5 | 0 | — |
| 0.7–0.9 | 1 | 0.85 | 0 | — |
| 0.9–1 | 15 | 0.978667 | 0.8 | — |

### fixed_pipeline

| Confidence | Count | Mean confidence | Original accuracy | Rescored accuracy |
| --- | --- | --- | --- | --- |
| 0–0.5 | 0 | — | — | — |
| 0.5–0.7 | 0 | — | — | — |
| 0.7–0.9 | 16 | 0.856132 | 0.875 | — |
| 0.9–1 | 2 | 0.907196 | 1 | — |

### neuroroute

| Confidence | Count | Mean confidence | Original accuracy | Rescored accuracy |
| --- | --- | --- | --- | --- |
| 0–0.5 | 0 | — | — | — |
| 0.5–0.7 | 1 | 0.697534 | 1 | — |
| 0.7–0.9 | 2 | 0.882016 | 1 | — |
| 0.9–1 | 15 | 0.97041 | 0.866667 | — |

## NeuroRoute routing

| Outcome | Original count | Rescored count |
| --- | --- | --- |
| Correct and cheaper than fixed pipeline | 11 | — |
| Correct and more expensive than fixed pipeline | 5 | — |
| Correct at the same cost as fixed pipeline | 0 | — |
| Correct with no fixed pipeline run to compare | 0 | — |
| Incorrect while at least one baseline was correct | 1 | — |
| Incorrect and all baselines were incorrect | 1 | — |
| Incorrect with incomplete baseline coverage and no correct baseline observed | 0 | — |

### Cheapest correct baseline by item

| Item ID | Original outcome | Original baseline | Original cost USD | Rescored outcome | Rescored baseline | Rescored cost USD |
| --- | --- | --- | --- | --- | --- | --- |
| arc-AIMS_2009_8_26 | Correct and cheaper than fixed pipeline | always_small | 0.0001639 | — | — | — |
| arc-MCAS_2015_5_11 | Correct and cheaper than fixed pipeline | always_small | 6.9e-05 | — | — | — |
| arc-MCAS_2015_8_20 | Correct and cheaper than fixed pipeline | always_small | 6.89e-05 | — | — | — |
| arc-Mercury_7001628 | Correct and cheaper than fixed pipeline | always_small | 0.00011709 | — | — | — |
| arc-Mercury_7008418 | Correct and cheaper than fixed pipeline | always_small | 6.426e-05 | — | — | — |
| arc-Mercury_SC_415454 | Correct and cheaper than fixed pipeline | always_small | 6.769e-05 | — | — | — |
| gsm8k-1236 | Correct and cheaper than fixed pipeline | always_small | 9.928e-05 | — | — | — |
| gsm8k-1309 | Incorrect and all baselines were incorrect | — | — | — | — | — |
| gsm8k-285 | Correct and cheaper than fixed pipeline | always_small | 5.233e-05 | — | — | — |
| gsm8k-447 | Correct and cheaper than fixed pipeline | always_small | 6.566e-05 | — | — | — |
| gsm8k-457 | Correct and cheaper than fixed pipeline | always_small | 0.00023238 | — | — | — |
| gsm8k-775 | Correct and cheaper than fixed pipeline | always_small | 7.198e-05 | — | — | — |
| squad-56de15dbcffd8e1900b4b5c8 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00019011 | — | — | — |
| squad-56e0fa5b7aa994140058e859 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.0002263 | — | — | — |
| squad-56e1075ae3433e1400422afa | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00023686 | — | — | — |
| squad-56e10d2dcd28a01900c674d7 | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00022802 | — | — | — |
| squad-5727c3b02ca10214002d95ba | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00025286 | — | — | — |
| squad-57296d1b1d0469140077940d | Correct and more expensive than fixed pipeline | always_small | 8.375e-05 | — | — | — |

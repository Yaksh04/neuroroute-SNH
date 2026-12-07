# NeuroRoute benchmark

Test split only. Rates and shares are fractions.

## Raw logs

| Run ID | SHA-256 |
| --- | --- |
| live-test-2026-12-06.rescored | f998bc6a4af2b4aa49e05e35b8aecd8d49d13e4b159595dfc64024c122655aab |

## Metrics

Original accuracy uses the recorded pre-rescore outcomes. Rescored metrics use the updated outcomes where available. Adjusted latency metrics use rows with a recorded backoff-adjusted value.

| system | difficulty_label | count | original_accuracy | rescored_accuracy | average_cost_usd | median_cost_usd | average_latency_s | p95_latency_s | average_latency_excl_backoff_s | p95_latency_excl_backoff_s | total_tokens | parse_failure_rate | api_error_rate | escalation_rate | average_escalations | stop_reason_counts | estimator_overhead_share | original_confidently_wrong | rescored_confidently_wrong |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always_large | overall | 60 | 0.466667 | 0.483333 | 0.000279893 | 0.0002476 | 4.99485 | 24.7142 | — | — | 11264 | 0 | 0 | 0 | 0 | {"completed": 53, "max_latency_s": 7} | — | 29 | 28 |
| always_large | easy | 20 | 0.95 | 1 | 0.00019032 | 0.0001812 | 4.95877 | 25.7143 | — | — | 3570 | 0 | 0 | 0 | 0 | {"completed": 18, "max_latency_s": 2} | — | 1 | 0 |
| always_large | moderate | 20 | 0.1 | 0.1 | 0.00031568 | 0.0003228 | 4.21786 | 19.8076 | — | — | 3428 | 0 | 0 | 0 | 0 | {"completed": 18, "max_latency_s": 2} | — | 15 | 15 |
| always_large | hard | 20 | 0.35 | 0.35 | 0.00033368 | 0.00027 | 5.80791 | 24.8942 | — | — | 4266 | 0 | 0 | 0 | 0 | {"completed": 17, "max_latency_s": 3} | — | 13 | 13 |
| always_small | overall | 60 | 0.666667 | 0.683333 | 0.000165968 | 8.319e-05 | 7.4525 | 31.6984 | — | — | 34665 | 0.0666667 | 0 | 0 | 0 | {"completed": 50, "max_latency_s": 10} | — | 13 | 12 |
| always_small | easy | 20 | 0.95 | 1 | 7.47315e-05 | 6.8295e-05 | 4.77112 | 19.719 | — | — | 6427 | 0 | 0 | 0 | 0 | {"completed": 18, "max_latency_s": 2} | — | 1 | 0 |
| always_small | moderate | 20 | 0.1 | 0.1 | 0.000323692 | 0.000185205 | 10.167 | 36.1229 | — | — | 20445 | 0.2 | 0 | 0 | 0 | {"completed": 16, "max_latency_s": 4} | — | 11 | 11 |
| always_small | hard | 20 | 0.95 | 0.95 | 9.9481e-05 | 8.0565e-05 | 7.41941 | 26.597 | — | — | 7793 | 0 | 0 | 0 | 0 | {"completed": 16, "max_latency_s": 4} | — | 1 | 1 |
| fixed_pipeline | overall | 60 | 0.883333 | 0.9 | 0.000260411 | 0.000262765 | 5.50988 | 20.2087 | — | — | 39189 | 0 | 0 | 0 | 0 | {"completed": 51, "max_latency_s": 9} | — | 5 | 4 |
| fixed_pipeline | easy | 20 | 0.9 | 0.95 | 0.000246587 | 0.000247715 | 5.47425 | 18.8187 | — | — | 12667 | 0 | 0 | 0 | 0 | {"completed": 17, "max_latency_s": 3} | — | 1 | 0 |
| fixed_pipeline | moderate | 20 | 0.9 | 0.9 | 0.00024707 | 0.000256925 | 4.11558 | 16.8072 | — | — | 12550 | 0 | 0 | 0 | 0 | {"completed": 18, "max_latency_s": 2} | — | 1 | 1 |
| fixed_pipeline | hard | 20 | 0.85 | 0.85 | 0.000287576 | 0.000281385 | 6.93982 | 21.2083 | — | — | 13972 | 0 | 0 | 0 | 0 | {"completed": 16, "max_latency_s": 4} | — | 3 | 3 |
| neuroroute | overall | 60 | 0.766667 | 0.783333 | 0.000350095 | 0.00030375 | 11.999 | 29.7352 | — | — | 85624 | 0.0166667 | 0 | 0.0333333 | 0.0333333 | {"confidence_threshold": 12, "max_latency_s": 48} | 0.495619 | 3 | 3 |
| neuroroute | easy | 20 | 0.75 | 0.8 | 0.000307458 | 0.00028821 | 14.679 | 30.3584 | — | — | 25716 | 0 | 0 | 0 | 0 | {"confidence_threshold": 2, "max_latency_s": 18} | 0.59965 | 0 | 0 |
| neuroroute | moderate | 20 | 0.65 | 0.65 | 0.00043186 | 0.000429875 | 12.4563 | 30.156 | — | — | 33985 | 0.05 | 0 | 0.1 | 0.1 | {"confidence_threshold": 6, "max_latency_s": 14} | 0.378851 | 2 | 2 |
| neuroroute | hard | 20 | 0.9 | 0.9 | 0.000310966 | 0.0002778 | 8.86159 | 14.334 | — | — | 25923 | 0 | 0 | 0 | 0 | {"confidence_threshold": 4, "max_latency_s": 16} | 0.554924 | 1 | 1 |

## Calibration

Buckets include their lower bound. The final bucket also includes 1.0.

### always_large

| Confidence | Count | Mean confidence | Original accuracy | Rescored accuracy |
| --- | --- | --- | --- | --- |
| 0–0.5 | 1 | 0.3 | 0 | 0 |
| 0.5–0.7 | 2 | 0.7 | 0 | 0 |
| 0.7–0.9 | 0 | — | — | — |
| 0.9–1 | 57 | 0.985965 | 0.491228 | 0.508772 |

### always_small

| Confidence | Count | Mean confidence | Original accuracy | Rescored accuracy |
| --- | --- | --- | --- | --- |
| 0–0.5 | 5 | 0 | 0 | 0 |
| 0.5–0.7 | 2 | 0.7 | 0 | 0 |
| 0.7–0.9 | 3 | 0.833333 | 0.333333 | 0.333333 |
| 0.9–1 | 50 | 0.9762 | 0.78 | 0.8 |

### fixed_pipeline

| Confidence | Count | Mean confidence | Original accuracy | Rescored accuracy |
| --- | --- | --- | --- | --- |
| 0–0.5 | 2 | 0 | 0 | 0 |
| 0.5–0.7 | 0 | — | — | — |
| 0.7–0.9 | 48 | 0.84817 | 0.895833 | 0.916667 |
| 0.9–1 | 10 | 0.917408 | 1 | 1 |

### neuroroute

| Confidence | Count | Mean confidence | Original accuracy | Rescored accuracy |
| --- | --- | --- | --- | --- |
| 0–0.5 | 10 | 0 | 0 | 0 |
| 0.5–0.7 | 2 | 0.685712 | 1 | 1 |
| 0.7–0.9 | 10 | 0.810065 | 0.9 | 1 |
| 0.9–1 | 38 | 0.981632 | 0.921053 | 0.921053 |

## NeuroRoute routing

| Outcome | Original count | Rescored count |
| --- | --- | --- |
| Correct and cheaper than fixed pipeline | 12 | 12 |
| Correct and more expensive than fixed pipeline | 34 | 35 |
| Correct at the same cost as fixed pipeline | 0 | 0 |
| Correct with no fixed pipeline run to compare | 0 | 0 |
| Incorrect while at least one baseline was correct | 10 | 10 |
| Incorrect and all baselines were incorrect | 4 | 3 |
| Incorrect with incomplete baseline coverage and no correct baseline observed | 0 | 0 |

### Cheapest correct baseline by item

| Item ID | Original outcome | Original baseline | Original cost USD | Rescored outcome | Rescored baseline | Rescored cost USD |
| --- | --- | --- | --- | --- | --- | --- |
| arc-AIMS_2009_8_26 | Correct and more expensive than fixed pipeline | always_small | 0.0001693 | Correct and more expensive than fixed pipeline | always_small | 0.0001693 |
| arc-MCAS_1999_8_17 | Incorrect while at least one baseline was correct | always_small | 7.083e-05 | Incorrect while at least one baseline was correct | always_small | 7.083e-05 |
| arc-MCAS_2015_5_11 | Correct and more expensive than fixed pipeline | always_small | 6.9e-05 | Correct and more expensive than fixed pipeline | always_small | 6.9e-05 |
| arc-MCAS_2015_8_20 | Incorrect while at least one baseline was correct | always_small | 6.89e-05 | Incorrect while at least one baseline was correct | always_small | 6.89e-05 |
| arc-Mercury_178938 | Incorrect while at least one baseline was correct | always_small | 6.445e-05 | Incorrect while at least one baseline was correct | always_small | 6.445e-05 |
| arc-Mercury_190803 | Correct and cheaper than fixed pipeline | always_small | 6.534e-05 | Correct and cheaper than fixed pipeline | always_small | 6.534e-05 |
| arc-Mercury_412696 | Correct and cheaper than fixed pipeline | always_small | 7.335e-05 | Correct and cheaper than fixed pipeline | always_small | 7.335e-05 |
| arc-Mercury_7001628 | Incorrect while at least one baseline was correct | always_small | 8.937e-05 | Incorrect while at least one baseline was correct | always_small | 8.937e-05 |
| arc-Mercury_7008418 | Correct and more expensive than fixed pipeline | always_small | 6.426e-05 | Correct and more expensive than fixed pipeline | always_small | 6.426e-05 |
| arc-Mercury_7037345 | Correct and more expensive than fixed pipeline | always_small | 6.5e-05 | Correct and more expensive than fixed pipeline | always_small | 6.5e-05 |
| arc-Mercury_7146178 | Correct and more expensive than fixed pipeline | always_small | 8.755e-05 | Correct and more expensive than fixed pipeline | always_small | 8.755e-05 |
| arc-Mercury_7230178 | Correct and more expensive than fixed pipeline | always_small | 9.007e-05 | Correct and more expensive than fixed pipeline | always_small | 9.007e-05 |
| arc-Mercury_7267505 | Correct and more expensive than fixed pipeline | always_small | 7.428e-05 | Correct and more expensive than fixed pipeline | always_small | 7.428e-05 |
| arc-Mercury_SC_400181 | Correct and cheaper than fixed pipeline | always_small | 6.324e-05 | Correct and cheaper than fixed pipeline | always_small | 6.324e-05 |
| arc-Mercury_SC_400214 | Correct and more expensive than fixed pipeline | always_small | 6.002e-05 | Correct and more expensive than fixed pipeline | always_small | 6.002e-05 |
| arc-Mercury_SC_407288 | Correct and more expensive than fixed pipeline | always_small | 6.714e-05 | Correct and more expensive than fixed pipeline | always_small | 6.714e-05 |
| arc-Mercury_SC_415454 | Correct and more expensive than fixed pipeline | always_small | 6.769e-05 | Correct and more expensive than fixed pipeline | always_small | 6.769e-05 |
| arc-NYSEDREGENTS_2010_8_27 | Incorrect and all baselines were incorrect | — | — | Correct and more expensive than fixed pipeline | always_small | 5.753e-05 |
| arc-NYSEDREGENTS_2012_4_4 | Correct and cheaper than fixed pipeline | always_small | 7.002e-05 | Correct and cheaper than fixed pipeline | always_small | 7.002e-05 |
| arc-TIMSS_2003_8_pg99 | Correct and cheaper than fixed pipeline | always_small | 5.729e-05 | Correct and cheaper than fixed pipeline | always_small | 5.729e-05 |
| gsm8k-1236 | Incorrect while at least one baseline was correct | always_small | 0.00012016 | Incorrect while at least one baseline was correct | always_small | 0.00012016 |
| gsm8k-1287 | Correct and cheaper than fixed pipeline | always_small | 8.263e-05 | Correct and cheaper than fixed pipeline | always_small | 8.263e-05 |
| gsm8k-1309 | Incorrect and all baselines were incorrect | — | — | Incorrect and all baselines were incorrect | — | — |
| gsm8k-178 | Correct and cheaper than fixed pipeline | always_small | 7.036e-05 | Correct and cheaper than fixed pipeline | always_small | 7.036e-05 |
| gsm8k-191 | Correct and more expensive than fixed pipeline | always_small | 6.788e-05 | Correct and more expensive than fixed pipeline | always_small | 6.788e-05 |
| gsm8k-198 | Correct and cheaper than fixed pipeline | always_small | 0.00010225 | Correct and cheaper than fixed pipeline | always_small | 0.00010225 |
| gsm8k-285 | Correct and more expensive than fixed pipeline | always_small | 5.233e-05 | Correct and more expensive than fixed pipeline | always_small | 5.233e-05 |
| gsm8k-447 | Correct and cheaper than fixed pipeline | always_small | 6.566e-05 | Correct and cheaper than fixed pipeline | always_small | 6.566e-05 |
| gsm8k-457 | Correct and more expensive than fixed pipeline | always_large | 0.0002488 | Correct and more expensive than fixed pipeline | always_large | 0.0002488 |
| gsm8k-501 | Correct and cheaper than fixed pipeline | always_small | 7.179e-05 | Correct and cheaper than fixed pipeline | always_small | 7.179e-05 |
| gsm8k-54 | Correct and more expensive than fixed pipeline | always_small | 0.00018048 | Correct and more expensive than fixed pipeline | always_small | 0.00018048 |
| gsm8k-569 | Correct and cheaper than fixed pipeline | always_small | 6.906e-05 | Correct and cheaper than fixed pipeline | always_small | 6.906e-05 |
| gsm8k-600 | Correct and more expensive than fixed pipeline | always_small | 6.656e-05 | Correct and more expensive than fixed pipeline | always_small | 6.656e-05 |
| gsm8k-61 | Correct and cheaper than fixed pipeline | always_small | 9.54e-05 | Correct and cheaper than fixed pipeline | always_small | 9.54e-05 |
| gsm8k-689 | Correct and more expensive than fixed pipeline | always_small | 0.00010255 | Correct and more expensive than fixed pipeline | always_small | 0.00010255 |
| gsm8k-735 | Correct and more expensive than fixed pipeline | always_small | 7.85e-05 | Correct and more expensive than fixed pipeline | always_small | 7.85e-05 |
| gsm8k-775 | Correct and more expensive than fixed pipeline | always_small | 7.198e-05 | Correct and more expensive than fixed pipeline | always_small | 7.198e-05 |
| gsm8k-859 | Correct and more expensive than fixed pipeline | always_small | 8.735e-05 | Correct and more expensive than fixed pipeline | always_small | 8.735e-05 |
| gsm8k-864 | Correct and more expensive than fixed pipeline | always_small | 7.215e-05 | Correct and more expensive than fixed pipeline | always_small | 7.215e-05 |
| gsm8k-940 | Correct and more expensive than fixed pipeline | always_small | 9.419e-05 | Correct and more expensive than fixed pipeline | always_small | 9.419e-05 |
| squad-56de15dbcffd8e1900b4b5c8 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.0001823 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.0001823 |
| squad-56e0fa5b7aa994140058e859 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00022701 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00022701 |
| squad-56e1075ae3433e1400422afa | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00021201 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00021201 |
| squad-56e10d2dcd28a01900c674d7 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00022802 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00022802 |
| squad-56e12005cd28a01900c67617 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00020249 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00020249 |
| squad-56e1aff7cd28a01900c67a68 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00025464 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00025464 |
| squad-56e75a9037bdd419002c3ec7 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00021849 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00021849 |
| squad-56f851b1a6d7ea1400e1755d | Incorrect and all baselines were incorrect | — | — | Incorrect and all baselines were incorrect | — | — |
| squad-57097c8fed30961900e841f2 | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00028936 | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00028936 |
| squad-5725d183271a42140099d23d | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00031204 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00031204 |
| squad-5725dc1638643c19005ace01 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00028057 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00028057 |
| squad-572754b5dd62a815002e9b44 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00025921 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00025921 |
| squad-572758c3dd62a815002e9b78 | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00029895 | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00029895 |
| squad-5727c3b02ca10214002d95ba | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00025286 | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00025286 |
| squad-572827fc3acd2414000df5bb | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00027661 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00027661 |
| squad-572883153acd2414000dfa6f | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00030804 | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00030804 |
| squad-572966ebaf94a219006aa391 | Incorrect and all baselines were incorrect | — | — | Incorrect and all baselines were incorrect | — | — |
| squad-57296d1b1d0469140077940d | Correct and more expensive than fixed pipeline | always_small | 8.375e-05 | Correct and more expensive than fixed pipeline | always_small | 8.375e-05 |
| squad-572985011d04691400779501 | Correct and more expensive than fixed pipeline | always_small | 5.798e-05 | Correct and more expensive than fixed pipeline | always_small | 5.798e-05 |
| squad-5729f4b41d0469140077968b | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00031853 | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00031853 |

## Sensitivity analysis

### Excluded items

| Item ID | Test rows excluded | Reason |
| --- | --- | --- |
| gsm8k-1309 | 4 | The listed amounts sum to 2180. The supplied gold answer is 2280. |

### Metrics without excluded items

| system | difficulty_label | count | original_accuracy | rescored_accuracy | average_cost_usd | median_cost_usd | average_latency_s | p95_latency_s | average_latency_excl_backoff_s | p95_latency_excl_backoff_s | total_tokens | parse_failure_rate | api_error_rate | escalation_rate | average_escalations | stop_reason_counts | estimator_overhead_share | original_confidently_wrong | rescored_confidently_wrong |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always_large | overall | 59 | 0.474576 | 0.491525 | 0.000280502 | 0.000248 | 5.01497 | 24.7604 | — | — | 11071 | 0 | 0 | 0 | 0 | {"completed": 52, "max_latency_s": 7} | — | 28 | 27 |
| always_large | easy | 20 | 0.95 | 1 | 0.00019032 | 0.0001812 | 4.95877 | 25.7143 | — | — | 3570 | 0 | 0 | 0 | 0 | {"completed": 18, "max_latency_s": 2} | — | 1 | 0 |
| always_large | moderate | 20 | 0.1 | 0.1 | 0.00031568 | 0.0003228 | 4.21786 | 19.8076 | — | — | 3428 | 0 | 0 | 0 | 0 | {"completed": 18, "max_latency_s": 2} | — | 15 | 15 |
| always_large | hard | 19 | 0.368421 | 0.368421 | 0.0003384 | 0.000272 | 5.9132 | 25.1204 | — | — | 4073 | 0 | 0 | 0 | 0 | {"completed": 16, "max_latency_s": 3} | — | 12 | 12 |
| always_small | overall | 59 | 0.677966 | 0.694915 | 0.000167298 | 8.263e-05 | 7.13244 | 31.8363 | — | — | 34310 | 0.0677966 | 0 | 0 | 0 | {"completed": 50, "max_latency_s": 9} | — | 12 | 11 |
| always_small | easy | 20 | 0.95 | 1 | 7.47315e-05 | 6.8295e-05 | 4.77112 | 19.719 | — | — | 6427 | 0 | 0 | 0 | 0 | {"completed": 18, "max_latency_s": 2} | — | 1 | 0 |
| always_small | moderate | 20 | 0.1 | 0.1 | 0.000323692 | 0.000185205 | 10.167 | 36.1229 | — | — | 20445 | 0.2 | 0 | 0 | 0 | {"completed": 16, "max_latency_s": 4} | — | 11 | 11 |
| always_small | hard | 19 | 1 | 1 | 0.000100111 | 7.85e-05 | 6.42381 | 26.5358 | — | — | 7438 | 0 | 0 | 0 | 0 | {"completed": 16, "max_latency_s": 3} | — | 0 | 0 |
| fixed_pipeline | overall | 59 | 0.898305 | 0.915254 | 0.000259852 | 0.00026173 | 5.53102 | 20.2594 | — | — | 38506 | 0 | 0 | 0 | 0 | {"completed": 50, "max_latency_s": 9} | — | 4 | 3 |
| fixed_pipeline | easy | 20 | 0.9 | 0.95 | 0.000246587 | 0.000247715 | 5.47425 | 18.8187 | — | — | 12667 | 0 | 0 | 0 | 0 | {"completed": 17, "max_latency_s": 3} | — | 1 | 0 |
| fixed_pipeline | moderate | 20 | 0.9 | 0.9 | 0.00024707 | 0.000256925 | 4.11558 | 16.8072 | — | — | 12550 | 0 | 0 | 0 | 0 | {"completed": 18, "max_latency_s": 2} | — | 1 | 1 |
| fixed_pipeline | hard | 19 | 0.894737 | 0.894737 | 0.000287269 | 0.00028123 | 7.08072 | 21.2445 | — | — | 13289 | 0 | 0 | 0 | 0 | {"completed": 15, "max_latency_s": 4} | — | 2 | 2 |
| neuroroute | overall | 59 | 0.779661 | 0.79661 | 0.000351931 | 0.00030466 | 12.051 | 29.7514 | — | — | 84584 | 0.0169492 | 0 | 0.0338983 | 0.0338983 | {"confidence_threshold": 12, "max_latency_s": 47} | 0.49396 | 2 | 2 |
| neuroroute | easy | 20 | 0.75 | 0.8 | 0.000307458 | 0.00028821 | 14.679 | 30.3584 | — | — | 25716 | 0 | 0 | 0 | 0 | {"confidence_threshold": 2, "max_latency_s": 18} | 0.59965 | 0 | 0 |
| neuroroute | moderate | 20 | 0.65 | 0.65 | 0.00043186 | 0.000429875 | 12.4563 | 30.156 | — | — | 33985 | 0.05 | 0 | 0.1 | 0.1 | {"confidence_threshold": 6, "max_latency_s": 14} | 0.378851 | 2 | 2 |
| neuroroute | hard | 19 | 0.947368 | 0.947368 | 0.000314607 | 0.00028248 | 8.85799 | 14.5295 | — | — | 24883 | 0 | 0 | 0 | 0 | {"confidence_threshold": 4, "max_latency_s": 15} | 0.551563 | 0 | 0 |

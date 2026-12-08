# NeuroRoute benchmark

Test split only. Rates and shares are fractions.

## Raw logs

| Run ID | SHA-256 |
| --- | --- |
| document-routing-full-2026-12-08 | 6e0df6c674aab554fa2fae4c86d2ba22ebb59072547dec364d0eb1ad1112e5c5 |

## Metrics

Original accuracy uses the recorded pre-rescore outcomes. Rescored metrics use the updated outcomes where available. Adjusted latency metrics use rows with a recorded backoff-adjusted value.

| system | difficulty_label | count | original_accuracy | rescored_accuracy | average_cost_usd | median_cost_usd | average_latency_s | p95_latency_s | average_latency_excl_backoff_s | p95_latency_excl_backoff_s | total_tokens | parse_failure_rate | api_error_rate | escalation_rate | average_escalations | stop_reason_counts | estimator_overhead_share | original_confidently_wrong | rescored_confidently_wrong |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always_large | overall | 60 | 0.633333 | — | 0.000408827 | 0.0003936 | 0.926799 | 1.43874 | 0.926799 | 1.43874 | 14494 | 0 | 0 | 0 | 0 | {"completed": 60} | — | 15 | — |
| always_large | easy | 20 | 1 | — | 0.00035332 | 0.0003444 | 0.875305 | 1.34045 | 0.875305 | 1.34045 | 4817 | 0 | 0 | 0 | 0 | {"completed": 20} | — | 0 | — |
| always_large | moderate | 20 | 0.15 | — | 0.00038788 | 0.0003664 | 1.02102 | 1.51803 | 1.02102 | 1.51803 | 4221 | 0 | 0 | 0 | 0 | {"completed": 20} | — | 10 | — |
| always_large | hard | 20 | 0.75 | — | 0.00048528 | 0.0004736 | 0.884072 | 1.28909 | 0.884072 | 1.28909 | 5456 | 0 | 0 | 0 | 0 | {"completed": 20} | — | 5 | — |
| always_small | overall | 60 | 0.7 | — | 0.000144897 | 8.367e-05 | 1.56328 | 3.67139 | 1.56328 | 3.67139 | 30924 | 0.0333333 | 0 | 0 | 0 | {"completed": 60} | — | 12 | — |
| always_small | easy | 20 | 1 | — | 7.50915e-05 | 6.8115e-05 | 1.71621 | 3.69571 | 1.71621 | 3.69571 | 6447 | 0 | 0 | 0 | 0 | {"completed": 20} | — | 0 | — |
| always_small | moderate | 20 | 0.15 | — | 0.000267426 | 0.000159645 | 1.76618 | 3.87822 | 1.76618 | 3.87822 | 17090 | 0.1 | 0 | 0 | 0 | {"completed": 20} | — | 11 | — |
| always_small | hard | 20 | 0.95 | — | 9.2173e-05 | 7.8945e-05 | 1.20744 | 1.76284 | 1.20744 | 1.76284 | 7387 | 0 | 0 | 0 | 0 | {"completed": 20} | — | 1 | — |
| fixed_pipeline | overall | 60 | 0.916667 | — | 0.000282916 | 0.000274085 | 1.49083 | 2.70636 | 1.49083 | 2.70636 | 41960 | 0 | 0 | 0 | 0 | {"completed": 60} | — | 5 | — |
| fixed_pipeline | easy | 20 | 1 | — | 0.000269492 | 0.000260835 | 1.2699 | 1.5306 | 1.2699 | 1.5306 | 13583 | 0 | 0 | 0 | 0 | {"completed": 20} | — | 0 | — |
| fixed_pipeline | moderate | 20 | 0.9 | — | 0.000285326 | 0.00027717 | 1.49862 | 2.68114 | 1.49862 | 2.68114 | 14226 | 0 | 0 | 0 | 0 | {"completed": 20} | — | 2 | — |
| fixed_pipeline | hard | 20 | 0.85 | — | 0.00029393 | 0.000280825 | 1.70398 | 2.85083 | 1.70398 | 2.85083 | 14151 | 0 | 0 | 0 | 0 | {"completed": 20} | — | 3 | — |
| neuroroute | overall | 60 | 0.9 | — | 0.000222219 | 9.134e-05 | 2.09273 | 4.58616 | 2.09273 | 4.58616 | 45147 | 0 | 0 | 0 | 0 | {"confidence_threshold": 59, "no_escalation_available": 1} | 0.206885 | 6 | — |
| neuroroute | easy | 20 | 1 | — | 8.2532e-05 | 6.895e-05 | 1.23634 | 1.822 | 1.23634 | 1.822 | 7110 | 0 | 0 | 0 | 0 | {"confidence_threshold": 20} | 0.0899348 | 0 | — |
| neuroroute | moderate | 20 | 0.75 | — | 0.000491789 | 0.00037318 | 3.55689 | 7.33019 | 3.55689 | 7.33019 | 30641 | 0 | 0 | 0 | 0 | {"confidence_threshold": 19, "no_escalation_available": 1} | 0.265355 | 5 | — |
| neuroroute | hard | 20 | 0.95 | — | 9.2335e-05 | 7.8945e-05 | 1.48496 | 3.43372 | 1.48496 | 3.43372 | 7396 | 0 | 0 | 0 | 0 | {"confidence_threshold": 20} | 0 | 1 | — |

## Calibration

Buckets include their lower bound. The final bucket also includes 1.0.

### always_large

| Confidence | Count | Mean confidence | Original accuracy | Rescored accuracy |
| --- | --- | --- | --- | --- |
| 0–0.5 | 7 | 0.0285714 | 0 | — |
| 0.5–0.7 | 0 | — | — | — |
| 0.7–0.9 | 0 | — | — | — |
| 0.9–1 | 53 | 0.986415 | 0.716981 | — |

### always_small

| Confidence | Count | Mean confidence | Original accuracy | Rescored accuracy |
| --- | --- | --- | --- | --- |
| 0–0.5 | 3 | 0.0333333 | 0 | — |
| 0.5–0.7 | 3 | 0.7 | 0 | — |
| 0.7–0.9 | 0 | — | — | — |
| 0.9–1 | 54 | 0.972037 | 0.777778 | — |

### fixed_pipeline

| Confidence | Count | Mean confidence | Original accuracy | Rescored accuracy |
| --- | --- | --- | --- | --- |
| 0–0.5 | 0 | — | — | — |
| 0.5–0.7 | 0 | — | — | — |
| 0.7–0.9 | 51 | 0.848918 | 0.901961 | — |
| 0.9–1 | 9 | 0.919264 | 1 | — |

### neuroroute

| Confidence | Count | Mean confidence | Original accuracy | Rescored accuracy |
| --- | --- | --- | --- | --- |
| 0–0.5 | 0 | — | — | — |
| 0.5–0.7 | 1 | 0.697534 | 1 | — |
| 0.7–0.9 | 6 | 0.869245 | 1 | — |
| 0.9–1 | 53 | 0.972518 | 0.886792 | — |

## NeuroRoute routing

| Outcome | Original count | Rescored count |
| --- | --- | --- |
| Correct and cheaper than fixed pipeline | 41 | — |
| Correct and more expensive than fixed pipeline | 13 | — |
| Correct at the same cost as fixed pipeline | 0 | — |
| Correct with no fixed pipeline run to compare | 0 | — |
| Incorrect while at least one baseline was correct | 3 | — |
| Incorrect and all baselines were incorrect | 3 | — |
| Incorrect with incomplete baseline coverage and no correct baseline observed | 0 | — |

### Cheapest correct baseline by item

| Item ID | Original outcome | Original baseline | Original cost USD | Rescored outcome | Rescored baseline | Rescored cost USD |
| --- | --- | --- | --- | --- | --- | --- |
| arc-AIMS_2009_8_26 | Correct and cheaper than fixed pipeline | always_small | 0.00015526 | — | — | — |
| arc-MCAS_1999_8_17 | Correct and cheaper than fixed pipeline | always_small | 7.083e-05 | — | — | — |
| arc-MCAS_2015_5_11 | Correct and cheaper than fixed pipeline | always_small | 6.9e-05 | — | — | — |
| arc-MCAS_2015_8_20 | Correct and cheaper than fixed pipeline | always_small | 6.854e-05 | — | — | — |
| arc-Mercury_178938 | Correct and cheaper than fixed pipeline | always_small | 6.445e-05 | — | — | — |
| arc-Mercury_190803 | Correct and cheaper than fixed pipeline | always_small | 6.426e-05 | — | — | — |
| arc-Mercury_412696 | Correct and cheaper than fixed pipeline | always_small | 7.335e-05 | — | — | — |
| arc-Mercury_7001628 | Correct and cheaper than fixed pipeline | always_small | 9.261e-05 | — | — | — |
| arc-Mercury_7008418 | Correct and cheaper than fixed pipeline | always_small | 6.426e-05 | — | — | — |
| arc-Mercury_7037345 | Correct and cheaper than fixed pipeline | always_small | 6.5e-05 | — | — | — |
| arc-Mercury_7146178 | Correct and cheaper than fixed pipeline | always_small | 8.359e-05 | — | — | — |
| arc-Mercury_7230178 | Correct and cheaper than fixed pipeline | always_small | 9.007e-05 | — | — | — |
| arc-Mercury_7267505 | Correct and cheaper than fixed pipeline | always_small | 7.428e-05 | — | — | — |
| arc-Mercury_SC_400181 | Correct and cheaper than fixed pipeline | always_small | 6.324e-05 | — | — | — |
| arc-Mercury_SC_400214 | Correct and cheaper than fixed pipeline | always_small | 6.002e-05 | — | — | — |
| arc-Mercury_SC_407288 | Correct and cheaper than fixed pipeline | always_small | 6.606e-05 | — | — | — |
| arc-Mercury_SC_415454 | Correct and cheaper than fixed pipeline | always_small | 6.769e-05 | — | — | — |
| arc-NYSEDREGENTS_2010_8_27 | Correct and cheaper than fixed pipeline | always_small | 8.597e-05 | — | — | — |
| arc-NYSEDREGENTS_2012_4_4 | Correct and cheaper than fixed pipeline | always_small | 6.606e-05 | — | — | — |
| arc-TIMSS_2003_8_pg99 | Correct and cheaper than fixed pipeline | always_small | 5.729e-05 | — | — | — |
| gsm8k-1236 | Correct and cheaper than fixed pipeline | always_small | 9.928e-05 | — | — | — |
| gsm8k-1287 | Correct and cheaper than fixed pipeline | always_small | 7.939e-05 | — | — | — |
| gsm8k-1309 | Incorrect and all baselines were incorrect | — | — | — | — | — |
| gsm8k-178 | Correct and cheaper than fixed pipeline | always_small | 7.036e-05 | — | — | — |
| gsm8k-191 | Correct and cheaper than fixed pipeline | always_small | 6.788e-05 | — | — | — |
| gsm8k-198 | Correct and cheaper than fixed pipeline | always_small | 0.00010225 | — | — | — |
| gsm8k-285 | Correct and cheaper than fixed pipeline | always_small | 5.233e-05 | — | — | — |
| gsm8k-447 | Correct and cheaper than fixed pipeline | always_small | 6.602e-05 | — | — | — |
| gsm8k-457 | Correct and cheaper than fixed pipeline | always_small | 0.00022806 | — | — | — |
| gsm8k-501 | Correct and cheaper than fixed pipeline | always_small | 7.179e-05 | — | — | — |
| gsm8k-54 | Correct and cheaper than fixed pipeline | always_small | 0.00018048 | — | — | — |
| gsm8k-569 | Correct and cheaper than fixed pipeline | always_small | 6.978e-05 | — | — | — |
| gsm8k-600 | Correct and cheaper than fixed pipeline | always_small | 6.62e-05 | — | — | — |
| gsm8k-61 | Correct and cheaper than fixed pipeline | always_small | 9.54e-05 | — | — | — |
| gsm8k-689 | Correct and cheaper than fixed pipeline | always_small | 0.00010255 | — | — | — |
| gsm8k-735 | Correct and cheaper than fixed pipeline | always_small | 7.85e-05 | — | — | — |
| gsm8k-775 | Correct and cheaper than fixed pipeline | always_small | 7.198e-05 | — | — | — |
| gsm8k-859 | Correct and cheaper than fixed pipeline | always_small | 8.735e-05 | — | — | — |
| gsm8k-864 | Correct and cheaper than fixed pipeline | always_small | 7.215e-05 | — | — | — |
| gsm8k-940 | Correct and cheaper than fixed pipeline | always_small | 9.419e-05 | — | — | — |
| squad-56de15dbcffd8e1900b4b5c8 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00019011 | — | — | — |
| squad-56e0fa5b7aa994140058e859 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00022559 | — | — | — |
| squad-56e1075ae3433e1400422afa | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00023686 | — | — | — |
| squad-56e10d2dcd28a01900c674d7 | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00022802 | — | — | — |
| squad-56e12005cd28a01900c67617 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00022734 | — | — | — |
| squad-56e1aff7cd28a01900c67a68 | Correct and more expensive than fixed pipeline | always_small | 0.00013415 | — | — | — |
| squad-56e75a9037bdd419002c3ec7 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00022204 | — | — | — |
| squad-56f851b1a6d7ea1400e1755d | Incorrect and all baselines were incorrect | — | — | — | — | — |
| squad-57097c8fed30961900e841f2 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00029149 | — | — | — |
| squad-5725d183271a42140099d23d | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.0003163 | — | — | — |
| squad-5725dc1638643c19005ace01 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00027631 | — | — | — |
| squad-572754b5dd62a815002e9b44 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00025921 | — | — | — |
| squad-572758c3dd62a815002e9b78 | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00029895 | — | — | — |
| squad-5727c3b02ca10214002d95ba | Correct and cheaper than fixed pipeline | fixed_pipeline | 0.00053109 | — | — | — |
| squad-572827fc3acd2414000df5bb | Correct and more expensive than fixed pipeline | fixed_pipeline | 0.00027803 | — | — | — |
| squad-572883153acd2414000dfa6f | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00031443 | — | — | — |
| squad-572966ebaf94a219006aa391 | Incorrect and all baselines were incorrect | — | — | — | — | — |
| squad-57296d1b1d0469140077940d | Correct and more expensive than fixed pipeline | always_small | 8.375e-05 | — | — | — |
| squad-572985011d04691400779501 | Correct and cheaper than fixed pipeline | always_small | 5.798e-05 | — | — | — |
| squad-5729f4b41d0469140077968b | Incorrect while at least one baseline was correct | fixed_pipeline | 0.00031853 | — | — | — |

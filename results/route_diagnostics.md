# NeuroRoute route diagnostics

Source `results/raw/live-test-2026-12-06.jsonl`. A dash marks an unavailable field or baseline choice.

## Incorrect items

| Item ID | Difficulty | Result | Estimated difficulty | Risk | Needs retrieval | Needs tool | Planned nodes | Executed nodes | Escalations (failure) | Stop reason | Prediction | Gold | Estimator latency (s) | Total latency (s) | Cheapest correct baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arc-MCAS_1999_8_17 | easy | incorrect | — | — | — | — | — | none | none | max_latency_s |  | D | 18.1997 | 18.1997 | always_small |
| arc-Mercury_7001628 | easy | incorrect | — | — | — | — | — | none | none | max_latency_s |  | C | 26.3275 | 26.3275 | always_small |
| gsm8k-1236 | hard | incorrect | — | — | — | — | — | none | none | max_latency_s |  | 84 | 18.0486 | 18.0486 | always_small |
| squad-56f851b1a6d7ea1400e1755d | moderate | incorrect | — | — | — | — | — | none | none | max_latency_s |  | backing for the uprising | 17.3989 | 17.3989 | — |
| arc-Mercury_178938 | easy | incorrect | — | — | — | — | — | none | none | max_latency_s |  | B | 20.7937 | 20.7937 | always_small |
| squad-57097c8fed30961900e841f2 | moderate | incorrect | — | — | — | — | — | none | none | max_latency_s |  | Welfare Cash Card | 19.4058 | 19.4058 | fixed_pipeline |
| squad-5727c3b02ca10214002d95ba | moderate | incorrect | — | — | — | — | — | none | none | max_latency_s |  | Charles W. Eliot | 32.3024 | 32.3024 | fixed_pipeline |
| arc-MCAS_2015_8_20 | easy | incorrect | — | — | — | — | — | none | none | max_latency_s |  | C | 22.8029 | 22.8029 | always_small |
| squad-5729f4b41d0469140077968b | moderate | incorrect | — | — | — | — | — | llm | none | max_latency_s | CD28 | CD4 co-receptor | 4.22587 | 8.86792 | fixed_pipeline |
| gsm8k-1309 | hard | incorrect | — | — | — | — | — | llm | none | max_latency_s | $2,180 | 2280 | 4.5611 | 8.92985 | — |
| squad-572966ebaf94a219006aa391 | moderate | incorrect | — | — | — | — | — | none | none | max_latency_s |  | heterokontophyte | 21.6335 | 21.6335 | — |
| squad-572883153acd2414000dfa6f | moderate | incorrect | — | — | — | — | — | none | none | max_latency_s |  | patrimonial feudalism | 8.80177 | 8.80177 | fixed_pipeline |
| arc-NYSEDREGENTS_2010_8_27 | easy | incorrect | — | — | — | — | — | llm, sample_1, sample_2 | none | confidence_threshold | 1 | 1 | 3.9503 | 7.92709 | — |
| squad-572758c3dd62a815002e9b78 | moderate | incorrect | — | — | — | — | — | llm, sample_1, sample_2 | none | confidence_threshold | Чингис хаан | Chinggis Khaan | 1.0533 | 3.87196 | fixed_pipeline |

## Easy items

| Item ID | Difficulty | Result | Estimated difficulty | Risk | Needs retrieval | Needs tool | Planned nodes | Executed nodes | Escalations (failure) | Stop reason | Prediction | Gold | Estimator latency (s) | Total latency (s) | Cheapest correct baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arc-MCAS_1999_8_17 | easy | incorrect | — | — | — | — | — | none | none | max_latency_s |  | D | 18.1997 | 18.1997 | always_small |
| arc-Mercury_7230178 | easy | correct | — | — | — | — | — | llm, sample_1 | none | max_latency_s | C | C | 2.69978 | 12.317 | always_small |
| arc-Mercury_7001628 | easy | incorrect | — | — | — | — | — | none | none | max_latency_s |  | C | 26.3275 | 26.3275 | always_small |
| arc-Mercury_7146178 | easy | correct | — | — | — | — | — | llm, sample_1 | none | max_latency_s | C | C | 4.13561 | 8.99805 | always_small |
| arc-Mercury_412696 | easy | correct | — | — | — | — | — | llm | none | max_latency_s | A | A | 4.30565 | 8.4009 | always_small |
| arc-Mercury_178938 | easy | incorrect | — | — | — | — | — | none | none | max_latency_s |  | B | 20.7937 | 20.7937 | always_small |
| arc-Mercury_SC_407288 | easy | correct | — | — | — | — | — | llm | none | max_latency_s | D | D | 4.26797 | 8.51702 | always_small |
| arc-NYSEDREGENTS_2012_4_4 | easy | correct | — | — | — | — | — | llm | none | max_latency_s | B | B | 4.41235 | 8.5099 | always_small |
| arc-Mercury_7037345 | easy | correct | — | — | — | — | — | llm, sample_1 | none | max_latency_s | B | B | 0.797532 | 9.10817 | always_small |
| arc-TIMSS_2003_8_pg99 | easy | correct | — | — | — | — | — | llm | none | max_latency_s | C | C | 3.97423 | 8.27088 | always_small |
| arc-MCAS_2015_8_20 | easy | incorrect | — | — | — | — | — | none | none | max_latency_s |  | C | 22.8029 | 22.8029 | always_small |
| arc-Mercury_190803 | easy | correct | — | — | — | — | — | llm | none | max_latency_s | B | B | 4.5226 | 29.719 | always_small |
| arc-Mercury_SC_400181 | easy | correct | — | — | — | — | — | llm | none | max_latency_s | C | C | 4.34087 | 8.60656 | always_small |
| arc-AIMS_2009_8_26 | easy | correct | — | — | — | — | — | llm | none | max_latency_s | D | D | 4.6337 | 9.23101 | always_small |
| arc-Mercury_SC_415454 | easy | correct | — | — | — | — | — | llm, sample_1, sample_2 | none | max_latency_s | B | B | 0.840956 | 42.5068 | always_small |
| arc-NYSEDREGENTS_2010_8_27 | easy | incorrect | — | — | — | — | — | llm, sample_1, sample_2 | none | confidence_threshold | 1 | 1 | 3.9503 | 7.92709 | — |
| arc-Mercury_7267505 | easy | correct | — | — | — | — | — | llm, sample_1, sample_2 | none | max_latency_s | A | A | 0.873471 | 14.0586 | always_small |
| arc-Mercury_SC_400214 | easy | correct | — | — | — | — | — | llm, sample_1, sample_2 | none | max_latency_s | A | A | 1.58296 | 13.6158 | always_small |
| arc-Mercury_7008418 | easy | correct | — | — | — | — | — | llm, sample_1, sample_2 | none | max_latency_s | C | C | 0.819512 | 9.01355 | always_small |
| arc-MCAS_2015_5_11 | easy | correct | — | — | — | — | — | llm, sample_1, sample_2 | none | confidence_threshold | D | D | 0.728235 | 6.65566 | always_small |

## Estimator retrieval flags and initial model tier

| Difficulty | Estimator needs retrieval | Initial answer model tier | Items |
| --- | --- | --- | --- |
| easy | — | — | 20 |
| hard | — | — | 20 |
| moderate | — | — | 20 |

## Latency budget before execution

The effective budget is the recorded first plan's latency cap.

| Item ID | Difficulty | Estimator latency before execution (s) | Configured risk budget (s) | Effective plan budget (s) | Share used by estimator |
| --- | --- | --- | --- | --- | --- |
| arc-MCAS_1999_8_17 | easy | 18.1997 | — | — | — |
| squad-56e75a9037bdd419002c3ec7 | moderate | 0.770347 | — | — | — |
| arc-Mercury_7230178 | easy | 2.69978 | — | — | — |
| gsm8k-501 | hard | 4.53419 | — | — | — |
| arc-Mercury_7001628 | easy | 26.3275 | — | — | — |
| arc-Mercury_7146178 | easy | 4.13561 | — | — | — |
| gsm8k-859 | hard | 4.13801 | — | — | — |
| gsm8k-1236 | hard | 18.0486 | — | — | — |
| gsm8k-735 | hard | 0.808993 | — | — | — |
| gsm8k-689 | hard | 2.11084 | — | — | — |
| squad-56f851b1a6d7ea1400e1755d | moderate | 17.3989 | — | — | — |
| arc-Mercury_412696 | easy | 4.30565 | — | — | — |
| gsm8k-178 | hard | 4.06318 | — | — | — |
| arc-Mercury_178938 | easy | 20.7937 | — | — | — |
| arc-Mercury_SC_407288 | easy | 4.26797 | — | — | — |
| gsm8k-191 | hard | 1.97283 | — | — | — |
| squad-56e1aff7cd28a01900c67a68 | moderate | 1.94777 | — | — | — |
| squad-57097c8fed30961900e841f2 | moderate | 19.4058 | — | — | — |
| gsm8k-1287 | hard | 4.64224 | — | — | — |
| squad-56de15dbcffd8e1900b4b5c8 | moderate | 4.41689 | — | — | — |
| arc-NYSEDREGENTS_2012_4_4 | easy | 4.41235 | — | — | — |
| squad-5727c3b02ca10214002d95ba | moderate | 32.3024 | — | — | — |
| arc-Mercury_7037345 | easy | 0.797532 | — | — | — |
| arc-TIMSS_2003_8_pg99 | easy | 3.97423 | — | — | — |
| gsm8k-457 | hard | 4.66327 | — | — | — |
| gsm8k-940 | hard | 4.60274 | — | — | — |
| arc-MCAS_2015_8_20 | easy | 22.8029 | — | — | — |
| gsm8k-775 | hard | 1.69547 | — | — | — |
| gsm8k-569 | hard | 4.17357 | — | — | — |
| squad-572754b5dd62a815002e9b44 | moderate | 4.42233 | — | — | — |
| squad-5729f4b41d0469140077968b | moderate | 4.22587 | — | — | — |
| arc-Mercury_190803 | easy | 4.5226 | — | — | — |
| gsm8k-61 | hard | 4.40336 | — | — | — |
| gsm8k-1309 | hard | 4.5611 | — | — | — |
| arc-Mercury_SC_400181 | easy | 4.34087 | — | — | — |
| arc-AIMS_2009_8_26 | easy | 4.6337 | — | — | — |
| squad-572966ebaf94a219006aa391 | moderate | 21.6335 | — | — | — |
| squad-57296d1b1d0469140077940d | moderate | 4.56057 | — | — | — |
| gsm8k-198 | hard | 4.29795 | — | — | — |
| squad-5725d183271a42140099d23d | moderate | 4.35584 | — | — | — |
| squad-56e0fa5b7aa994140058e859 | moderate | 4.13837 | — | — | — |
| squad-56e1075ae3433e1400422afa | moderate | 4.28195 | — | — | — |
| gsm8k-447 | hard | 4.3229 | — | — | — |
| gsm8k-285 | hard | 0.749989 | — | — | — |
| arc-Mercury_SC_415454 | easy | 0.840956 | — | — | — |
| squad-572985011d04691400779501 | moderate | 0.650278 | — | — | — |
| squad-56e12005cd28a01900c67617 | moderate | 0.761337 | — | — | — |
| squad-5725dc1638643c19005ace01 | moderate | 0.748111 | — | — | — |
| squad-572883153acd2414000dfa6f | moderate | 8.80177 | — | — | — |
| arc-NYSEDREGENTS_2010_8_27 | easy | 3.9503 | — | — | — |
| squad-572827fc3acd2414000df5bb | moderate | 3.99979 | — | — | — |
| squad-56e10d2dcd28a01900c674d7 | moderate | 0.619612 | — | — | — |
| gsm8k-864 | hard | 0.865559 | — | — | — |
| gsm8k-600 | hard | 4.11548 | — | — | — |
| arc-Mercury_7267505 | easy | 0.873471 | — | — | — |
| squad-572758c3dd62a815002e9b78 | moderate | 1.0533 | — | — | — |
| arc-Mercury_SC_400214 | easy | 1.58296 | — | — | — |
| gsm8k-54 | hard | 2.06306 | — | — | — |
| arc-Mercury_7008418 | easy | 0.819512 | — | — | — |
| arc-MCAS_2015_5_11 | easy | 0.728235 | — | — | — |

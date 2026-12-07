# NeuroRoute live benchmark diagnostics

Source `results/raw/live-test-2026-12-06.jsonl` (240 rows).

## Always-large incorrect responses

A dash indicates unavailable information. Run stop reasons describe the system run. Provider finish reasons identify how generation ended.

| Generation outcome | Incorrect rows |
| --- | --- |
| Confirmed max-token truncation | 0 |
| Confirmed normal finish, wrong answer | 0 |
| Other recorded finish reason | 0 |
| Generation finish unavailable | 32 |
| Total | 32 |

| Item ID | Difficulty | Run status | Run stop reason | Finish reason | Output tokens | Truncated by max_tokens | Prediction preview |
| --- | --- | --- | --- | --- | --- | --- | --- |
| squad-56e75a9037bdd419002c3ec7 | moderate | ok | completed | — | — | unknown | A common punishment in Singapore is caning, which is a corporal punishment involving the… |
| gsm8k-1236 | hard | ok | completed | — | — | unknown | There were 102 grapes at the beginning. |
| gsm8k-735 | hard | ok | completed | — | — | unknown | Candidate C received 30 votes. |
| gsm8k-689 | hard | ok | completed | — | — | unknown | 10 lollipops and 10 candies will cost $12.00. |
| squad-56f851b1a6d7ea1400e1755d | moderate | ok | completed | — | — | unknown | Luther denied the rebels the right to use violence and armed resistance against their… |
| gsm8k-178 | hard | ok | completed | — | — | unknown | The total number of crabs the three have together is 108. |
| gsm8k-191 | hard | ok | completed | — | — | unknown | The flock needs approximately 5 pounds of insects per day. This is calculated by… |
| squad-56e1aff7cd28a01900c67a68 | moderate | ok | completed | — | — | unknown | The most basic iteration of a Turing machine is the deterministic single-tape Turing… |
| squad-57097c8fed30961900e841f2 | moderate | ok | completed | — | — | unknown | Alec Shelbrooke proposed that payments of benefits be made on a weekly basis. |
| squad-56de15dbcffd8e1900b4b5c8 | moderate | ok | completed | — | — | unknown | Emma Watson married her partner, but the specific name is not provided in the context.… |
| squad-5727c3b02ca10214002d95ba | moderate | ok | completed | — | — | unknown | No U.S. president has eliminated a Christian position from the curriculum, as the… |
| gsm8k-775 | hard | ok | completed | — | — | unknown | Henry will have 10 wheels left. He needs 228 wheels for the cars (57 * 4) and 146 wheels… |
| gsm8k-569 | hard | ok | completed | — | — | unknown | Mitchell made $84 (21 lemonades * $4), which is $21 more than Liam's $63. |
| squad-572754b5dd62a815002e9b44 | moderate | ok | max_latency_s | — | — | unknown | ABC's first logo was introduced in 1956. |
| squad-5729f4b41d0469140077968b | moderate | ok | completed | — | — | unknown | The co-receptors CD4 and CD8 recruit intracellular molecules such as Lck (lymphocyte-… |
| gsm8k-61 | hard | ok | completed | — | — | unknown | Janet paid a total of $1430. This is calculated by adding the material cost ($500) and… |
| gsm8k-1309 | hard | ok | completed | — | — | unknown | They raised a total of $1850. |
| squad-572966ebaf94a219006aa391 | moderate | ok | completed | — | — | unknown | Another word for diatom is phytoplankton, though this is a broader category. More… |
| gsm8k-198 | hard | ok | completed | — | — | unknown | Elaine has a total of 200 Pokemon cards now. |
| squad-5725d183271a42140099d23d | moderate | ok | completed | — | — | unknown | In 1940, approximately 1.5% of the population in Fresno was Asian. |
| squad-56e0fa5b7aa994140058e859 | moderate | ok | max_latency_s | — | — | unknown | The New York Herald Tribune published its Tesla article on June 22, 1919. |
| squad-56e1075ae3433e1400422afa | moderate | ok | completed | — | — | unknown | Nikola Tesla sought investors in the United States, particularly in New York City, prior… |
| gsm8k-447 | hard | ok | max_latency_s | — | — | unknown | Joey is now winning by 15 points. |
| gsm8k-285 | hard | ok | completed | — | — | unknown | Ann's brother is currently 18 years old, so he will be 21 years old in 3 years. |
| squad-56e12005cd28a01900c67617 | moderate | ok | completed | — | — | unknown | Nikola Tesla was not known for being prejudiced against any specific group of people;… |
| squad-5725dc1638643c19005ace01 | moderate | ok | completed | — | — | unknown | The first problem encountered during the plugs-out test was a failure in the cabin… |
| squad-572883153acd2414000dfa6f | moderate | ok | completed | — | — | unknown | Kublai Khan's government compromised with the traditional Mongol tribal system,… |
| arc-NYSEDREGENTS_2010_8_27 | easy | ok | completed | — | — | unknown | 1 |
| squad-572827fc3acd2414000df5bb | moderate | ok | completed | — | — | unknown | Approximately 30% of households in Jacksonville are one-person households. |
| squad-56e10d2dcd28a01900c674d7 | moderate | ok | completed | — | — | unknown | Tesla claimed to be able to transmit wireless energy and information across the globe… |
| squad-572758c3dd62a815002e9b78 | moderate | ok | completed | — | — | unknown | The Mongolian spelling of Genghis Khan is Чингис хаан (Chingis Khaan). |
| gsm8k-54 | hard | ok | completed | — | — | unknown | The family now has 31 kittens. The 7 adopted kittens plus Patchy's 21 (3 times 7) and… |

## NeuroRoute stop reasons

| Difficulty | Stop reason | Items | Correct | Incorrect |
| --- | --- | --- | --- | --- |
| overall | confidence_threshold | 12 | 10 | 2 |
| overall | max_latency_s | 48 | 36 | 12 |
| easy | confidence_threshold | 2 | 1 | 1 |
| easy | max_latency_s | 18 | 14 | 4 |
| moderate | confidence_threshold | 6 | 5 | 1 |
| moderate | max_latency_s | 14 | 8 | 6 |
| hard | confidence_threshold | 4 | 4 | 0 |
| hard | max_latency_s | 16 | 14 | 2 |

### Incorrect items with budget stops

| Difficulty | Latency | Cost | Either budget |
| --- | --- | --- | --- |
| overall | 12 | 0 | 12 |
| easy | 4 | 0 | 4 |
| moderate | 6 | 0 | 6 |
| hard | 2 | 0 | 2 |

## Per-difficulty system metrics

| System | Difficulty | Items | Accuracy | Mean cost (USD) | Mean latency (s) | Parse failures | Latency or cost stops |
| --- | --- | --- | --- | --- | --- | --- | --- |
| always_large | easy | 20 | 95.0% | 0.00019032 | 4.95877 | 0 | 2 |
| always_large | hard | 20 | 35.0% | 0.00033368 | 5.80791 | 0 | 3 |
| always_large | moderate | 20 | 10.0% | 0.00031568 | 4.21786 | 0 | 2 |
| always_small | easy | 20 | 95.0% | 7.47315e-05 | 4.77112 | 0 | 2 |
| always_small | hard | 20 | 95.0% | 9.9481e-05 | 7.41941 | 0 | 4 |
| always_small | moderate | 20 | 10.0% | 0.000323692 | 10.167 | 4 | 4 |
| fixed_pipeline | easy | 20 | 90.0% | 0.000246587 | 5.47425 | 0 | 3 |
| fixed_pipeline | hard | 20 | 85.0% | 0.000287576 | 6.93982 | 0 | 4 |
| fixed_pipeline | moderate | 20 | 90.0% | 0.00024707 | 4.11558 | 0 | 2 |
| neuroroute | easy | 20 | 75.0% | 0.000307458 | 14.679 | 0 | 18 |
| neuroroute | hard | 20 | 90.0% | 0.000310966 | 8.86159 | 0 | 16 |
| neuroroute | moderate | 20 | 65.0% | 0.00043186 | 12.4563 | 1 | 14 |

## NeuroRoute estimator overhead

| Difficulty | Items | Estimator cost (USD) | Share of cost | Estimator latency (s) | Share of latency |
| --- | --- | --- | --- | --- | --- |
| overall | 60 | 0.0104108 | 49.6% | 356.338 | 49.5% |
| easy | 20 | 0.00368735 | 60.0% | 135.01 | 46.0% |
| moderate | 20 | 0.00327221 | 37.9% | 140.495 | 56.4% |
| hard | 20 | 0.00345125 | 55.5% | 80.8334 | 45.6% |

## Oracle router

For each item, the oracle chooses the cheapest correct baseline. Equal costs are resolved by system name. The all-item mean assigns zero cost when the oracle abstains because every baseline missed.

| System | Items evaluated | Correct | Accuracy | Mean cost (USD) |
| --- | --- | --- | --- | --- |
| Oracle | 60 | 56 | 93.3% | 0.000125001 |
| Fixed pipeline | 60 | 53 | 88.3% | 0.000260411 |

The oracle's mean cost on answerable items was 0.000133929 USD.

| Baseline | Items chosen |
| --- | --- |
| always_small | 39 |
| always_large | 1 |
| fixed_pipeline | 16 |
| No baseline correct | 4 |

## Retries and latency

Provider retry counts are recorded for 0 of 240 rows. The first two groups count rows with explicit retry telemetry.

| Provider retry evidence | Rows | Mean recorded latency (s) |
| --- | --- | --- |
| With retries | — | — |
| Without retries | — | — |
| Retry count unavailable | 240 | 7.48905 |

Recorded latency agrees with the sum of estimator and node latency for 240 of 240 rows. The log has no separate backoff or inter-item sleep timings, so their inclusion cannot be determined. The node attempt index and escalation steps identify orchestration attempts.

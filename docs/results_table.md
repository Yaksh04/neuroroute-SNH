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

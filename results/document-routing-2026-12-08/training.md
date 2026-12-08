# Document routing study

Both policies ran on the same training document items. The conditional policy advances if it matches or improves accuracy and lowers mean cost.

| Policy | Correct | Mean USD | Mean seconds | Tokens | Fallbacks | API errors |
| --- | --- | --- | --- | --- | --- | --- |
| control | 20/30 | 0.00098596 | 11.340 | 64366 | 0 | 0 |
| conditional | 19/30 | 0.00070380 | 6.712 | 43242 | 0 | 0 |

| Policy | Node | Uncached records | Total USD |
| --- | --- | --- | --- |
| control | estimator | 30 | 0.00000000 |
| control | llm | 30 | 0.00834490 |
| control | sample_ | 54 | 0.01565314 |
| control | verifier | 11 | 0.00558080 |
| conditional | estimator | 30 | 0.00000000 |
| conditional | llm | 30 | 0.00842797 |
| conditional | sample_ | 22 | 0.00710428 |
| conditional | verifier | 11 | 0.00558160 |

| Paired outcome | Item IDs |
| --- | --- |
| Correct only with conditional review | None |
| Correct only with control | squad-5728fd3c3f37b31900477f2b |

Independent model calls can produce different answers across policies.

Selected policy **control**. The frozen configuration is `selected.yaml`.

| Run ID | SHA-256 |
| --- | --- |
| document-train-2026-12-08-control | f51a9e0b10049018f489fed96d8a19961d7cac43ad4aa5e4785304966970586d |
| document-train-2026-12-08-conditional | 480b51a2dfcd5df11806491cc8eb3e3261c13f8e859e6c0d47491231d69992a2 |

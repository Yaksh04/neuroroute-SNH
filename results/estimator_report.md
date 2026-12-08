# Estimator source holdouts

Labels from `data/route_labels.merged.jsonl`. CV majority predictions use each fold's training labels. Each held-out evaluation fits its classifier, majority baseline, and fallback threshold on the other sources. Precision and recall use zero when their denominator is zero.

## Hold out arc_easy

### Five-fold CV accuracy: 93.3% (56/60)

Majority-class baseline accuracy 53.3%.

| Binary retrieval accuracy | Retrieval precision | Retrieval recall |
| --- | --- | --- |
| 93.3% | 90.0% | 96.4% |

| Actual / predicted | direct_small | needs_retrieval |
| --- | --- | --- |
| direct_small | 29 | 3 |
| needs_retrieval | 1 | 27 |

| Source | Items | Accuracy | Prompted fallback rate |
| --- | --- | --- | --- |
| gsm8k | 30 | 96.7% | 0.0% |
| squad | 30 | 90.0% | 0.0% |

CV fallback threshold 0.0000, fallback rate 0.0%

### Held-out arc_easy accuracy: 86.7% (26/30)

Majority-class baseline accuracy 100.0%.

| Binary retrieval accuracy | Retrieval precision | Retrieval recall |
| --- | --- | --- |
| 86.7% | 0.0% | 0.0% |

| Actual / predicted | direct_small | needs_retrieval |
| --- | --- | --- |
| direct_small | 26 | 4 |
| needs_retrieval | 0 | 0 |

| Source | Items | Accuracy | Prompted fallback rate |
| --- | --- | --- | --- |
| arc_easy | 30 | 86.7% | 0.0% |

## Hold out squad

### Five-fold CV accuracy: 98.3% (59/60)

Majority-class baseline accuracy 98.3%.

| Binary retrieval accuracy | Retrieval precision | Retrieval recall |
| --- | --- | --- |
| 98.3% | 0.0% | 0.0% |

| Actual / predicted | direct_small | needs_retrieval |
| --- | --- | --- |
| direct_small | 59 | 0 |
| needs_retrieval | 1 | 0 |

| Source | Items | Accuracy | Prompted fallback rate |
| --- | --- | --- | --- |
| arc_easy | 30 | 100.0% | 0.0% |
| gsm8k | 30 | 96.7% | 0.0% |

CV fallback threshold 0.0000, fallback rate 0.0%

Single-class CV folds 1. These folds use the training majority prediction with confidence 0.

### Held-out squad accuracy: 10.0% (3/30)

Majority-class baseline accuracy 10.0%.

| Binary retrieval accuracy | Retrieval precision | Retrieval recall |
| --- | --- | --- |
| 10.0% | 0.0% | 0.0% |

| Actual / predicted | direct_small | needs_retrieval |
| --- | --- | --- |
| direct_small | 3 | 0 |
| needs_retrieval | 27 | 0 |

| Source | Items | Accuracy | Prompted fallback rate |
| --- | --- | --- | --- |
| squad | 30 | 10.0% | 0.0% |

## Hold out gsm8k

### Five-fold CV accuracy: 91.7% (55/60)

Majority-class baseline accuracy 55.0%.

| Binary retrieval accuracy | Retrieval precision | Retrieval recall |
| --- | --- | --- |
| 91.7% | 89.3% | 92.6% |

| Actual / predicted | direct_small | needs_retrieval |
| --- | --- | --- |
| direct_small | 30 | 3 |
| needs_retrieval | 2 | 25 |

| Source | Items | Accuracy | Prompted fallback rate |
| --- | --- | --- | --- |
| arc_easy | 30 | 96.7% | 0.0% |
| squad | 30 | 86.7% | 0.0% |

CV fallback threshold 0.0000, fallback rate 0.0%

### Held-out gsm8k accuracy: 96.7% (29/30)

Majority-class baseline accuracy 96.7%.

| Binary retrieval accuracy | Retrieval precision | Retrieval recall |
| --- | --- | --- |
| 96.7% | 0.0% | 0.0% |

| Actual / predicted | direct_small | needs_retrieval |
| --- | --- | --- |
| direct_small | 29 | 0 |
| needs_retrieval | 1 | 0 |

| Source | Items | Accuracy | Prompted fallback rate |
| --- | --- | --- | --- |
| gsm8k | 30 | 96.7% | 0.0% |

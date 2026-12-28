# ThreatLens AI — Model Benchmark

## Dataset

CIC-IDS2017 — Friday DDoS and PortScan traffic captures.

## Evaluation setup

- Training records: 348,560
- Testing records: 87,141
- Features: 78
- Split: 80% training / 20% testing
- Random state: 42
- Exact feature-record overlap: 0

## Model comparison

| Metric          | Random Forest |    XGBoost |
| --------------- | ------------: | ---------: |
| Accuracy        |      99.9885% |   99.9943% |
| Macro Precision |      99.9918% |   99.9956% |
| Macro Recall    |      99.9854% |   99.9935% |
| Macro F1-score  |      99.9886% |   99.9946% |
| Training time   |     27.87 sec |  22.53 sec |
| Inference time  |    0.3552 sec | 0.1596 sec |
| Errors          |            10 |          5 |

## Current conclusion

XGBoost achieved the strongest results on the current random test split and is the leading candidate for further evaluation.

## Limitation

Both training and testing records originate from Friday capture data. Performance on unseen capture periods and networks remains to be evaluated.

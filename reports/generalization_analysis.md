# ThreatLens AI — Generalization Analysis

## Experiment 1: Original Random Split

- Model: XGBoost multiclass
- Accuracy: 99.9943%
- Macro F1-score: 99.9946%
- Dataset: Combined Friday DDoS and PortScan captures
- Evaluation: Stratified random 80/20 split

## Experiment 2: Cross-Capture Evaluation

- Model: Binary XGBoost
- Training: DDoS capture (BENIGN + DDoS)
- Testing: PortScan capture (BENIGN + PortScan)
- Accuracy: 57.2734%
- Attack precision: 6.67%
- Attack recall: 0.0011%
- Attack F1-score: 0.000022

Observation: The DDoS-trained model failed to detect most PortScan attacks.

## Experiment 3: PortScan Same-Capture Evaluation

- Model: Binary XGBoost
- Training: 80% of PortScan capture
- Testing: 20% of PortScan capture
- Accuracy: 99.9906%
- Precision: 99.9945%
- Recall: 99.9835%
- F1-score: 99.9890%
- ROC-AUC: 99.9986%

Observation: PortScan traffic is highly learnable under a random split of the same capture.

## Overall Findings

The experiments reveal a significant difference between random-split performance and cross-capture performance.

ThreatLens AI requires further investigation into distribution shift, capture-specific patterns, and generalization to unseen attack families.

## Limitations

The cross-capture experiment changes both the attack family and benign capture source. Therefore, the observed performance drop cannot be attributed exclusively to the unseen attack family.

These results do not yet establish generalization across different capture days, networks, or environments.

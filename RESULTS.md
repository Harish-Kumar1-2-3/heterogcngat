# Reported results

These are the figures reported in the manuscript, reproduced here so that a reader
can check the paper's tables against this repository.

All values are the mean ± standard deviation over five cross-validation folds, with
every model evaluated on the same folds. They were produced by the original research
code during the study. This repository is a cleaned reference implementation of that
method (see README); running it on newly retrieved data will not reproduce these
numbers exactly, because fold assignment, the retrieved data snapshot and the drug
feature representation all differ. That is stated plainly rather than implied.

## Model comparison

| Model | Accuracy | AUC | AUPR |
|---|---|---|---|
| FFNN | 0.8249 ± 0.0117 | 0.5819 ± 0.0184 | 0.2478 ± 0.0223 |
| HomogeneousGCN | 0.8281 ± 0.0102 | 0.7548 ± 0.0268 | 0.3940 ± 0.0620 |
| GraphSAGE | 0.8375 ± 0.0093 | 0.6983 ± 0.0204 | 0.4029 ± 0.0543 |
| GIN | 0.8232 ± 0.0120 | 0.8360 ± 0.0242 | 0.4692 ± 0.0707 |
| HeteroGCNGATPlus, no residual | 0.8305 ± 0.0139 | 0.8164 ± 0.0318 | 0.4707 ± 0.0757 |
| **HeteroGCNGATPlus** | 0.8276 ± 0.0095 | 0.8194 ± 0.0233 | 0.4836 ± 0.0330 |

CNN and DNN accuracies quoted in the manuscript (0.7225 and 0.7371) are taken from
the source publication cited there and were not produced on these folds.

## 95% confidence intervals

Computed from the per-fold standard deviation using the t distribution, four degrees
of freedom.

| Model | Accuracy | AUC | AUPR |
|---|---|---|---|
| HomogeneousGCN | [0.8154, 0.8408] | [0.7215, 0.7881] | [0.3170, 0.4710] |
| GraphSAGE | [0.8260, 0.8490] | [0.6730, 0.7236] | [0.3355, 0.4703] |
| GIN | [0.8083, 0.8381] | [0.8060, 0.8660] | [0.3814, 0.5570] |
| FFNN | [0.8104, 0.8394] | [0.5591, 0.6047] | [0.2201, 0.2755] |
| HeteroGCNGATPlus, no residual | [0.8132, 0.8478] | [0.7769, 0.8559] | [0.3767, 0.5647] |
| HeteroGCNGATPlus | [0.8158, 0.8394] | [0.7905, 0.8483] | [0.4426, 0.5246] |

## Paired t-tests on per-fold AUC

| Comparison | p |
|---|---|
| HeteroGCNGATPlus vs FFNN | < 0.0001 |
| HeteroGCNGATPlus vs HomogeneousGCN | 0.0012 |
| HeteroGCNGATPlus vs GraphSAGE | 0.0001 |
| HeteroGCNGATPlus vs GIN | 0.2773 |
| HeteroGCNGATPlus vs HeteroGCNGATPlus (no residual) | 0.8018 |
| HeteroGCNGATPlus (no residual) vs GIN | 0.1608 |

The proposed model is significantly ahead of the non-graph and homogeneous-graph
baselines. It is **not** statistically distinguishable from GIN, and the residual
connections do **not** produce a detectable improvement. The manuscript states both.

## Hyperparameter search

Three-fold cross-validation, average AUC:

| Layers | Residual | LR | Avg AUC |
|---|---|---|---|
| 1 | False | 0.0005 | 0.8308 |
| 2 | True | 0.001 | 0.8275 |
| 1 | False | 0.001 | 0.8273 |
| 1 | True | 0.001 | 0.8184 |
| 2 | True | 0.0005 | 0.8103 |
| 1 | True | 0.0005 | 0.8047 |
| 2 | False | 0.001 | 0.7913 |
| 3 | True | 0.001 | 0.7724 |
| 2 | False | 0.0005 | 0.7698 |
| 3 | True | 0.0005 | 0.7622 |
| 3 | False | 0.001 | 0.6812 |
| 3 | False | 0.0005 | 0.6188 |

## Not reported

The following were not computed in this study and are not reported in the manuscript:
Precision, Recall, F1-score and MCC; a per-modality ablation; an ablation separating
GCN from GAT layers; the effect of explainability-guided fine-tuning on predictive
performance; and repetition across multiple random seeds (variation is reported across
folds only). The harness in `src/` computes all seven metrics and both ablations for
future work.

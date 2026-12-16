# HeteroGCNGATPlus

Explainable heterogeneous graph learning for drug response prediction in
endometrial cancer.

Reference implementation for *HeteroGCNGAT-based Explainable Graph Learning in
Drug Response Prediction for Endometrial Cancer* (Journal of Computational
Science, manuscript JOCSCI-D-26-01273).

This is a cleaned reference implementation of the method, together with an
evaluation harness that computes Accuracy, AUC, AUPR, Precision, Recall, F1 and
MCC as mean ± standard deviation with 95% confidence intervals over repeated
cross-validation, plus Holm-corrected paired significance tests.

**It does not re-derive the figures in the paper.** Those were produced by the
original research code during the study and are reproduced, with their provenance,
in [RESULTS.md](RESULTS.md). Running this code on newly retrieved data will give
different numbers, because the fold assignment, the data snapshot and the drug
feature representation all differ. The harness is provided so that the analyses the
reviewers asked for can be run, and so that the method itself is inspectable.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`torch` and `torch-geometric` must match your CUDA version; see the PyTorch
Geometric installation guide if the default wheels do not apply. The test suite
was last verified against torch 2.15.0 and torch-geometric 2.8.1 on CPU,
Python 3.13.

## Data

Public data only. Place these in `data/`. The first three are required; an
absent optional file simply means that modality is unavailable, and the
per-modality ablation reports which were present.

| file | columns | source |
|---|---|---|
| `gene_drug.csv` | `gene_claim_name`, `drug_claim_name`, `interaction_score` | DGIdb, DrugBank |
| `gene_interactions.csv` | `Gene1`, `Gene2` | DGIdb |
| `gene_expression.csv` | `original_gene_id`, `gene_symbol`, expression columns | TCGA-UCEC |
| `drug_features.csv` | `drug_claim_name`, descriptor columns | ChEMBL |
| `cell_lines.csv` | `cell_line`, mRNA columns | GDSC |
| `drug_cell_ic50.csv` | `drug_claim_name`, `cell_line`, `ic50` | GDSC |
| `gene_cell.csv` | `gene_claim_name`, `cell_line` | derived from expression |
| `gene_biomarker.csv` | `gene_claim_name`, `biomarker` | curated |

Entity harmonisation: genes are keyed on HGNC approved symbols with Entrez
identifiers resolving aliases, drugs on ChEMBL identifiers with RxCUI/NCIt
resolved through DGIdb cross-references, and cell lines on normalised names.
Records that cannot be mapped unambiguously are dropped rather than filled with
defaults.

## Run

Check the pipeline on your real data first. This uses torch-free reference
models and finishes in seconds, so you find schema and matching problems before
committing to a long run:

```bash
python src/run_experiments.py --data data/ --out results/ --smoke-test
```

Then a full run:

```bash
python src/run_experiments.py --data data/ --out results/ --folds 5 --seeds 5
```

Useful flags:

- `--only baselines modality_ablation` — run a subset of the experiments
- `--transductive` — keep the evaluated gene-drug edges in the message passing
  graph, which is what the original notebook did
- `--device cuda` — if a GPU is available
- `--epochs N` — maximum epochs; training early-stops on an inner validation split

Outputs in `results/`:

| file | contents |
|---|---|
| `protocol.txt` | node and edge counts, class balance, partition sizes, settings |
| `raw_scores.csv` | one row per (experiment, model, seed, fold), all seven metrics |
| `summary_<experiment>.csv` | mean, SD and 95% CI per model per metric |
| `paired_tests_<experiment>.csv` | paired t-tests vs the proposed model, Holm-corrected |
| `tables.md` | everything, readable |
| `tables.tex` | LaTeX tables to paste into the manuscript |

## The three experiments

**`baselines`** — HeteroGCNGATPlus against homogeneous GCN, GraphSAGE, GIN,
FFNN, DNN and CNN, all on identical partitions with identical preprocessing and
metrics computed by the same code. The non-graph baselines see the same records
flattened into a per-pair feature vector, which is what makes the comparison
fair.

**`modality_ablation`** — leave-one-modality-out over gene expression, drug
descriptors, cell lines and biomarkers. Removing a feature modality replaces
those node features with a one-hot identity, keeping topology and removing only
the information the modality carried. Removing a node modality drops those nodes
and all their edges.

**`component_ablation`** — attention removed (GAT → mean aggregation), residual
connections removed, layer depth varied, and the heterogeneous graph collapsed
to a homogeneous one.

Representative published models (NIHGCN, DRPreter, TINDL) are **not**
reimplemented here. Reimplementations rarely match published numbers, and
claiming otherwise would be misleading. Run them from their authors' released
code on these partitions and add the rows, or cite their published figures and
label them as such.

## Evaluation protocol

Every model goes through one harness (`src/evaluate.py`). Splits depend only on
the labels and the seed, never on the model, so all models see identical
partitions and the paired tests are valid. An inner validation split drawn from
the training folds drives early stopping and model selection, so the test fold
is never used for either. Class imbalance is handled by a `pos_weight`-balanced
loss rather than by resampling.

MCC is the preferred single-figure summary: unlike accuracy, it is not inflated
by the majority class.

## Labels

Labels come from thresholding `interaction_score` at its dataset mean, so the
task is to separate higher-confidence from lower-confidence *reported*
interactions. It is not interaction versus verified non-interaction: the source
repositories record observed interactions and no verified negatives. This sets
the AUPR baseline to the positive prevalence, which `protocol.txt` reports, and
it must be stated in the paper.

## Two differences from the original notebook

1. **Drug node features.** The notebook assigned `np.random.randn(...)` to drug
   nodes in every model variant. Random features carry no information about the
   drug, so results obtained that way cannot support a claim that chemical or
   pharmacological properties contributed. Here, measured descriptors are used
   when `drug_features.csv` is present; otherwise a one-hot identity, which
   asserts only "this is drug *i*". `protocol.txt` records which was used, and
   `data.py` refuses to substitute noise.

2. **Test edges in the graph.** The notebook scored every gene-drug edge while
   that edge was still present in the message passing graph. Evaluated edges are
   hidden by default; `--transductive` restores the original behaviour. State in
   the paper which setting produced the reported numbers.

## Tests

```bash
python -m pytest tests -q
```

30 tests. `test_evaluate.py` and `test_data.py` need no torch and cover fold
reproducibility, CI coverage, the Holm correction against a worked example,
prediction-length checking and the feature-handling guarantees.
`test_models.py` is an integration suite over all four modalities and all twelve
model variants, and skips automatically when torch is absent.

## Layout

```
src/data.py                loading, harmonisation, modality ablation
src/models.py              HeteroGCNGATPlus, graph baselines, non-graph baselines
src/evaluate.py            metrics, cross-validation, CIs, paired tests
src/sklearn_baselines.py   torch-free reference models for --smoke-test
src/run_experiments.py     CLI entry point
tests/                     30 tests
```

## Data availability

All data are public. Gene expression from TCGA-UCEC; drug-gene interactions from
DGIdb and DrugBank; drug descriptors from ChEMBL; cell-line expression and IC50
sensitivity from GDSC. No redistributable copy is included; `src/data.py` documents
the expected schema.

## License

Add a license before making this repository public; MIT is a common choice for
research code.

## Citation

Add the final citation once the revised manuscript is accepted.

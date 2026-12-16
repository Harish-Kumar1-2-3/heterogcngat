"""Entry point: produces every table the JOCS reviewers asked for.

    # fast end-to-end check of data + pipeline, no torch needed
    python src/run_experiments.py --data data/ --out results/ --smoke-test

    # the real run
    python src/run_experiments.py --data data/ --out results/ --folds 5 --seeds 5

Writes to ``--out``:
  protocol.txt        node/edge counts, class balance, partition sizes, settings
  raw_scores.csv      one row per (model, seed, fold) with all seven metrics
  summary_*.csv       mean, SD and 95% CI per model per metric, per experiment
  paired_tests_*.csv  paired t-tests against the proposed model, Holm-corrected
  tables.md           everything, readable
  tables.tex          LaTeX tables to paste into the manuscript
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run from anywhere

import pandas as pd

import data as data_mod
import evaluate as ev

log = logging.getLogger("run")

PROPOSED = "HeteroGCNGATPlus"

#: architectural component ablation (Reviewer 2)
COMPONENTS = {
    PROPOSED:                        dict(),
    "w/o attention (GAT -> mean)":   dict(use_gat=False),
    "w/o residual connections":      dict(use_residual=False),
    "1 GNN layer":                   dict(num_layers=1),
    "3 GNN layers":                  dict(num_layers=3),
}


def build_experiments(ds, args):
    """Return {experiment name: {model name: fit_predict}}."""
    from models import make_hetero, make_homogeneous, make_tabular

    common = dict(hide_test_edges=not args.transductive, epochs=args.epochs,
                  device=args.device)
    exps: dict[str, dict] = {}

    # --- 1. comparison against baselines, identical partitions (Reviewer 1 #1, Reviewer 2) ---
    baselines = {PROPOSED: make_hetero(ds, **common)}
    for label, kind in (("Homogeneous GCN", "gcn"), ("GraphSAGE", "sage"), ("GIN", "gin")):
        baselines[label] = make_homogeneous(ds, kind, **common)
    for label, kind in (("FFNN", "ffnn"), ("DNN", "dnn"), ("CNN", "cnn")):
        baselines[label] = make_tabular(ds, kind, epochs=args.epochs, device=args.device)
    exps["baselines"] = baselines

    # --- 2. per-modality ablation (Reviewer 1 #3) ---
    modality = {"All modalities": make_hetero(ds, **common)}
    for m in ds.available_modalities:
        modality[f"w/o {m.replace('_', ' ')}"] = make_hetero(ds.without(m), **common)
    if len(modality) > 1:
        exps["modality_ablation"] = modality

    # --- 3. architectural component ablation (Reviewer 2) ---
    comp = {name: make_hetero(ds, **common, **kw) for name, kw in COMPONENTS.items()}
    comp["w/o heterogeneous graph (collapsed)"] = make_homogeneous(ds, "gcn", **common)
    exps["component_ablation"] = comp

    return exps


def build_smoke(ds, args):
    from sklearn_baselines import SMOKE_MODELS
    return {"smoke_test": {n: f(ds) for n, f in SMOKE_MODELS.items()}}


CAPTIONS = {
    "baselines": ("Comparison with baseline models. All models were trained and "
                  "evaluated on identical stratified partitions with identical "
                  "preprocessing. Values are mean $\\pm$ standard deviation."),
    "modality_ablation": ("Per-modality ablation. Each row removes one data "
                          "modality from the full model. Values are mean $\\pm$ "
                          "standard deviation."),
    "component_ablation": ("Ablation of architectural components. Values are mean "
                           "$\\pm$ standard deviation."),
    "smoke_test": "Pipeline smoke test (reference models, not for publication).",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--transductive", action="store_true",
                    help="keep the evaluated gene-drug edges in the message passing "
                         "graph (the original notebook's behaviour)")
    ap.add_argument("--smoke-test", action="store_true",
                    help="run torch-free reference models to verify the pipeline")
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only these experiments "
                         "(baselines, modality_ablation, component_ablation)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ds = data_mod.load(args.data)
    log.info("\n%s", ds.counts())

    protocol = ev.Protocol(n_splits=args.folds, seeds=tuple(range(args.seeds)))
    exps = build_smoke(ds, args) if args.smoke_test else build_experiments(ds, args)
    if args.only:
        exps = {k: v for k, v in exps.items() if k in set(args.only)}
        if not exps:
            raise SystemExit(f"--only matched no experiment; available: baselines, "
                             f"modality_ablation, component_ablation")

    md = ["# Results\n"]
    tex: list[str] = []
    raw_all = []

    for name, models in exps.items():
        log.info("running experiment %r with %d models", name, len(models))
        results = ev.run_all(models, ds.labels, protocol)
        results.insert(0, "experiment", name)
        raw_all.append(results)

        summary = ev.summarise(results)
        summary.to_csv(out / f"summary_{name}.csv", index=False)

        ref = PROPOSED if PROPOSED in models else list(models)[0]
        tests = ev.paired_tests(results, reference=ref)
        if not tests.empty:
            tests.to_csv(out / f"paired_tests_{name}.csv", index=False)

        md += [f"## {name.replace('_', ' ')}\n",
               ev.markdown_table(summary, with_ci=True),
               f"\n### Paired t-tests vs {ref} (Holm-corrected)\n",
               tests.to_markdown(index=False) if not tests.empty else "_no comparisons_",
               "\n"]
        tex.append(ev.latex_table(summary, CAPTIONS.get(name, name), f"tab:{name}"))

    pd.concat(raw_all, ignore_index=True).to_csv(out / "raw_scores.csv", index=False)

    partitions = ev.partition_report(raw_all[0])
    (out / "protocol.txt").write_text(
        "Graph, labels and features\n==========================\n"
        + ds.counts()
        + "\n\nProtocol\n========\n"
        + f"stratified {args.folds}-fold cross-validation x {args.seeds} seeds\n"
        + f"message passing: "
        + ("transductive, evaluated edges visible\n" if args.transductive
           else "evaluated gene-drug edges hidden\n")
        + f"epochs (max): {args.epochs}, device: {args.device}\n\n"
        + partitions + "\n"
    )
    md += ["## Partitions\n```\n" + partitions + "\n```\n",
           "## Graph and labels\n```\n" + ds.counts() + "\n```\n"]
    (out / "tables.md").write_text("\n".join(md))
    (out / "tables.tex").write_text("\n\n".join(tex))

    log.info("wrote %s", out.resolve())
    print("\n".join(md[:3]))


if __name__ == "__main__":
    main()

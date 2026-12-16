"""
Evaluation harness for HeteroGCNGATPlus.

Produces every quantity requested by the JOCS reviewers:
  * Accuracy, AUC, AUPR, Precision, Recall, F1, MCC
  * stratified k-fold cross-validation x repeated random seeds
  * mean, standard deviation and 95% confidence interval per metric
  * paired t-tests against a reference model, with Holm correction

Deliberately framework-agnostic: it takes a `fit_predict` callable, so the same
harness evaluates the GNN, the graph baselines and the non-graph baselines under
one identical protocol (Reviewer 2's "identical data partitions" requirement).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def _safe_auc(y_true, y_prob):
    if len(np.unique(y_true)) < 2:
        return np.nan
    return roc_auc_score(y_true, y_prob)


METRICS: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], float]] = {
    "Accuracy":  lambda yt, yp, yh: accuracy_score(yt, yh),
    "AUC":       lambda yt, yp, yh: _safe_auc(yt, yp),
    "AUPR":      lambda yt, yp, yh: average_precision_score(yt, yp),
    "Precision": lambda yt, yp, yh: precision_score(yt, yh, zero_division=0),
    "Recall":    lambda yt, yp, yh: recall_score(yt, yh, zero_division=0),
    "F1":        lambda yt, yp, yh: f1_score(yt, yh, zero_division=0),
    "MCC":       lambda yt, yp, yh: matthews_corrcoef(yt, yh),
}

METRIC_ORDER = list(METRICS)


def score(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    y_hat = (y_prob >= threshold).astype(int)
    return {name: float(fn(y_true, y_prob, y_hat)) for name, fn in METRICS.items()}


# --------------------------------------------------------------------------
# cross-validation
# --------------------------------------------------------------------------

@dataclass
class Protocol:
    """The single protocol every model is evaluated under."""
    n_splits: int = 5
    seeds: Sequence[int] = field(default_factory=lambda: (0, 1, 2, 3, 4))
    threshold: float = 0.5

    def folds(self, y: np.ndarray) -> Iterable[tuple[int, int, np.ndarray, np.ndarray]]:
        """Yield (seed, fold, train_idx, test_idx) for every seed and fold.

        Identical partitions are produced for every model because the split
        depends only on y and the seed, never on the model.
        """
        y = np.asarray(y).ravel()
        idx = np.arange(len(y))
        for seed in self.seeds:
            skf = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=seed)
            for fold, (tr, te) in enumerate(skf.split(idx, y)):
                yield seed, fold, tr, te


FitPredict = Callable[[np.ndarray, np.ndarray, int], np.ndarray]
"""fit_predict(train_idx, test_idx, seed) -> predicted probability for test_idx."""


def run_model(name: str, fit_predict: FitPredict, y: np.ndarray,
              protocol: Protocol) -> pd.DataFrame:
    """Evaluate one model over the whole protocol. One row per (seed, fold)."""
    y = np.asarray(y).ravel()
    rows = []
    for seed, fold, tr, te in protocol.folds(y):
        y_prob = np.asarray(fit_predict(tr, te, seed)).ravel()
        if y_prob.shape[0] != te.shape[0]:
            raise ValueError(
                f"{name}: fit_predict returned {y_prob.shape[0]} predictions for "
                f"{te.shape[0]} test instances"
            )
        row = {"model": name, "seed": seed, "fold": fold,
               "n_train": len(tr), "n_test": len(te),
               "pos_train": int(y[tr].sum()), "pos_test": int(y[te].sum())}
        row.update(score(y[te], y_prob, protocol.threshold))
        rows.append(row)
    return pd.DataFrame(rows)


def run_all(models: dict[str, FitPredict], y: np.ndarray,
            protocol: Protocol) -> pd.DataFrame:
    return pd.concat(
        [run_model(n, f, y, protocol) for n, f in models.items()],
        ignore_index=True,
    )


# --------------------------------------------------------------------------
# summary statistics
# --------------------------------------------------------------------------

def ci95(values: np.ndarray) -> tuple[float, float]:
    """95% CI of the mean from the t distribution over folds/seeds."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    n = len(v)
    if n < 2:
        return (np.nan, np.nan)
    sem = stats.sem(v)
    if sem == 0:
        return (float(v.mean()), float(v.mean()))
    lo, hi = stats.t.interval(0.95, n - 1, loc=v.mean(), scale=sem)
    return float(lo), float(hi)


def summarise(results: pd.DataFrame,
              metrics: Sequence[str] = tuple(METRIC_ORDER)) -> pd.DataFrame:
    """mean, SD and 95% CI per model per metric."""
    out = []
    for model, grp in results.groupby("model", sort=False):
        row = {"model": model, "n_runs": len(grp)}
        for m in metrics:
            vals = grp[m].to_numpy(dtype=float)
            lo, hi = ci95(vals)
            row[f"{m}_mean"] = float(np.nanmean(vals))
            row[f"{m}_sd"] = float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else np.nan
            row[f"{m}_lo"] = lo
            row[f"{m}_hi"] = hi
        out.append(row)
    return pd.DataFrame(out)


def holm(pvals: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni step-down correction."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (n - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired_tests(results: pd.DataFrame, reference: str,
                 metrics: Sequence[str] = ("AUC", "AUPR", "MCC")) -> pd.DataFrame:
    """Paired t-tests of `reference` against every other model.

    Pairing is on (seed, fold): valid precisely because all models were
    evaluated on identical partitions.
    """
    if reference not in set(results["model"]):
        raise ValueError(f"reference model {reference!r} not in results")
    ref = results[results["model"] == reference].set_index(["seed", "fold"]).sort_index()
    rows = []
    for model, grp in results.groupby("model", sort=False):
        if model == reference:
            continue
        other = grp.set_index(["seed", "fold"]).sort_index()
        common = ref.index.intersection(other.index)
        if len(common) < 2:
            continue
        for m in metrics:
            a = ref.loc[common, m].to_numpy(dtype=float)
            b = other.loc[common, m].to_numpy(dtype=float)
            keep = ~(np.isnan(a) | np.isnan(b))
            a, b = a[keep], b[keep]
            if len(a) < 2 or np.allclose(a, b):
                t, p, d = np.nan, 1.0, 0.0
            else:
                t, p = stats.ttest_rel(a, b)
                diff = a - b
                sd = diff.std(ddof=1)
                d = float(diff.mean() / sd) if sd > 0 else np.nan  # Cohen's d (paired)
            rows.append({"reference": reference, "model": model, "metric": m,
                         "mean_diff": float(np.mean(a - b)) if len(a) else np.nan,
                         "t": float(t) if t == t else np.nan,
                         "p_raw": float(p), "cohens_d": d, "n_pairs": int(len(a))})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["p_holm"] = np.concatenate(
        [holm(g["p_raw"].to_numpy()) for _, g in df.groupby("metric", sort=False)]
    ) if df["metric"].nunique() else holm(df["p_raw"].to_numpy())
    # recompute per-metric to keep alignment deterministic
    df = df.sort_values(["metric", "model"]).reset_index(drop=True)
    df["p_holm"] = np.concatenate(
        [holm(g["p_raw"].to_numpy()) for _, g in df.groupby("metric", sort=False)]
    )
    df["significant_0.05"] = df["p_holm"] < 0.05
    return df


# --------------------------------------------------------------------------
# table rendering
# --------------------------------------------------------------------------

def fmt_mean_sd(row, metric: str, dp: int = 4) -> str:
    m, s = row[f"{metric}_mean"], row[f"{metric}_sd"]
    if np.isnan(m):
        return "--"
    if np.isnan(s):
        return f"{m:.{dp}f}"
    return f"{m:.{dp}f} ± {s:.{dp}f}"


def fmt_ci(row, metric: str, dp: int = 4) -> str:
    lo, hi = row[f"{metric}_lo"], row[f"{metric}_hi"]
    if np.isnan(lo):
        return "--"
    return f"[{lo:.{dp}f}, {hi:.{dp}f}]"


def markdown_table(summary: pd.DataFrame,
                   metrics: Sequence[str] = tuple(METRIC_ORDER),
                   with_ci: bool = False, dp: int = 4) -> str:
    head = ["Model"] + list(metrics)
    lines = ["| " + " | ".join(head) + " |",
             "|" + "|".join(["---"] * len(head)) + "|"]
    for _, r in summary.iterrows():
        cells = [str(r["model"])]
        for m in metrics:
            cell = fmt_mean_sd(r, m, dp)
            if with_ci:
                cell += f"<br>{fmt_ci(r, m, dp)}"
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def latex_table(summary: pd.DataFrame, caption: str, label: str,
                metrics: Sequence[str] = tuple(METRIC_ORDER), dp: int = 4) -> str:
    cols = "l" + "c" * len(metrics)
    out = [r"\begin{table}[htbp]", r"\centering",
           rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           rf"\begin{{tabular}}{{{cols}}}", r"\hline",
           "Model & " + " & ".join(metrics) + r" \\", r"\hline"]
    for _, r in summary.iterrows():
        cells = [str(r["model"])] + [fmt_mean_sd(r, m, dp).replace("±", r"$\pm$")
                                     for m in metrics]
        out.append(" & ".join(cells) + r" \\")
    out += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def partition_report(results: pd.DataFrame) -> str:
    """The instance counts and class balance Reviewer 2 asked for."""
    g = results.groupby("model").first()
    r = g.iloc[0]
    n_tr, n_te = int(r["n_train"]), int(r["n_test"])
    pos_tr, pos_te = int(r["pos_train"]), int(r["pos_test"])
    return (
        f"Per fold: {n_tr} training and {n_te} test drug-gene pairs.\n"
        f"Positives: {pos_tr}/{n_tr} ({pos_tr / n_tr:.1%}) in training, "
        f"{pos_te}/{n_te} ({pos_te / n_te:.1%}) in test.\n"
        f"Folds x seeds per model: {len(results[results['model'] == results['model'].iloc[0]])}."
    )

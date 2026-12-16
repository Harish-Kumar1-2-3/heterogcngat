"""Smoke + correctness tests for the evaluation harness (no torch needed)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

import evaluate as ev


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 8))
    logit = X[:, 0] * 1.4 - X[:, 1] * 0.8 + rng.normal(scale=0.7, size=n)
    y = (logit > np.quantile(logit, 0.72)).astype(int)   # ~28% positive
    return X, y


def _sk(est_factory):
    X, y = _toy()
    def fit_predict(tr, te, seed):
        est = est_factory(seed)
        est.fit(X[tr], y[tr])
        return est.predict_proba(X[te])[:, 1]
    return fit_predict, y


def test_identical_partitions():
    _, y = _toy()
    p = ev.Protocol(n_splits=5, seeds=(0, 1))
    a = [(s, f, tuple(te)) for s, f, _, te in p.folds(y)]
    b = [(s, f, tuple(te)) for s, f, _, te in p.folds(y)]
    assert a == b, "folds must be reproducible for a given seed"
    assert len(a) == 10


def test_full_metric_set_present():
    fp, y = _sk(lambda s: LogisticRegression(max_iter=500))
    res = ev.run_model("LogReg", fp, y, ev.Protocol(n_splits=5, seeds=(0,)))
    for m in ["Accuracy", "AUC", "AUPR", "Precision", "Recall", "F1", "MCC"]:
        assert m in res.columns and res[m].notna().all(), m
    assert len(res) == 5


def test_summary_and_ci():
    fp, y = _sk(lambda s: LogisticRegression(max_iter=500))
    res = ev.run_model("LogReg", fp, y, ev.Protocol(n_splits=5, seeds=(0, 1, 2)))
    s = ev.summarise(res)
    assert len(s) == 1 and s.loc[0, "n_runs"] == 15
    lo, hi, mean = s.loc[0, "AUC_lo"], s.loc[0, "AUC_hi"], s.loc[0, "AUC_mean"]
    assert lo < mean < hi, "mean must lie inside its own CI"
    assert 0.5 < mean <= 1.0


def test_paired_tests_and_holm():
    X, y = _toy()
    def mk(factory):
        def fp(tr, te, seed):
            e = factory(seed); e.fit(X[tr], y[tr]); return e.predict_proba(X[te])[:, 1]
        return fp
    models = {
        "Strong": mk(lambda s: LogisticRegression(max_iter=500)),
        "Weak":   mk(lambda s: RandomForestClassifier(n_estimators=5, max_depth=1,
                                                      random_state=s)),
    }
    res = ev.run_all(models, y, ev.Protocol(n_splits=5, seeds=(0, 1)))
    t = ev.paired_tests(res, reference="Strong", metrics=("AUC", "AUPR", "MCC"))
    assert set(t["metric"]) == {"AUC", "AUPR", "MCC"}
    assert (t["p_holm"] >= t["p_raw"] - 1e-12).all(), "Holm must not shrink p-values"
    auc = t[t.metric == "AUC"].iloc[0]
    assert auc["mean_diff"] > 0 and auc["p_holm"] < 0.05, \
        "a clearly stronger model must come out significant"


def test_holm_known_values():
    # classic worked example
    adj = ev.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06]), adj
    assert np.all(ev.holm([0.5, 0.5, 0.5]) <= 1.0)


def test_tables_render():
    fp, y = _sk(lambda s: LogisticRegression(max_iter=500))
    res = ev.run_model("HeteroGCNGATPlus", fp, y, ev.Protocol(n_splits=5, seeds=(0,)))
    s = ev.summarise(res)
    md = ev.markdown_table(s, with_ci=True)
    tex = ev.latex_table(s, "Caption", "tab:x")
    assert "HeteroGCNGATPlus" in md and "±" in md
    assert r"\begin{tabular}" in tex and r"$\pm$" in tex
    assert "training and" in ev.partition_report(res)


def test_prediction_length_is_checked():
    _, y = _toy()
    bad = lambda tr, te, seed: np.zeros(len(te) - 1)
    try:
        ev.run_model("Bad", bad, y, ev.Protocol(n_splits=5, seeds=(0,)))
    except ValueError as e:
        assert "predictions" in str(e)
    else:
        raise AssertionError("silently accepted mismatched prediction length")

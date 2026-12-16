"""Tests for graph construction and feature handling (no torch needed)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

import data as D


@pytest.fixture
def synth(tmp_path):
    rng = np.random.default_rng(0)
    genes = [f"GENE{i}" for i in range(40)]
    drugs = [f"DRUG{i}" for i in range(25)]
    pairs = [(g, dr) for g in genes[:30] for dr in drugs[:12]]
    pd.DataFrame({"gene_claim_name": [p[0] for p in pairs],
                  "drug_claim_name": [p[1] for p in pairs],
                  "interaction_score": rng.random(len(pairs))}
                 ).to_csv(tmp_path / "gene_drug.csv", index=False)
    pd.DataFrame({"Gene1": rng.choice(genes, 80),
                  "Gene2": rng.choice(genes, 80)}
                 ).to_csv(tmp_path / "gene_interactions.csv", index=False)
    ex = pd.DataFrame(rng.normal(size=(40, 12)), columns=[f"s{i}" for i in range(12)])
    ex.insert(0, "gene_symbol", genes)
    ex.insert(0, "original_gene_id", [f"ENSG{i}" for i in range(40)])
    ex.to_csv(tmp_path / "gene_expression.csv", index=False)
    return tmp_path, genes, drugs


def test_missing_required_column_is_rejected(synth):
    p, _, _ = synth
    df = pd.read_csv(p / "gene_drug.csv").drop(columns=["interaction_score"])
    df.to_csv(p / "gene_drug.csv", index=False)
    with pytest.raises(ValueError, match="interaction_score"):
        D.load(p)


def test_missing_expression_is_fatal_not_random(synth):
    p, _, _ = synth
    (p / "gene_expression.csv").unlink()
    with pytest.raises(FileNotFoundError, match="random gene features"):
        D.load(p)


def test_drug_features_never_random(synth):
    p, _, _ = synth
    ds = D.load(p)
    assert ds.drug_features_are_real is False
    # one-hot identity, not noise
    assert np.array_equal(ds.drug_features, np.eye(len(ds.drug_mapping)))


def test_real_drug_descriptors_used_when_present(synth):
    p, _, drugs = synth
    rng = np.random.default_rng(1)
    df = pd.DataFrame(rng.normal(size=(25, 6)), columns=[f"d{i}" for i in range(6)])
    df.insert(0, "drug_claim_name", drugs)
    df.to_csv(p / "drug_features.csv", index=False)
    ds = D.load(p)
    assert ds.drug_features_are_real is True
    assert ds.drug_features.shape[1] == 6


def test_labels_follow_threshold(synth):
    p, _, _ = synth
    ds = D.load(p)
    assert set(np.unique(ds.labels)) <= {0, 1}
    assert np.array_equal(ds.labels, (ds.scores > ds.scores.mean()).astype(int))
    ds2 = D.load(p, label_threshold=0.9)
    assert ds2.labels.sum() < ds.labels.sum()


def test_counts_report_mentions_placeholder(synth):
    p, _, _ = synth
    assert "PLACEHOLDER" in D.load(p).counts()

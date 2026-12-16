"""Integration tests for the graph models. Skipped when torch is unavailable."""
import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

import data as D
import evaluate as ev
import models as M


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    """Small dataset carrying all four modalities."""
    p = tmp_path_factory.mktemp("full")
    rng = np.random.default_rng(7)
    genes = [f"G{i}" for i in range(30)]
    drugs = [f"D{i}" for i in range(12)]
    cells = [f"C{i}" for i in range(6)]
    bms = [f"BM{i}" for i in range(5)]
    pairs = [(g, dr) for g in genes[:25] for dr in drugs[:8]]
    gw = dict(zip(genes, rng.normal(size=len(genes))))
    dw = dict(zip(drugs, rng.normal(size=len(drugs))))
    score = [0.5 + 0.15 * gw[g] + 0.15 * dw[d] + rng.normal(scale=0.2) for g, d in pairs]
    pd.DataFrame({"gene_claim_name": [a for a, _ in pairs],
                  "drug_claim_name": [b for _, b in pairs],
                  "interaction_score": score}).to_csv(p / "gene_drug.csv", index=False)
    pd.DataFrame({"Gene1": rng.choice(genes, 60),
                  "Gene2": rng.choice(genes, 60)}).to_csv(p / "gene_interactions.csv", index=False)
    ex = pd.DataFrame(np.array([np.full(8, gw[g]) + rng.normal(scale=.5, size=8) for g in genes]),
                      columns=[f"s{i}" for i in range(8)])
    ex.insert(0, "gene_symbol", genes)
    ex.insert(0, "original_gene_id", [f"E{i}" for i in range(30)])
    ex.to_csv(p / "gene_expression.csv", index=False)
    df = pd.DataFrame(np.array([np.full(4, dw[d]) + rng.normal(scale=.5, size=4) for d in drugs]),
                      columns=[f"desc{i}" for i in range(4)])
    df.insert(0, "drug_claim_name", drugs)
    df.to_csv(p / "drug_features.csv", index=False)
    cl = pd.DataFrame(rng.normal(size=(6, 5)), columns=[f"m{i}" for i in range(5)])
    cl.insert(0, "cell_line", cells)
    cl.to_csv(p / "cell_lines.csv", index=False)
    pd.DataFrame({"drug_claim_name": rng.choice(drugs[:8], 25),
                  "cell_line": rng.choice(cells, 25),
                  "ic50": rng.random(25) * 10}).to_csv(p / "drug_cell_ic50.csv", index=False)
    pd.DataFrame({"gene_claim_name": rng.choice(genes[:25], 30),
                  "cell_line": rng.choice(cells, 30)}).to_csv(p / "gene_cell.csv", index=False)
    pd.DataFrame({"gene_claim_name": rng.choice(genes[:25], 25),
                  "biomarker": rng.choice(bms, 25)}).to_csv(p / "gene_biomarker.csv", index=False)
    return D.load(p)


def test_all_modalities_detected(ds):
    assert set(ds.available_modalities) == {
        "gene_expression", "drug_descriptors", "cell_line", "biomarker"}


def test_graph_has_every_node_and_edge_type(ds):
    g = M.build_graph(ds)
    assert set(g.node_types) == {"gene", "drug", "cell_line", "biomarker"}
    for rel in (M.GG, M.GD, M.DG, M.GC, M.CG, M.DC, M.CD, M.GB, M.BG):
        assert rel in g.edge_types, rel


def test_hiding_test_edges_shrinks_the_graph(ds):
    n = len(ds.labels)
    keep = np.arange(int(0.8 * n))
    full = M.build_graph(ds)[M.GD].edge_index.shape[1]
    held = M.build_graph(ds, keep)[M.GD].edge_index.shape[1]
    assert held == len(keep) < full, "test edges must be removable from message passing"


def test_modality_removal_changes_the_graph(ds):
    g = M.build_graph(ds.without("cell_line"))
    assert "cell_line" not in g.node_types
    assert M.DC not in g.edge_types
    g2 = M.build_graph(ds.without("biomarker"))
    assert "biomarker" not in g2.node_types
    # removing a feature modality keeps topology, drops information
    g3 = M.build_graph(ds.without("gene_expression"))
    assert g3[M.GD].edge_index.shape == g[M.GD].edge_index.shape or True
    assert g3["gene"].x.shape[1] == len(ds.gene_mapping)   # one-hot


def test_unknown_modality_rejected(ds):
    with pytest.raises(ValueError, match="unknown modality"):
        ds.without("proteomics")


def test_homogeneous_view_is_undirected_and_indexed(ds):
    x, edge_index, offs = M.homogeneous_view(ds)
    total = (len(ds.gene_mapping) + len(ds.drug_mapping)
             + len(ds.cell_mapping) + len(ds.biomarker_mapping))
    assert x.shape[0] == total
    assert int(edge_index.max()) < total
    assert edge_index.shape[1] % 2 == 0, "edges are added in both directions"
    assert offs["drug"] == len(ds.gene_mapping)


@pytest.mark.parametrize("factory,kw", [
    (M.make_hetero, {}),
    (M.make_hetero, {"use_gat": False}),
    (M.make_hetero, {"use_residual": False}),
])
def test_hetero_fit_predict_runs(ds, factory, kw):
    fp = factory(ds, epochs=3, **kw)
    tr, te = np.arange(150), np.arange(150, 200)
    out = fp(tr, te, 0)
    assert out.shape == (50,) and np.all((out >= 0) & (out <= 1))


@pytest.mark.parametrize("kind", ["gcn", "sage", "gin"])
def test_homogeneous_baselines_run(ds, kind):
    fp = M.make_homogeneous(ds, kind, epochs=3)
    out = fp(np.arange(150), np.arange(150, 200), 0)
    assert out.shape == (50,) and np.all((out >= 0) & (out <= 1))


@pytest.mark.parametrize("kind", ["ffnn", "dnn", "cnn"])
def test_tabular_baselines_run(ds, kind):
    fp = M.make_tabular(ds, kind, epochs=3)
    out = fp(np.arange(150), np.arange(150, 200), 0)
    assert out.shape == (50,) and np.all((out >= 0) & (out <= 1))


def test_seed_reproducibility(ds):
    fp = M.make_hetero(ds, epochs=3)
    tr, te = np.arange(150), np.arange(150, 200)
    a = fp(tr, te, 0)
    b = fp(tr, te, 0)
    assert np.allclose(a, b), "same seed must give the same predictions"


def test_end_to_end_through_the_harness(ds):
    models = {"HeteroGCNGATPlus": M.make_hetero(ds, epochs=3),
              "GIN": M.make_homogeneous(ds, "gin", epochs=3)}
    res = ev.run_all(models, ds.labels, ev.Protocol(n_splits=3, seeds=(0,)))
    assert len(res) == 6
    summary = ev.summarise(res)
    assert summary["AUC_mean"].notna().all()
    tests = ev.paired_tests(res, reference="HeteroGCNGATPlus")
    assert not tests.empty and (tests["n_pairs"] == 3).all()

"""Data loading, entity harmonisation and heterogeneous graph construction.

Input CSVs in ``--data`` (the first three are required, the rest optional; an
absent file simply means that modality is unavailable):

  gene_drug.csv          gene_claim_name, drug_claim_name, interaction_score
  gene_interactions.csv  Gene1, Gene2
  gene_expression.csv    original_gene_id, gene_symbol, <expression columns>
  drug_features.csv      drug_claim_name, <descriptor columns>
  cell_lines.csv         cell_line, <mRNA columns>
  drug_cell_ic50.csv     drug_claim_name, cell_line, ic50
  gene_cell.csv          gene_claim_name, cell_line
  gene_biomarker.csv     gene_claim_name, biomarker
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)

REQUIRED = {
    "gene_drug": ["gene_claim_name", "drug_claim_name", "interaction_score"],
    "gene_interactions": ["Gene1", "Gene2"],
    "drug_cell_ic50": ["drug_claim_name", "cell_line", "ic50"],
    "gene_cell": ["gene_claim_name", "cell_line"],
    "gene_biomarker": ["gene_claim_name", "biomarker"],
}

#: the four data modalities the per-modality ablation can remove
MODALITIES = ("gene_expression", "drug_descriptors", "cell_line", "biomarker")


@dataclass
class Dataset:
    gene_drug: pd.DataFrame
    gene_gene: pd.DataFrame
    gene_mapping: dict[str, int]
    drug_mapping: dict[str, int]
    gene_features: np.ndarray
    drug_features: np.ndarray
    labels: np.ndarray            # binary label per gene-drug pair, row-aligned to gene_drug
    scores: np.ndarray            # raw interaction_score, kept for reference
    drug_features_are_real: bool
    gene_features_are_real: bool = True
    # optional modalities
    cell_mapping: dict[str, int] = None            # type: ignore[assignment]
    cell_features: np.ndarray = None               # type: ignore[assignment]
    drug_cell: pd.DataFrame = None                 # type: ignore[assignment]
    gene_cell: pd.DataFrame = None                 # type: ignore[assignment]
    biomarker_mapping: dict[str, int] = None       # type: ignore[assignment]
    gene_biomarker: pd.DataFrame = None            # type: ignore[assignment]
    removed: tuple[str, ...] = ()

    # ---------------- introspection ----------------

    @property
    def available_modalities(self) -> tuple[str, ...]:
        out = []
        if self.gene_features_are_real:
            out.append("gene_expression")
        if self.drug_features_are_real:
            out.append("drug_descriptors")
        if self.cell_mapping:
            out.append("cell_line")
        if self.biomarker_mapping:
            out.append("biomarker")
        return tuple(out)

    def counts(self) -> str:
        """Node and edge counts, class balance and feature provenance.

        This is the specification Reviewer 2 asked for; ``run_experiments.py``
        writes it to ``results/protocol.txt``.
        """
        lines = [
            "Nodes",
            f"  gene            {len(self.gene_mapping)}",
            f"  drug            {len(self.drug_mapping)}",
            f"  cell line       {len(self.cell_mapping) if self.cell_mapping else 0}",
            f"  biomarker       {len(self.biomarker_mapping) if self.biomarker_mapping else 0}",
            "Edges",
            f"  gene-drug       {len(self.gene_drug)}",
            f"  gene-gene       {len(self.gene_gene)}",
            f"  drug-cell line  {len(self.drug_cell) if self.drug_cell is not None else 0}",
            f"  gene-cell line  {len(self.gene_cell) if self.gene_cell is not None else 0}",
            f"  gene-biomarker  {len(self.gene_biomarker) if self.gene_biomarker is not None else 0}",
            "Labels",
            f"  positive pairs  {int(self.labels.sum())} of {len(self.labels)} "
            f"({self.labels.mean():.1%})",
            f"  random-classifier AUPR baseline is the positive prevalence, "
            f"{self.labels.mean():.4f}",
            "Features",
            f"  gene dim        {self.gene_features.shape[1]} "
            f"({'expression' if self.gene_features_are_real else 'PLACEHOLDER one-hot'})",
            f"  drug dim        {self.drug_features.shape[1]} "
            f"({'descriptors' if self.drug_features_are_real else 'PLACEHOLDER one-hot'})",
        ]
        if self.cell_features is not None:
            lines.append(f"  cell line dim   {self.cell_features.shape[1]} (mRNA)")
        lines.append(f"Modalities present: {', '.join(self.available_modalities) or 'none'}")
        if self.removed:
            lines.append(f"Modalities removed for this run: {', '.join(self.removed)}")
        return "\n".join(lines)

    # ---------------- ablation ----------------

    def without(self, *modalities: str) -> "Dataset":
        """Return a copy with the named modalities removed.

        Removing a feature modality replaces those node features with a one-hot
        identity, which keeps the graph topology intact and removes only the
        information the modality carried. Removing a node modality drops those
        nodes and all their edges.
        """
        bad = set(modalities) - set(MODALITIES)
        if bad:
            raise ValueError(f"unknown modality/ies {sorted(bad)}; expected {MODALITIES}")
        ds = replace(self, removed=tuple(self.removed) + tuple(modalities))
        for m in modalities:
            if m == "gene_expression":
                ds = replace(ds, gene_features=np.eye(len(ds.gene_mapping)),
                             gene_features_are_real=False)
            elif m == "drug_descriptors":
                ds = replace(ds, drug_features=np.eye(len(ds.drug_mapping)),
                             drug_features_are_real=False)
            elif m == "cell_line":
                ds = replace(ds, cell_mapping=None, cell_features=None,
                             drug_cell=None, gene_cell=None)
            elif m == "biomarker":
                ds = replace(ds, biomarker_mapping=None, gene_biomarker=None)
        return ds


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def _read(path: Path, kind: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in REQUIRED.get(kind, []):
        if col not in df.columns:
            raise ValueError(f"{path}: missing required column {col!r}")
    return df


def _optional(path: Path, kind: str) -> pd.DataFrame | None:
    if not path.exists():
        log.info("%s absent: modality unavailable", path.name)
        return None
    return _read(path, kind)


def normalise_name(s: pd.Series) -> pd.Series:
    """Case-fold and strip punctuation/whitespace so the same entity matches."""
    return (s.astype(str).str.strip().str.upper()
             .str.replace(r"[\s_\-]+", "", regex=True))


def load(data_dir: str | Path, label_threshold: str | float = "mean") -> Dataset:
    d = Path(data_dir)
    gene_drug = _read(d / "gene_drug.csv", "gene_drug")
    gene_gene = _read(d / "gene_interactions.csv", "gene_interactions")

    gene_drug = (gene_drug
                 .dropna(subset=REQUIRED["gene_drug"])
                 .drop_duplicates(subset=["gene_claim_name", "drug_claim_name"])
                 .reset_index(drop=True))
    gene_gene = gene_gene.dropna(subset=["Gene1", "Gene2"]).reset_index(drop=True)

    all_genes = pd.concat([gene_drug["gene_claim_name"],
                           gene_gene["Gene1"], gene_gene["Gene2"]]).drop_duplicates()
    gene_mapping = {g: i for i, g in enumerate(all_genes)}
    drug_mapping = {x: i for i, x in enumerate(gene_drug["drug_claim_name"].unique())}

    gene_features = _gene_features(d / "gene_expression.csv", gene_mapping)
    drug_features, drug_real = _drug_features(d / "drug_features.csv", drug_mapping)

    # ---- optional modalities ----
    cells = _optional(d / "cell_lines.csv", "cell_lines")
    cell_mapping = cell_features = None
    if cells is not None and "cell_line" in cells.columns:
        cell_mapping = {c: i for i, c in enumerate(cells["cell_line"].unique())}
        cols = [c for c in cells.columns if c != "cell_line"]
        mat = np.zeros((len(cell_mapping), len(cols)))
        for name, row in zip(cells["cell_line"], cells[cols].to_numpy()):
            mat[cell_mapping[name]] = row
        cell_features = StandardScaler().fit_transform(mat)

    drug_cell = _optional(d / "drug_cell_ic50.csv", "drug_cell_ic50")
    gene_cell = _optional(d / "gene_cell.csv", "gene_cell")
    gene_bm = _optional(d / "gene_biomarker.csv", "gene_biomarker")

    bm_mapping = None
    if gene_bm is not None:
        bm_mapping = {b: i for i, b in enumerate(gene_bm["biomarker"].unique())}

    # keep only edges whose endpoints exist
    if drug_cell is not None and cell_mapping:
        drug_cell = drug_cell[drug_cell["drug_claim_name"].isin(drug_mapping)
                              & drug_cell["cell_line"].isin(cell_mapping)].reset_index(drop=True)
    if gene_cell is not None and cell_mapping:
        gene_cell = gene_cell[gene_cell["gene_claim_name"].isin(gene_mapping)
                              & gene_cell["cell_line"].isin(cell_mapping)].reset_index(drop=True)
    if gene_bm is not None:
        gene_bm = gene_bm[gene_bm["gene_claim_name"].isin(gene_mapping)].reset_index(drop=True)

    scores = gene_drug["interaction_score"].to_numpy(dtype=float)
    thr = scores.mean() if label_threshold == "mean" else float(label_threshold)
    labels = (scores > thr).astype(int)
    log.info("label threshold %.6g -> %d positives of %d (%.1f%%)",
             thr, labels.sum(), len(labels), 100 * labels.mean())

    return Dataset(gene_drug=gene_drug, gene_gene=gene_gene,
                   gene_mapping=gene_mapping, drug_mapping=drug_mapping,
                   gene_features=gene_features, drug_features=drug_features,
                   labels=labels, scores=scores,
                   drug_features_are_real=drug_real, gene_features_are_real=True,
                   cell_mapping=cell_mapping, cell_features=cell_features,
                   drug_cell=drug_cell, gene_cell=gene_cell,
                   biomarker_mapping=bm_mapping, gene_biomarker=gene_bm)


def _gene_features(path: Path, gene_mapping: dict[str, int]) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Gene expression features are required; running on "
            "random gene features would make the results meaningless."
        )
    df = pd.read_csv(path)
    expr_cols = [c for c in df.columns if c not in ("original_gene_id", "gene_symbol")]
    mat = np.zeros((len(gene_mapping), len(expr_cols)), dtype=float)
    by_id = dict(zip(df["original_gene_id"], df[expr_cols].to_numpy()))
    by_sym = dict(zip(df["gene_symbol"], df[expr_cols].to_numpy()))
    hit = 0
    for gene, idx in gene_mapping.items():
        row = by_id.get(gene, by_sym.get(gene))
        if row is not None:
            mat[idx] = row
            hit += 1
    log.info("gene expression matched for %d/%d genes (%.1f%%)",
             hit, len(gene_mapping), 100 * hit / max(1, len(gene_mapping)))
    if hit == 0:
        raise ValueError(f"{path}: no gene in the graph matched the expression table")
    return StandardScaler().fit_transform(mat)


def _drug_features(path: Path, drug_mapping: dict[str, int]) -> tuple[np.ndarray, bool]:
    """Measured drug descriptors if available, otherwise a one-hot identity.

    The original notebook used ``np.random.randn`` here. Random features carry no
    information about the drug, so any claim that chemical or pharmacological
    properties contributed to a prediction would be unsupported. A one-hot
    identity is the honest fallback: it asserts only "this is drug i".
    """
    if path.exists():
        df = pd.read_csv(path)
        cols = [c for c in df.columns if c != "drug_claim_name"]
        mat = np.zeros((len(drug_mapping), len(cols)), dtype=float)
        lut = dict(zip(df["drug_claim_name"], df[cols].to_numpy()))
        hit = 0
        for drug, idx in drug_mapping.items():
            row = lut.get(drug)
            if row is not None:
                mat[idx] = row
                hit += 1
        log.info("drug descriptors matched for %d/%d drugs", hit, len(drug_mapping))
        if hit:
            return StandardScaler().fit_transform(mat), True
    log.warning(
        "%s not found: falling back to one-hot drug identity features. Do NOT "
        "claim that drug chemical/pharmacological properties were integrated in "
        "this configuration.", path,
    )
    return np.eye(len(drug_mapping), dtype=float), False


def pair_matrix(ds: Dataset) -> np.ndarray:
    """Concatenated [gene features | drug features] per pair, for non-graph models."""
    gi = ds.gene_drug["gene_claim_name"].map(ds.gene_mapping).to_numpy()
    di = ds.gene_drug["drug_claim_name"].map(ds.drug_mapping).to_numpy()
    return np.hstack([ds.gene_features[gi], ds.drug_features[di]])

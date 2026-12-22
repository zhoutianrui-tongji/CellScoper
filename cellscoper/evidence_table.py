"""Evidence-table labels: known structures are named with an integrated table of experimental RNA localization evidence and labelled where the structure axis is confident.

The table (``src/rna_localization_evidence.tsv``) lists, per study and assay, the genes whose RNA an experiment places
at a structure, with the percentile of the gene's enrichment within that assay. It is built from published RNA
localization experiments only, independently of the data being annotated; a gene may support several structures.

0. Nuclear genes. Nuclear structures drop genes with evidence for a cytoplasmic structure: perinuclear ER and the
   projection of 3D cells put such RNA over the nucleus. The gate (1) keeps genes shared by ER and Mitochondria.
1. Gate per study. For every structure, each study with at least ``MIN_STUDY_GENES`` genes in the LENS decoder is
   tested on its own: W projected on the direction of 4/5 of the study's genes must rank the held-out fifth above genes
   without evidence for the structure, compared with expression-matched random gene sets (``structure_gate``).
   The z threshold is Bonferroni-corrected for the number of studies of the structure. A structure is labelled when at
   least ``MIN_PASSING_STUDIES`` of its studies pass, so a structure rests on independent experiments that agree.
   Testing studies separately keeps experiments that disagree from cancelling out.
2. Axis markers. The structure axis (``structure_axes``) of a structure uses only genes without evidence for another
   structure of the same side, which keeps the axes apart (ER and mitochondria share about half their evidence genes).
   The gate also counts shared genes, so a structure can pass it on a small panel with few genes of its own left for the
   axis, whose direction is then unreliable. A structure with fewer than ``MIN_AXIS_GENES`` such genes in the LENS
   decoder is not labelled (``require_axis_genes``).
3. Labels. A MetaSpot takes a passing structure of its side whose false-label estimate ``q`` is at most
   ``annotation.evidence_axis_q``; among several, the one with the lowest ``q`` (ties: ``TIE_ORDER``). Other MetaSpots
   keep Nucleus / Cytosol. Where ER and mitochondria overlap, mitochondrially encoded RNA (CosMx COX1/COX2, never a
   marker) marks the lowest-q rule as placing more mitochondrial RNA under the mitochondrial label and less under ER
   than giving the overlap to ER.
4. Label layers. Next to this single label, every passing structure gets its own layer: all MetaSpots of its side with
   ``q`` at most ``evidence_axis_q``, whether or not another structure took the MetaSpot. Layers may overlap: in tissue,
   ER- and mitochondrion-associated RNAs occupy largely the same neighbourhoods (ER-mitochondria contacts), so the
   layers keep the RNA that the single label gives to the other structure. A structure's amount in a cell is the RNA of
   its layer.
   The labelled RNA of a cell side is that cell's amount of the structure at this false-label level. A structure whose
   RNA is spread evenly through a cell has no confident region there, so such cells get a lower bound.
5. Cell-level amount (all structures). The positive per-cell layer shares from (4) are
   kept as the target distribution and mapped by quantile interpolation onto cells whose ``cell_signal`` is positive
   and whose transcripts contain at least one marker gene (cells without markers or with non-positive signal get 0).
   ``cell_signal`` measures the share of the structure's axis markers among the cell side's transcripts of reference
   genes (``covered``), shrunk toward the
   dataset share for cells with few transcripts, so a cell rich in the structure's RNA gets a large share even when the
   structure fills it. Within each cell the share is placed on the MetaSpots with the highest structure score, the
   crossing MetaSpot only when its midpoint is within the share (``amount_layer``). Cell sides with fewer than
   ``AMOUNT_MIN_TRANSCRIPTS`` transcripts, or datasets without enough positive spatial cells, keep the layer from (4).
   The amount is relative between cells.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from scipy.stats import rankdata

from .resource_paths import bundled_resource_path

GATE_Z = 3.0
GATE_NULL_SETS = 30
GATE_FOLDS = 5
GATE_EXPRESSION_BINS = 10
MIN_STUDY_GENES = 20
MIN_PASSING_STUDIES = 2
MIN_AXIS_GENES = 50
# Earlier tables named the mitochondrial evidence (outer membrane, matrix and whole-mitochondrion assays) OMM.
LEGACY_NAMES = {"OMM": "Mitochondria"}
EVIDENCE_FILE = "rna_localization_evidence.tsv"
SPECIFIC_SIDES = (True,)  # nuclear axes use structure-specific genes
# Order in which structures claim MetaSpots with equal q (q is read on a grid of tail shares, so ties occur): by the
# strength of their evidence in validation. Structures not listed follow in the order given by the caller.
TIE_ORDER = {True: ("Nuclear Speckle", "Lamina", "Nucleolus", "Nuclear Pore"), False: ("ER", "Mitochondria")}


def load_evidence_table(path: Optional[str] = None, exclude_genes: Optional[Set[str]] = None) -> pd.DataFrame:
    """Evidence per (structure, study, gene): mean percentile over the study's assays. Gene symbols upper case."""
    table = pd.read_csv(path or bundled_resource_path(EVIDENCE_FILE), sep="\t",
                        usecols=["gene", "structure", "study", "percentile"])
    table["gene"] = table.gene.astype(str).str.strip().str.upper()
    table["structure"] = table.structure.replace(LEGACY_NAMES)
    if exclude_genes:
        table = table.loc[~table.gene.isin({g.upper() for g in exclude_genes})]
    return table.groupby(["structure", "study", "gene"], as_index=False).percentile.mean()


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney AUROC of ``pos`` above ``neg`` (ties count half)."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.r_[pos, neg])
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _heldout_auroc(loadings: np.ndarray, members: np.ndarray, background: np.ndarray, rng: np.random.Generator,
                   folds: int) -> float:
    """Mean AUROC over folds: direction from the other folds' members, held-out members vs ``background`` genes."""
    members = members.copy()
    rng.shuffle(members)
    bg = background.copy()
    bg[members] = False
    mean_all = loadings.mean(axis=0)
    aucs = []
    for k in range(folds):
        held = members[k::folds]
        train = np.setdiff1d(members, held)
        if len(held) == 0 or len(train) == 0:
            continue
        score = loadings @ (loadings[train].mean(axis=0) - mean_all)
        aucs.append(_auroc(score[held], score[bg]))
    return float(np.mean(aucs)) if aucs else float("nan")


def _expression_pools(marker_idx: np.ndarray, non_reference: np.ndarray, gene_totals: np.ndarray):
    """Non-reference genes per expression decile and how many markers fall in each decile."""
    decile = np.asarray(pd.qcut(np.log1p(np.asarray(gene_totals, float)), GATE_EXPRESSION_BINS, labels=False, duplicates="drop"))
    return [(np.flatnonzero(non_reference & (decile == d)), int((decile[marker_idx] == d).sum())) for d in np.unique(decile)]


def _draw_matched(pools, rng: np.random.Generator) -> np.ndarray:
    """One random gene set with the markers' count per expression decile."""
    return np.concatenate([rng.choice(pool, min(len(pool), need), replace=False) for pool, need in pools])


def structure_gate(loadings: np.ndarray, marker_idx: np.ndarray, non_reference: np.ndarray, gene_totals: np.ndarray,
                   *, seed: int = 0, n_null: int = GATE_NULL_SETS, folds: int = GATE_FOLDS) -> Dict[str, Any]:
    """Held-out marker AUROC on the LENS decoder W against expression-matched random gene sets.

    The markers are split into ``folds`` parts; W projected on the direction of the other parts must rank the held-out
    part above ``non_reference`` genes. The same is done for ``n_null`` random gene sets matched to the markers by
    expression decile; z = (AUROC - null mean) / null SD. ``marker_idx``: rows of ``loadings`` that are the markers;
    ``non_reference``: genes in no reference set (background and null pool); ``gene_totals``: transcripts per row."""
    out: Dict[str, Any] = {"markers": int(len(marker_idx)), "auroc": float("nan"), "null_mean": float("nan"),
                           "null_sd": float("nan"), "z": float("nan"), "pass": False}
    if len(marker_idx) < folds:
        return out
    rng = np.random.default_rng(seed)
    real = _heldout_auroc(loadings, np.asarray(marker_idx), non_reference, rng, folds)
    pools = _expression_pools(marker_idx, non_reference, gene_totals)
    null = np.asarray([_heldout_auroc(loadings, _draw_matched(pools, rng), non_reference, rng, folds) for _ in range(n_null)], float)
    z = (real - null.mean()) / max(float(null.std()), 1e-6)
    out.update(auroc=real, null_mean=float(null.mean()), null_sd=float(null.std()), z=float(z), **{"pass": bool(np.isfinite(z) and z >= GATE_Z)})
    return out


def gate_structures(evidence: pd.DataFrame, lens: Mapping[str, Any], gene_totals: pd.Series,
                    sides: Mapping[bool, Sequence[str]], *, seed: int = 0) -> Tuple[Set[str], Dict[str, Any]]:
    """Per-study gate of every structure on the LENS decoder. ``gene_totals``: transcripts per gene (upper case).
    Returns the passing structures and a JSON-serializable report per structure and study."""
    vocab = pd.Index(pd.Series(np.asarray(lens["gene_names"]).astype(str)).str.upper())
    loadings = np.asarray(lens["gene_loadings"], dtype=np.float64)
    totals = gene_totals.reindex(vocab).fillna(0).to_numpy()
    rows = evidence.assign(row=vocab.get_indexer(evidence.gene)).query("row >= 0")
    passed, report = set(), {}
    for names in sides.values():
        for name in names:
            block = rows[rows.structure == name]
            in_structure = np.zeros(len(vocab), bool)
            in_structure[block.row.unique()] = True
            studies = [(s, g) for s, g in block.groupby("study") if len(g) >= MIN_STUDY_GENES]
            z_needed = float(norm.isf(norm.sf(GATE_Z) / max(len(studies), 1)))
            entry = {"genes": int(in_structure.sum()), "z_needed": z_needed, "studies": {}, "pass": False}
            for study, g in studies:
                gate = structure_gate(loadings, g.row.to_numpy(), ~in_structure, totals, seed=seed)
                ok = bool(np.isfinite(gate["z"]) and gate["z"] >= z_needed)
                entry["studies"][study] = {"genes": int(len(g)), "z": float(gate["z"]), "auroc": float(gate["auroc"]),
                                           "pass": ok}
            entry["pass"] = sum(v["pass"] for v in entry["studies"].values()) >= MIN_PASSING_STUDIES
            report[name] = entry
            if entry["pass"]:
                passed.add(name)
    return passed, report


def require_axis_genes(passed: Set[str], report: Dict[str, Any], marker_sets: Mapping[str, Sequence[str]],
                       gene_names: Sequence[str]) -> Set[str]:
    """Structures of ``passed`` with at least ``MIN_AXIS_GENES`` axis markers (``marker_sets``) among the LENS genes.
    Adds the count to the gate ``report`` as ``axis_genes`` and sets ``pass`` to False for the others."""
    measured = {str(g).upper() for g in gene_names}
    for name, entry in report.items():
        entry["axis_genes"] = len(measured.intersection(marker_sets.get(name, ())))
        entry["pass"] = entry["pass"] and entry["axis_genes"] >= MIN_AXIS_GENES
    return {name for name in passed if report[name]["pass"]}


def exclusive_evidence(evidence: pd.DataFrame, sides: Mapping[bool, Sequence[str]]) -> pd.DataFrame:
    """Drop the evidence of nuclear structures (``sides[True]``) for genes with evidence for a cytoplasmic structure."""
    cytoplasmic = set(evidence.gene[evidence.structure.isin(sides.get(False, ()))])
    drop = evidence.structure.isin(sides.get(True, ())) & evidence.gene.isin(cytoplasmic)
    return evidence.loc[~drop].reset_index(drop=True)


def axis_marker_sets(evidence: pd.DataFrame, sides: Mapping[bool, Sequence[str]],
                     specific_sides: Sequence[bool] = SPECIFIC_SIDES) -> Dict[str, list]:
    """Marker genes of every structure for the structure axis: all evidence genes, or on ``specific_sides`` only genes
    without evidence for another structure of the same side."""
    markers = {}
    for side, names in sides.items():
        block = evidence[evidence.structure.isin(names)]
        count = block.groupby("gene").structure.nunique()
        for name in names:
            genes = block.gene[block.structure == name].unique()
            if side in specific_sides:
                genes = genes[count.reindex(genes).to_numpy() == 1]
            markers[name] = sorted(genes)
    return markers


def assign_labels(q: Mapping[str, np.ndarray], spot_nuclear: np.ndarray, passed: Set[str],
                  sides: Mapping[bool, Sequence[str]], broad_label: Mapping[bool, str], q_max: float) -> np.ndarray:
    """Per-MetaSpot label from the false-label estimates ``q[structure]`` (NaN = not scored); see the module docstring."""
    labels = np.where(spot_nuclear, broad_label[True], broad_label[False]).astype(object)
    for side, names in sides.items():
        on = spot_nuclear == side
        best = np.full(len(labels), np.inf)
        ordered = [n for n in TIE_ORDER[side] if n in names] + [n for n in names if n not in TIE_ORDER[side]]
        for name in [n for n in ordered if n in passed]:
            values = np.asarray(q.get(name, np.full(len(labels), np.nan)), dtype=float)
            ok = on & np.isfinite(values) & (values <= q_max) & (values < best)
            labels[ok], best[ok] = name, values[ok]
    return labels


def label_layers(q: Mapping[str, np.ndarray], spot_nuclear: np.ndarray, passed: Set[str],
                 sides: Mapping[bool, Sequence[str]], q_max: float) -> Dict[str, np.ndarray]:
    """Per structure of ``sides``: boolean layer of MetaSpots on its side with ``q`` <= ``q_max`` (all False when the
    structure did not pass the gate). Layers of different structures may overlap."""
    layers = {}
    for side, names in sides.items():
        on = spot_nuclear == side
        for name in names:
            values = np.asarray(q.get(name, np.full(len(spot_nuclear), np.nan)), dtype=float)
            layers[name] = on & np.isfinite(values) & (values <= q_max) if name in passed else np.zeros(len(on), bool)
    return layers


def cell_signal(cells: np.ndarray, gene_rank: np.ndarray, n_cells: int, n_genes: int, is_marker: np.ndarray,
                covered: np.ndarray) -> np.ndarray:
    """Per cell: share of marker genes among its transcripts of reference genes (``covered``, per gene rank), so abundant
    genes outside the reference leave both numerator and denominator. ``cells``/``gene_rank``: one entry per transcript
    of one cell side; ``is_marker``: per gene rank. The share is shrunk toward the dataset share by empirical Bayes
    (beta-binomial, prior strength from the between-cell variance), so cells with few transcripts do not take extreme
    ranks. NaN for cells without transcripts."""
    from scipy.sparse import coo_matrix

    m = coo_matrix((np.ones(len(cells), np.float32), (cells, gene_rank)), shape=(n_cells, n_genes)).tocsr()
    m.sum_duplicates()
    return signal_from_counts(*signal_counts(m, is_marker, covered))


def signal_counts(m, is_marker: np.ndarray, covered: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per cell of a cell x gene count matrix ``m`` (genes in rank order): (marker transcripts, transcripts of covered
    genes, has RNA); see ``cell_signal``. Cells are independent, so the parts of a large matrix can be counted one after
    another."""
    n_cells = m.shape[0]
    row = np.repeat(np.arange(n_cells), np.diff(m.indptr))
    kept = m.data * np.asarray(covered, bool)[m.indices]
    total = np.bincount(row, weights=kept, minlength=n_cells)
    marker = np.bincount(row, weights=kept * is_marker[m.indices], minlength=n_cells)
    return marker, total, np.diff(m.indptr) > 0


def signal_from_counts(marker: np.ndarray, total: np.ndarray, has_rna: np.ndarray) -> np.ndarray:
    """``cell_signal`` from its per-cell counts; the shrinkage needs the counts of all cells."""
    marker, total = _shrink_counts(marker, total)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, marker / np.maximum(total, 1e-12), np.where(has_rna, 0.0, np.nan))


def _shrink_counts(k: np.ndarray, n: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Beta-binomial shrinkage by moments: share (k + a*mu) / (n + a), a = mu(1 - mu) / between-cell variance - 1.
    Returned as pseudo-counts. Without between-cell variance beyond sampling the counts are returned unchanged."""
    ok = n > 0
    if ok.sum() < 3:
        return k, n
    mu = k[ok].sum() / n[ok].sum()
    between = np.var(k[ok] / n[ok]) - np.mean(mu * (1 - mu) / n[ok])
    if not 0 < between < mu * (1 - mu):
        return k, n
    a = mu * (1 - mu) / between - 1
    return k + a * mu, n + a


def amount_layer(layer: np.ndarray, score: np.ndarray, spot_cell: np.ndarray, spot_n: np.ndarray, on: np.ndarray,
                 signal: np.ndarray, min_transcripts: int, zero_signal: Optional[np.ndarray] = None,
                 min_positive_cells: int = 10) -> np.ndarray:
    """Layer whose amount follows the cell signal and whose position follows the structure score.

    Eligible cells of the side (>= ``min_transcripts`` transcripts and finite ``signal``) with positive ``signal`` and
    non-zero ``zero_signal`` take their target share by quantile interpolation over the positive per-cell shares
    (``share > 0``) from ``layer``; eligible cells with ``signal <= 0`` or ``zero_signal`` true get ``0.0``.
    If no cell has a positive share, or if at least ``min_positive_cells`` eligible cells exist while fewer than
    ``min_positive_cells`` have positive shares, ``layer`` is kept unchanged. Inside each eligible cell, MetaSpots are
    labelled from the highest ``score`` down until the labelled transcripts reach the cell's share; the MetaSpot that
    crosses the share is labelled only when its midpoint lies within it, so cells with few large MetaSpots are not
    labelled more on average. Other cells keep ``layer``."""
    out = np.asarray(layer, bool).copy()
    idx = np.flatnonzero(on & (spot_n > 0))
    if not len(idx):
        return out
    cell, n = spot_cell[idx], spot_n[idx].astype(float)
    cells, local = np.unique(cell, return_inverse=True)
    total = np.bincount(local, weights=n)
    share = np.bincount(local, weights=n * out[idx]) / np.maximum(total, 1e-12)
    sig_c = np.asarray(signal, float)[cells]
    elig = (total >= int(min_transcripts)) & np.isfinite(sig_c)
    e = np.flatnonzero(elig)
    pos_pool = np.sort(share[elig & (share > 0)])
    # 空间层无正份额，或大规模切片中正细胞数过少时，沿用原空间层，避免把极少数噪点广播到全片
    if not len(pos_pool) or (len(e) >= int(min_positive_cells) and len(pos_pool) < int(min_positive_cells)):
        return out
    target = np.full(len(cells), np.nan)
    is_zero = elig & (sig_c <= 0)
    if zero_signal is not None:
        is_zero |= elig & np.asarray(zero_signal, bool)[cells]
    target[is_zero] = 0.0
    e_pos = np.flatnonzero(elig & ~is_zero)
    if len(e_pos):
        ranks = np.empty(len(e_pos), float)
        ranks[np.argsort(sig_c[e_pos], kind="stable")] = np.linspace(0.0, 1.0, len(e_pos))
        target[e_pos] = np.interp(ranks, np.linspace(0.0, 1.0, len(pos_pool)), pos_pool)
    s = np.nan_to_num(np.asarray(score, float)[idx], nan=-np.inf)
    order = np.lexsort((-s, local))
    n_sorted = n[order]
    before = np.cumsum(n_sorted) - n_sorted
    first = np.r_[0, np.flatnonzero(np.diff(local[order])) + 1]
    before -= np.repeat(np.cumsum(n_sorted)[first - 1] * (first > 0), np.diff(np.r_[first, len(order)]))
    t = target[local[order]] * total[local[order]]
    hit = np.isfinite(t)
    reach = before + n_sorted / 2  # 越线的 MetaSpot 只在中点未越线时标
    out[idx[order[hit]]] = (reach[hit] < t[hit]) & (t[hit] > 0)
    return out


def labels_from_layers(layers: Mapping[str, np.ndarray], q: Mapping[str, np.ndarray], on: np.ndarray, names: Sequence[str],
                       labels: np.ndarray, broad: str) -> np.ndarray:
    """Single label on one side from the layers: among the layers holding a MetaSpot, the lowest ``q`` (ties:
    ``TIE_ORDER`` of the cytoplasm); MetaSpots in no layer take ``broad``."""
    out = labels.copy()
    out[on] = broad
    best, taken = np.full(len(out), np.inf), np.zeros(len(out), bool)
    ordered = [n for n in TIE_ORDER[False] if n in names] + [n for n in names if n not in TIE_ORDER[False]]
    for name in ordered:
        qv = np.nan_to_num(np.asarray(q.get(name, np.full(len(out), np.nan)), float), nan=np.inf)
        take = on & np.asarray(layers[name], bool) & (~taken | (qv < best))
        out[take], best[take] = name, qv[take]
        taken |= take
    return out


__all__ = ["GATE_Z", "MIN_AXIS_GENES", "MIN_PASSING_STUDIES", "MIN_STUDY_GENES", "amount_layer", "assign_labels", "axis_marker_sets", "cell_signal",
           "exclusive_evidence", "gate_structures", "label_layers", "labels_from_layers", "load_evidence_table", "require_axis_genes",
           "structure_gate"]

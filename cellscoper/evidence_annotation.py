"""Subcellular annotation with built-in held-out validation.

This module contains no pipeline I/O. It answers three questions in order:

1. Does the dataset resolve subcellular localization at all? Symmetric cross-half within-cell nucleus vs cytoplasm
   classification accuracy (resolution gate); when it fails only Nucleus / Cytosol is reported.
2. Where is each structure? A continuous score per MetaSpot read from the representations along the direction of the
   structure's evidence-table genes, with a false-label estimate ``q`` from gene-shuffled cells
   (``structure_axes.annotate``). Structures that pass the per-study gate are labelled from ``q``, and the cell signal
   sets how many MetaSpots of each cell carry the label (``evidence_table``).
3. Do marker genes the annotation never saw land in the labelled regions? (held-out validation, reported)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .gene_symbols import evidence_on_panel


NUCLEAR_STRUCTURES = ("Nucleolus", "Lamina", "Nuclear Pore", "Nuclear Speckle")
CYTOPLASMIC_STRUCTURES = ("ER", "Mitochondria")
FINE_STRUCTURES = NUCLEAR_STRUCTURES + CYTOPLASMIC_STRUCTURES
BROAD_LABEL = {"nuclear": "Nucleus", "cytoplasmic": "Cytosol"}
# Mitochondrially encoded RNAs, when the data measure at least this many, join its markers.
_MIN_MITO_ENCODED = 4

DEFAULTS: Dict[str, Any] = {
    "evidence_validation_folds": 5,
    "evidence_max_cells": 10000,
    "evidence_min_gene_transcripts": 50,
    "evidence_min_resolution": 0.7,
    "evidence_bootstrap": 2000,
    "evidence_seed": 0,
    "evidence_axis_q": 0.2,  # false-label estimate at or below which a MetaSpot carries the structure
    "evidence_axis_validation_cells": 3000,  # cells of the held-out report
    "evidence_axis_smooth_transcripts": 50,  # scores are averaged over about this many transcripts
    "evidence_table_file": None,  # RNA localization evidence table (None = the bundled table)
}
AMOUNT_MIN_TRANSCRIPTS = 50  # cells with fewer transcripts on a side keep the q-threshold layer

logger = logging.getLogger("cellscoper")


def add_mito_encoded_markers(marker_sets: Dict[str, List[str]], genes: Sequence[str]) -> None:
    """Add the MT- genes to the Mitochondria markers when ``genes`` (upper case) has at least _MIN_MITO_ENCODED of them."""
    mito_encoded = {g for g in genes if g.startswith("MT-")}
    if len(mito_encoded) >= _MIN_MITO_ENCODED:
        marker_sets["Mitochondria"] = sorted(mito_encoded.union(marker_sets["Mitochondria"]))


def resolution_check(
    cell_ids: Sequence[Any],
    genes: Sequence[Any],
    in_nucleus: Sequence[bool],
    *,
    min_transcripts: int = 200,
    min_compartment_transcripts: int = 10,
    seed: int = 0,
) -> Dict[str, Any]:
    """Symmetric cross-half within-cell nucleus vs cytoplasm accuracy.

    Cells are split into two halves. On each training half, every gene receives a
    shrunk nuclear log-odds weight relative to each cell's nuclear fraction (so
    unlocalized or low-count genes carry near-zero weight). On the independent
    test half, each cell with at least ``min_compartment_transcripts`` in both
    compartments is tested on whether its nuclear transcripts score higher than
    its cytoplasmic transcripts.
    """
    from scipy.stats import spearmanr

    cell_codes, cells = pd.factorize(np.asarray(cell_ids), sort=False)
    gene_codes, gene_names = pd.factorize(np.asarray(genes), sort=False)
    inside = np.asarray(in_nucleus, dtype=bool)
    n_cells, n_genes = len(cells), len(gene_names)
    cell_total = np.bincount(cell_codes, minlength=n_cells).astype(float)
    cell_nuclear = np.bincount(cell_codes, weights=inside, minlength=n_cells)
    cell_cyto = cell_total - cell_nuclear
    expected_per_transcript = (cell_nuclear / np.maximum(cell_total, 1))[cell_codes]
    half_cell = np.random.default_rng(seed).integers(0, 2, n_cells)
    half = half_cell[cell_codes]
    bias = []
    weights = []
    counts = []
    for side in (0, 1):
        mask = half == side
        observed = np.bincount(gene_codes[mask], weights=inside[mask], minlength=n_genes)
        expected = np.bincount(
            gene_codes[mask], weights=expected_per_transcript[mask], minlength=n_genes
        )
        bias.append(np.log2((observed + 0.5) / (expected + 0.5)))
        weights.append(np.log2((observed + 5.0) / (expected + 5.0)))
        counts.append(np.bincount(gene_codes[mask], minlength=n_genes))

    n_ok_sides = []
    n_correct_sides = []
    for train_side in (0, 1):
        test_side = 1 - train_side
        w = weights[train_side]
        m_test = half == test_side
        c_test = cell_codes[m_test]
        g_test = gene_codes[m_test]
        in_test = inside[m_test]
        score_nuc = np.bincount(c_test[in_test], weights=w[g_test[in_test]], minlength=n_cells) / np.maximum(cell_nuclear, 1.0)
        score_cyt = np.bincount(c_test[~in_test], weights=w[g_test[~in_test]], minlength=n_cells) / np.maximum(cell_cyto, 1.0)
        ok = (half_cell == test_side) & (cell_nuclear >= min_compartment_transcripts) & (cell_cyto >= min_compartment_transcripts)
        n_ok_sides.append(int(ok.sum()))
        n_correct_sides.append(int((score_nuc[ok] > score_cyt[ok]).sum()))

    cells_tested = int(sum(n_ok_sides))
    usable = (counts[0] >= min_transcripts / 2) & (counts[1] >= min_transcripts / 2)
    result: Dict[str, Any] = {
        "cells_tested": cells_tested,
        "genes_tested": int(usable.sum()),
        "contrast_genes_per_side": 0,
        "nuclear_fraction": float(inside.mean()) if inside.size else float("nan"),
        "within_cell_accuracy": float("nan"),
        "nuclear_contrast": float("nan"),
        "split_half_spearman": float("nan"),
    }
    if usable.sum() >= 30 and 0.0 < result["nuclear_fraction"] < 1.0:
        b0 = bias[0][usable]
        b1 = bias[1][usable]
        k = min(100, max(10, int(round(0.10 * len(b0)))))
        o0 = np.argsort(b0)
        d01 = float(b1[o0[-k:]].mean() - b1[o0[:k]].mean())
        o1 = np.argsort(b1)
        d10 = float(b0[o1[-k:]].mean() - b0[o1[:k]].mean())
        result["nuclear_contrast"] = float(2.0 ** (0.5 * (d01 + d10)))
        result["contrast_genes_per_side"] = int(k)
        result["split_half_spearman"] = float(spearmanr(b0, b1)[0])
        if cells_tested >= 30 and n_ok_sides[0] > 0 and n_ok_sides[1] > 0:
            result["within_cell_accuracy"] = float(sum(n_correct_sides) / cells_tested)
    return result


def _marker_gene_enrichment(
    observed: np.ndarray,
    expected: np.ndarray,
    is_marker: np.ndarray,
    is_background: np.ndarray,
    *,
    n_boot: int,
    rng: np.random.Generator,
    support_alpha: float,
    min_expected: float = 1.0,
) -> Dict[str, float]:
    """How much more enriched is the typical marker gene than the typical gene?

    Each gene contributes one observed/expected ratio for the labelled
    regions. Comparing medians, with genes as the resampling unit, means the
    answer cannot be carried by one abundant gene, and a label that merely
    excludes some other strongly localized program gains nothing: generic
    genes are enriched there exactly as much as the markers are.
    """
    usable = expected >= float(min_expected)
    ratio = np.log2((observed + 0.5) / (expected + 0.5))
    marker = ratio[usable & is_marker]
    background = ratio[usable & is_background]
    result = {
        "marker_enrichment": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "support_bound": float("nan"),
        "marker_genes_scored": int(marker.size),
        "background_genes_scored": int(background.size),
    }
    if marker.size < 4 or background.size < 20:
        return result
    difference = float(np.median(marker) - np.median(background))
    boot = np.median(
        marker[rng.integers(0, marker.size, (int(n_boot), marker.size))], axis=1
    ) - np.median(
        background[rng.integers(0, background.size, (int(n_boot), background.size))],
        axis=1,
    )
    result.update(
        marker_enrichment=float(2.0**difference),
        ci_low=float(2.0 ** np.percentile(boot, 2.5)),
        ci_high=float(2.0 ** np.percentile(boot, 97.5)),
        support_bound=float(2.0 ** np.percentile(boot, 100.0 * support_alpha)),
    )
    return result


def _median_enrichment(
    observed: np.ndarray, expected: np.ndarray, genes: np.ndarray, background: np.ndarray, min_expected: float = 1.0
) -> float:
    """Point estimate of _marker_gene_enrichment for one gene set (nan when too few genes)."""
    usable = expected >= min_expected
    ratio = np.log2((observed + 0.5) / (expected + 0.5))
    a, b = ratio[usable & genes], ratio[usable & background]
    if a.size < 4 or b.size < 20:
        return float("nan")
    return float(2.0 ** (np.median(a) - np.median(b)))


def _excluded_genes(config: Optional[Mapping[str, Any]]) -> set:
    """Genes listed in ``annotation.reference_exclude_genes_file`` (one per line), upper case."""
    path = (config or {}).get("reference_exclude_genes_file")
    if not path:
        return set()
    with open(str(path), "r", encoding="utf-8") as handle:
        return {line.strip().upper() for line in handle if line.strip()}


def _cell_signal_layers(layers, result, transcripts, genes, inside, spot_codes, cell_codes, spot_cell, spot_nuclear,
                        passed, marker_sets, covered_genes=(), whole=None):
    """Label layers whose amount per cell follows the cell signal (see evidence_table.amount_layer), for every passing
    structure; the position within the cell follows the structure score. Returns (layers, report)."""
    from .evidence_table import amount_layer, cell_signal, signal_from_counts

    gene_col = None if whole is not None else transcripts["feature_name"]
    if whole is not None:
        names, gene_rank, n_cells = whole["genes"], None, whole["n_cells"]
    elif isinstance(gene_col.dtype, pd.CategoricalDtype):  # 只处理类别，不对几亿行字符串排序
        cats = gene_col.cat.categories.astype(str).str.upper().to_numpy(dtype=object)
        names = np.unique(cats)
        gene_rank = np.searchsorted(names, cats)[gene_col.cat.codes.to_numpy()]
    else:
        names, gene_rank = np.unique(genes, return_inverse=True)  # 按基因名排序：并列时按名字顺序
    if whole is None:
        n_cells = int(cell_codes.max()) + 1 if len(cell_codes) else 0
    # 证据表基因 + 各结构标志基因（含另加的线粒体编码基因）
    universe = {g.upper() for g in covered_genes} | {g.upper() for v in marker_sets.values() for g in v}
    covered = np.isin(names, list(universe))
    out, report = dict(layers), {"min_transcripts": AMOUNT_MIN_TRANSCRIPTS, "structures": {}}
    for side, structures in ((False, CYTOPLASMIC_STRUCTURES), (True, NUCLEAR_STRUCTURES)):
        if whole is None:
            part = inside == side
            spot_n = np.bincount(spot_codes[part], minlength=len(spot_nuclear)).astype(float)
        else:
            spot_n = whole["spot_side_size"](side).astype(float)
        for name in [n for n in structures if n in passed]:
            is_marker = np.isin(names, [g.upper() for g in marker_sets.get(name, ())])
            if whole is None:
                signal = cell_signal(cell_codes[part], gene_rank[part], n_cells, len(names), is_marker, covered)
                marker_n = np.bincount(cell_codes[part][is_marker[gene_rank[part]]], minlength=n_cells)
            else:
                *signal_parts, marker_n = whole["signal_counts"](side, is_marker, covered)
                signal = signal_from_counts(*signal_parts)
            before = layers[name]
            out[name] = amount_layer(before, result[f"subcellular_score__{name}"].to_numpy(float), spot_cell, spot_n,
                                     spot_nuclear == side, signal, AMOUNT_MIN_TRANSCRIPTS, zero_signal=marker_n == 0)
            report["structures"][name] = {"marker_genes": int(is_marker.sum()),
                                          "metaspots_before": int(before.sum()), "metaspots_after": int(out[name].sum())}
    return out, report


def _read_transcripts(transcripts: pd.DataFrame, seed: int) -> tuple:
    """Per-transcript codes, MetaSpot-level arrays, gene totals and the resolution check of a transcript table in memory."""
    required = {"cell_id", "feature_name", "metaspot", "in_nucleus"}
    missing = sorted(required - set(transcripts.columns))
    if missing:
        raise ValueError(f"evidence annotation is missing transcript columns: {missing}")
    gene_col = transcripts["feature_name"]
    if isinstance(gene_col.dtype, pd.CategoricalDtype):  # 只转换类别一次：几亿行共用同一批字符串对象
        genes = gene_col.cat.categories.astype(str).str.upper().to_numpy(dtype=object)[gene_col.cat.codes.to_numpy()]
    else:
        genes = gene_col.astype(str).str.upper().to_numpy()
    inside = transcripts["in_nucleus"].to_numpy(dtype=bool)
    spot_codes, spots = pd.factorize(transcripts["metaspot"].to_numpy(), sort=False)
    cell_codes, _ = pd.factorize(transcripts["cell_id"].to_numpy(), sort=False)
    n_spots = len(spots)
    first_row = np.full(n_spots, -1)
    first_row[spot_codes[::-1]] = np.arange(len(transcripts))[::-1]
    spot_cell = cell_codes[first_row]
    nuclear_share = np.bincount(spot_codes, weights=inside, minlength=n_spots) / np.maximum(
        np.bincount(spot_codes, minlength=n_spots), 1
    )
    spot_nuclear = nuclear_share > 0.5
    resolution = resolution_check(transcripts["cell_id"].to_numpy(), genes, inside, seed=seed)
    return (genes, inside, spot_codes, cell_codes, spots, spot_cell, spot_nuclear, np.unique(genes),
            pd.Series(genes).value_counts(), resolution)


def run_evidence_annotation(
    transcripts: Optional[pd.DataFrame],
    config: Optional[Mapping[str, Any]] = None,
    axis_inputs: Optional[Mapping[str, Any]] = None,
    whole: Optional[Mapping[str, Any]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Annotate MetaSpots from a transcript table.

    ``transcripts`` needs ``cell_id``, ``feature_name``, ``metaspot`` and ``in_nucleus``; ``axis_inputs`` holds
    spot_names, ge + ge_block and lens + z. Returns one row per MetaSpot with the final label, one label layer per
    structure, the support level of each final label, per-structure scores and false-label estimates, plus a
    JSON-serializable report.

    ``whole`` replaces ``transcripts`` when they do not fit in memory (sharded_pipeline.py): ``n_cells``; ``genes`` (sorted,
    upper case) and ``gene_totals``; ``spots`` (MetaSpot numbers in order of first appearance, which settles ties between
    equal scores) and in that order ``spot_cell`` and ``spot_nuclear``; ``resolution_sample`` (cell, gene,
    in_nucleus of sampled cells); ``spot_side_size(side)`` and ``signal_counts(side, is_marker, covered)``. The MetaSpot
    column of the result then holds MetaSpot numbers.
    """
    from .evidence_table import (MIN_AXIS_GENES, TIE_ORDER, assign_labels, axis_marker_sets, exclusive_evidence,
                                 gate_structures, label_layers, labels_from_layers, load_evidence_table,
                                 require_axis_genes)

    options = dict(DEFAULTS)
    options.update({k: v for k, v in (config or {}).items() if k in DEFAULTS and v is not None})
    if whole is not None:
        genes = inside = spot_codes = cell_codes = None
        spots, spot_cell, spot_nuclear = whole["spots"], whole["spot_cell"], whole["spot_nuclear"]
        panel_genes, gene_totals = whole["genes"], whole["gene_totals"]
        resolution = resolution_check(*whole["resolution_sample"], seed=int(options["evidence_seed"]))
    else:
        (genes, inside, spot_codes, cell_codes, spots, spot_cell, spot_nuclear, panel_genes, gene_totals,
         resolution) = _read_transcripts(transcripts, int(options["evidence_seed"]))
    acc = resolution["within_cell_accuracy"]
    contrast = resolution["nuclear_contrast"]
    rho = resolution["split_half_spearman"]
    resolution["determinable"] = bool(np.isfinite(acc))
    resolution["passed"] = bool(resolution["determinable"] and acc >= float(options["evidence_min_resolution"]))
    resolution["status"] = (
        "indeterminate" if not resolution["determinable"] else "pass" if resolution["passed"] else "fail"
    )
    sides = {True: NUCLEAR_STRUCTURES, False: CYTOPLASMIC_STRUCTURES}
    broad = {True: BROAD_LABEL["nuclear"], False: BROAD_LABEL["cytoplasmic"]}
    # 结构轴与门控都由 RNA 定位证据表决定（evidence_table.py）；面板上的旧名/别名在 gene_symbols 中换算
    evidence = exclusive_evidence(evidence_on_panel(
        load_evidence_table(options["evidence_table_file"], _excluded_genes(config)), panel_genes,
        _excluded_genes(config)), sides)
    marker_sets = axis_marker_sets(evidence, sides, (True, False))
    add_mito_encoded_markers(marker_sets, panel_genes)
    report: Dict[str, Any] = {
        "method": "evidence",
        "settings": {k: options[k] for k in DEFAULTS},
        "resolution": resolution,
        "reference_marker_genes": {k: len(v) for k, v in marker_sets.items()},
        "structures": {},
    }
    result = pd.DataFrame({"metaspot": spots})
    result["subcellular_broad_compartment"] = np.where(
        spot_nuclear, BROAD_LABEL["nuclear"], BROAD_LABEL["cytoplasmic"]
    )
    labels = result["subcellular_broad_compartment"].to_numpy(dtype=object).copy()
    for name in FINE_STRUCTURES:
        result[f"subcellular_score__{name}"] = np.nan
        result[f"subcellular_q__{name}"] = np.nan
    supported: List[str] = []

    if resolution["status"] == "indeterminate":
        logger.warning(
            "Evidence annotation: too few genes (%d) to test whether the data resolve subcellular localization; "
            "structures are labelled without this check.",
            resolution["genes_tested"],
        )
    if resolution["status"] == "fail":
        logger.warning(
            "Evidence annotation: within-cell nucleus/cytoplasm accuracy is "
            "too low (%.1f%% < %.1f%%; contrast %.2fx, Spearman %.2f). The data "
            "do not resolve subcellular localization; only Nucleus/Cytosol is reported.",
            100.0 * acc,
            100.0 * float(options["evidence_min_resolution"]),
            contrast,
            rho,
        )
    else:
        from .runtime import _preferred_n_jobs  # 导入 runtime 会改写线程环境变量；只读结果时不应触发
        from .structure_axes import annotate as annotate_axes

        lens = (axis_inputs or {}).get("lens")
        if lens is None or "gene_loadings" not in lens:
            raise ValueError("evidence annotation needs the LENS model (adata1.uns['lens'])")
        table, structure_report = annotate_axes(
            transcripts, axis_inputs or {}, sides, broad, marker_sets, options, n_jobs=_preferred_n_jobs(),
        )
        rows = spots if whole is not None else pd.Index(table["metaspot"].astype(str)).get_indexer(pd.Index(np.asarray(spots)).astype(str))
        report["structures"].update(structure_report)
        for name in FINE_STRUCTURES:
            if f"score__{name}" in table:
                result[f"subcellular_score__{name}"] = table[f"score__{name}"].to_numpy()[rows]
                result[f"subcellular_q__{name}"] = table[f"q__{name}"].to_numpy()[rows]
        # 结构按研究过 LENS 门槛；标签层 = 误标估计 <= evidence_axis_q 的 MetaSpot，每个结构单独一层（可重叠）
        passed, gate_report = gate_structures(evidence, lens, gene_totals, sides, seed=int(options["evidence_seed"]))
        # 门控用一项研究的全部基因，结构轴只用独有基因：独有基因太少时轴的方向不可靠，不命名
        gated, passed = passed, require_axis_genes(passed, gate_report, marker_sets, lens["gene_names"])
        if gated - passed:
            logger.warning(
                "Evidence annotation: %s passed the study gate but not labelled; fewer than %d measured reference "
                "genes are specific to the structure.",
                ", ".join(f"{n} ({gate_report[n]['axis_genes']} genes)" for n in FINE_STRUCTURES if n in gated - passed),
                MIN_AXIS_GENES,
            )
        q_values = {name: result[f"subcellular_q__{name}"].to_numpy() for name in FINE_STRUCTURES}
        labels = assign_labels(q_values, spot_nuclear, passed, sides, broad, float(options["evidence_axis_q"]))
        layers = label_layers(q_values, spot_nuclear, passed, sides, float(options["evidence_axis_q"]))
        # 每个细胞中结构的量按细胞层面信号重新分配，位置按结构分数（evidence_table.py）
        layers, amount_report = _cell_signal_layers(layers, result, transcripts, genes, inside, spot_codes, cell_codes,
                                                    spot_cell, spot_nuclear, passed, marker_sets, set(evidence.gene),
                                                    whole)
        labels = labels_from_layers(layers, q_values, ~spot_nuclear, [n for n in CYTOPLASMIC_STRUCTURES if n in passed],
                                    labels, BROAD_LABEL["cytoplasmic"])
        labels = labels_from_layers(layers, q_values, spot_nuclear, [n for n in TIE_ORDER[True] if n in passed],
                                    labels, BROAD_LABEL["nuclear"])
        for name, layer in layers.items():
            result[f"subcellular_label__{name}"] = layer
        supported = [n for n in FINE_STRUCTURES if n in passed]
        report["evidence_table"] = {"structures": gate_report, "layer_amount": amount_report,
                                    "supported_structures": supported,
                                    "layer_metaspot_fraction": {n: float(result[f"subcellular_label__{n}"].mean())
                                                                for n in FINE_STRUCTURES}}
    result["subcellular_annotation"] = labels
    report["supported_structures"] = supported
    report["unsupported_structures"] = [
        name
        for name in FINE_STRUCTURES
        if name not in supported
        and report["structures"].get(name, {}).get("marker_genes_used")
    ]
    report["structures_without_markers"] = [
        name
        for name in FINE_STRUCTURES
        if not report["structures"].get(name, {}).get("marker_genes_used")
    ]
    # 每个最终标签的来源：粗标签来自核分割，细标签来自通过门控的结构
    result["subcellular_annotation_support"] = np.where(
        np.isin(labels, list(BROAD_LABEL.values())), "segmentation", "validated"
    )
    report["label_metaspot_fraction"] = {
        str(k): float(v)
        for k, v in pd.Series(labels).value_counts(normalize=True).items()
    }
    return result, report

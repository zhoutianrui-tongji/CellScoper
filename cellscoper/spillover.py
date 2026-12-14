"""Flag transcripts that probably belong to a neighbouring cell.

Segmentation assigns some transcripts of adjacent cells to the wrong cell. They
form compact patches inside the cell and are easily mistaken for subcellular
structure. A gene that the cell's own type barely expresses is the tell-tale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD


def relative_type_expression(
    spatial_df: pd.DataFrame, n_types: int = 10, seed: int = 0, return_cell_types: bool = False
):
    """Per transcript: expression of its gene in the cell's type relative to the
    type that expresses the gene most (1 = this type is the top expresser).

    return_cell_types=True 时另返回 (每条转录本的细胞编号, 每个细胞的内部 k-means 类别)，供诊断图使用。"""
    cell_codes, cells = pd.factorize(spatial_df["cell_id"])
    names = spatial_df["feature_name"]
    if isinstance(names.dtype, pd.CategoricalDtype):
        # Same codes as factorising the strings (first-appearance order), without
        # building one Python string per transcript.
        category_codes = names.cat.codes.to_numpy()
        order = pd.unique(category_codes[category_codes >= 0])
        remap = np.full(len(names.cat.categories), -1, dtype=np.int64)
        remap[order] = np.arange(len(order))
        gene_codes = np.where(category_codes >= 0, remap[np.maximum(category_codes, 0)], -1)
        genes = pd.Index(names.cat.categories[order].astype(str))
    else:
        gene_codes, genes = pd.factorize(names.astype(str))
    if not can_group_cells(len(cells), len(genes), n_types):
        ones = np.ones(len(spatial_df))
        return (ones, cell_codes, np.zeros(len(cells), np.int64)) if return_cell_types else ones
    counts = sp.csr_matrix(
        (np.ones(len(spatial_df), np.float32), (cell_codes, gene_codes)),
        shape=(len(cells), len(genes)),
    )
    relative, cell_type = type_relative_table(counts, n_types, seed)
    per_transcript = relative[cell_type[cell_codes], gene_codes]
    return (per_transcript, cell_codes, cell_type) if return_cell_types else per_transcript


def can_group_cells(n_cells: int, n_genes: int, n_types: int = 10) -> bool:
    """Whether there are enough cells and genes to form cell types; without them no transcript is foreign."""
    return min(int(n_types), n_cells) >= 2 and n_genes >= 3


def type_relative_table(counts: sp.csr_matrix, n_types: int = 10, seed: int = 0):
    """(cell type x gene expression relative to the gene's top type, type per cell) from a cell x gene count matrix."""
    n_cells, n_genes = counts.shape
    n_types = min(int(n_types), n_cells)
    norm = sp.diags(1e4 / np.asarray(counts.sum(1)).ravel()) @ counts
    norm.data = np.log1p(norm.data)
    # Cell groups: k-means on up to 30 SVD components; no external cell-type labels are needed.
    # Rare types that k-means merges with a larger one keep their genes only if that type also expresses them.
    n_comp = max(1, min(30, n_genes - 1, n_cells - 1))
    embedding = TruncatedSVD(n_comp, random_state=seed).fit_transform(norm)
    cell_type = KMeans(n_types, n_init=10, random_state=seed).fit_predict(embedding)
    membership = sp.csr_matrix(
        (np.ones(n_cells, np.float32), (cell_type, np.arange(n_cells))),
        shape=(n_types, n_cells),
    )
    type_counts = (membership @ counts).toarray()
    fraction = type_counts / type_counts.sum(1, keepdims=True).clip(min=1)
    return fraction / fraction.max(0, keepdims=True).clip(min=1e-12), cell_type

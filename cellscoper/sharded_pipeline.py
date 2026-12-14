"""Run one section that is too large for memory (``execution.sharded_min_transcripts``) in shards of whole cells.

Only work that is independent between cells runs shard by shard: geometry, MetaSpots, MetaSpot vectors, LENS tokens,
output files. Everything learned or calibrated uses the whole section: the foreign-transcript table, winsor limits, the
composition model, the gene embedding, LENS (each epoch draws its MetaSpots from all shards), MetaDomains, thresholds
and the amount ranking. Samples are drawn with the same generators, in the same cell order, as in the in-memory
pipeline, so a section that fits in memory gives the same result either way.

Steps are recorded in ``<intermediate>/sharded/state.json``; a stopped run continues after the last finished step when
inputs, settings and code are unchanged.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Mapping, Optional

import anndata as ad
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from .keys import COMPACT_STRING_COLS, LENS_REP, METASPOT_COL, METASPOT_LOCAL_COL
from .runtime import _preferred_n_jobs, _replace_obs_columns
from .transcript_store import MISSING_FLAG, TranscriptStore, partition_input, raw_directory, read_raw

log = logging.getLogger("cellscoper")

DEFAULT_MIN_TRANSCRIPTS = 600_000_000
DEFAULT_SHARD_TRANSCRIPTS = 400_000_000
LENS_SPOTS_PER_EPOCH = 1_000_000   # 分批运行时 lens_spots_per_epoch 为 0（每轮用全部 MetaSpot）改用此值
RESOLUTION_CELLS = 20_000          # 分辨率检查抽样的细胞数
TOKEN_BUILD_SPOTS = 2**19
WRITE_ROWS = 2**20


class _Steps:
    """Finished steps of a run; a different fingerprint starts over."""

    def __init__(self, directory: str, fingerprint: str, resume: bool):
        self.directory, self.path = directory, os.path.join(directory, "state.json")
        state = {}
        if resume and os.path.isfile(self.path):
            with open(self.path, encoding="utf-8") as handle:
                state = json.load(handle)
        if state.get("fingerprint") != fingerprint:
            shutil.rmtree(directory, ignore_errors=True)
            state = {"fingerprint": fingerprint, "done": []}
        os.makedirs(directory, exist_ok=True)
        self.state = state

    def run(self, name: str, function: Callable[[], Any]) -> Any:
        """Result of ``function``, kept as ``<name>.joblib``; read back when the step was finished before."""
        result_path = os.path.join(self.directory, f"{name}.joblib")
        if name in self.state["done"]:
            log.info("Sharded run · %s: already done", name)
            return joblib.load(result_path)
        t0 = time.time()
        result = function()
        joblib.dump(result, result_path)
        self.state["done"].append(name)
        with open(self.path + ".tmp", "w", encoding="utf-8") as handle:
            json.dump(self.state, handle, indent=2)
        os.replace(self.path + ".tmp", self.path)
        log.info("Sharded run · %s: done (%.0fs)", name, time.time() - t0)
        return result


# ---------------------------------------------------------------- Module 1–4
def _foreign_table(directory: str, part: Mapping[str, Any], out_dir: str, threshold: float) -> Optional[Dict[str, np.ndarray]]:
    """Expression of every gene in every cell type relative to its top type, and the type of each cell (None: no types)."""
    from .checkpoints import _io_should_write_figures
    from .run_figures import plot_foreign_counts
    from .spillover import can_group_cells, type_relative_table

    n_cells, n_genes, bounds = len(part["cell_names"]), len(part["genes"]), part["bounds"]
    if not can_group_cells(n_cells, n_genes):
        return None
    blocks = []
    for k in range(len(bounds) - 1):
        raw = read_raw(directory, k, part["raw_dtypes"], ["cell", "gene"])
        blocks.append(sp.csr_matrix((np.ones(len(raw["cell"]), np.float32), (raw["cell"] - bounds[k], raw["gene"])),
                                    shape=(bounds[k + 1] - bounds[k], n_genes)))
    file_order = np.argsort(part["first_seen"])  # SVD 和 k-means 的结果与行序有关：与内存路径一样按首次出现顺序
    counts = sp.vstack(blocks, format="csr")[file_order]
    del blocks
    counts.sort_indices()
    relative, type_in_order = type_relative_table(counts)
    foreign = relative <= threshold
    before = np.asarray(counts.sum(1)).ravel()
    gone = np.zeros(n_cells)
    for t in range(len(relative)):
        gone[type_in_order == t] = np.asarray(counts[type_in_order == t][:, foreign[t]].sum(1)).ravel()
    log.info("Removed %d of %d transcripts (%.1f%%) whose gene is foreign to the cell's type",
             int(gone.sum()), int(before.sum()), 100.0 * gone.sum() / before.sum())
    if _io_should_write_figures():
        try:
            plot_foreign_counts(out_dir, before, gone, type_in_order, threshold)
        except Exception as exc:  # 诊断图失败不影响运行结果
            log.warning("Diagnostic figure 01_foreign_transcripts failed: %s", exc)
    cell_type = np.empty(n_cells, np.int64)
    cell_type[file_order] = type_in_order
    return {"foreign": foreign, "cell_type": cell_type}


def _geometry_shard(store: TranscriptStore, k: int, part: Mapping[str, Any], foreign: Optional[Mapping[str, np.ndarray]],
                    module1: Mapping[str, Any]) -> Dict[str, Any]:
    """Module 1 of one shard without the winsor limits, which need every transcript."""
    from .geometry import build_point_geometry_v2

    raw = read_raw(store.directory, k, part["raw_dtypes"])
    cell = raw.pop("cell")
    if foreign is not None:
        keep = ~foreign["foreign"][foreign["cell_type"][cell], raw["gene"]]
        cell, raw = cell[keep], {name: x[keep] for name, x in raw.items()}
    order = np.argsort(cell, kind="stable")
    cell, raw = cell[order], {name: x[order] for name, x in raw.items()}
    present, first, local = np.unique(cell, return_index=True, return_inverse=True)
    names = part["cell_names"][present]
    gene, source_row = raw.pop("gene"), raw.pop("source_row")
    frame = pd.DataFrame({"cell_id": pd.array(names, dtype="string").take(local)})
    for name in ("overlaps_nucleus", "x_location", "y_location", "z_location"):
        if name in raw:
            x = raw.pop(name)
            frame[name] = pd.array(np.where(x == MISSING_FLAG, np.nan, x), dtype="Int8") if name == "overlaps_nucleus" else x
    common = pd.Index(names)
    points = build_point_geometry_v2(
        frame, part["nucleus_bounds"][part["nucleus_bounds"]["cell_id"].isin(common)],
        part["cell_bounds"][part["cell_bounds"]["cell_id"].isin(common)], names,
        include_directional=bool(module1.get("include_directional", True)),
        use_input_nucleus_flags=bool(module1.get("use_input_nucleus_flags", False)), winsor_perc=None,
        boundary_distance=str(module1.get("boundary_distance", "vertex")))
    store.save(k, "gene", gene)
    store.save(k, "source_row", source_row)
    columns = [c for c in points.columns if c != "cell_id"]
    for name in columns:
        x = points[name]
        store.save(k, name, x.fillna(MISSING_FLAG).to_numpy(np.int8) if name == "overlaps_nucleus" else x.to_numpy())
    n_genes = len(part["genes"])
    first_gene = np.full(n_genes, np.iinfo(np.int64).max)
    np.minimum.at(first_gene, gene, source_row)
    has_z = "z_location" in columns and bool(np.isfinite(points["z_location"].to_numpy()).all())
    shutil.rmtree(raw_directory(store.directory, k))
    return {"present": present, "starts": np.r_[first, len(cell)], "first_row": source_row[first], "first_gene": first_gene,
            "gene_counts": np.bincount(gene, minlength=n_genes), "columns": columns, "has_z": has_z}


def _finish_store(store: TranscriptStore, part: Mapping[str, Any], shards, module1: Mapping[str, Any]) -> Dict[str, Any]:
    """Order of cells and genes after the removal of foreign transcripts, and the winsor limits over all transcripts."""
    from .geometry import WINSOR_COLUMNS

    present = np.concatenate([s["present"] for s in shards])
    file_rank = np.empty(len(present), np.int64)
    file_rank[np.argsort(np.concatenate([s["first_row"] for s in shards]))] = np.arange(len(present))
    gene_counts = np.sum([s["gene_counts"] for s in shards], axis=0)
    gene_order = np.argsort(np.min([s["first_gene"] for s in shards], axis=0), kind="stable")[:int((gene_counts > 0).sum())]
    gene_rank = np.full(len(gene_counts), -1, np.int64)
    gene_rank[gene_order] = np.arange(len(gene_order))
    perc = [int(module1.get("winsor_perc_low", 1)), int(module1.get("winsor_perc_high", 99))]
    limits = {c: np.nanpercentile(np.concatenate([store.load(k, c) for k in range(store.n_shards)]), perc) for c in WINSOR_COLUMNS}
    return {"cell_names": part["cell_names"][present], "file_rank": file_rank,
            "cell_bounds": np.r_[0, np.cumsum([len(s["present"]) for s in shards])], "starts": [s["starts"] for s in shards],
            "genes": part["genes"][gene_order], "gene_rank": gene_rank, "gene_counts": gene_counts[gene_order],
            "columns": shards[0]["columns"], "limits": limits,
            "axes": ["x_location", "y_location"] + (["z_location"] if all(s["has_z"] for s in shards) else [])}


def _composition_model(store: TranscriptStore, layout: Mapping[str, Any]):
    """Module 2 fitted on the same sampled cells as in memory. Returns (feature columns, model)."""
    from .composition import build_composition_embeddings

    in_file_order = np.argsort(store.file_rank)

    def load_cells(names):
        rows = store.sample(pd.Index(store.cell_names).get_indexer(names), ("x_location", "y_location"))
        return pd.DataFrame({"cell_id": store.cell_names[rows["cell"]], "x_location": rows["x_location"],
                             "y_location": rows["y_location"], "feature_name": store.genes[store.gene_rank[rows["gene"]]]})

    _, columns, model = build_composition_embeddings(
        pd.DataFrame(columns=layout["columns"]), None, None, gene_counts=pd.Series(layout["gene_counts"], index=store.genes),
        unique_cells=store.cell_names[in_file_order], load_cells=load_cells)
    return columns, model


def _metaspot_shard(store: TranscriptStore, k: int, layout: Mapping[str, Any], composition, module3: Mapping[str, Any]) -> Dict[str, Any]:
    """Modules 3-4 of one shard: MetaSpots, their geometry summary and the MetaSpot x gene counts."""
    from .metaspots import _metaspot_segmentation_audit, build_adata1, per_cell_clustering
    from .pipeline import METASPOT_COUNT_OPTIONS, module3_options

    cell = store.cell(k)
    names = store.cell_names[store.cell_bounds[k]:store.cell_bounds[k + 1]]
    frame = pd.DataFrame({"cell_id": pd.array(names, dtype="string").take(cell)})
    for name in layout["columns"]:
        if name in ("overlaps_nucleus", "feature_name"):
            continue
        x = store.load(k, name)
        if name in layout["limits"]:
            x = np.clip(x, *layout["limits"][name]).astype(np.float32, copy=False)
            store.save(k, name, x)  # 重复截尾结果不变，中断后重跑本步是安全的
        frame[name] = x
    gene = store.load(k, "gene")
    frame["feature_name"] = pd.Categorical.from_codes(store.gene_rank[gene], categories=store.genes)
    columns, model = composition
    options = module3_options(module3)
    frame = per_cell_clustering(frame, columns, composition_model=model, **options)
    audit = _metaspot_segmentation_audit(frame, **{o: options[o] for o in METASPOT_COUNT_OPTIONS})
    table = build_adata1(frame)
    spot = pd.Categorical(frame[METASPOT_COL], categories=table.obs_names).codes.astype(np.int64)
    store.save(k, "spot", spot.astype(np.int32))
    store.save(k, METASPOT_LOCAL_COL, frame[METASPOT_LOCAL_COL].to_numpy(np.int32))
    inside = frame["in_nucleus"].to_numpy(bool)
    S = table.n_obs
    size = np.bincount(spot, minlength=S)
    xyz = store.xyz(k)
    centroid = np.column_stack([np.bincount(spot, weights=xyz[:, j], minlength=S) / size for j in range(xyz.shape[1])])
    spot_cell = np.empty(S, np.int64)
    spot_cell[spot] = cell
    counts = table.X.tocsr()
    counts = sp.csr_matrix((counts.data, pd.Index(store.genes).get_indexer(table.var_names.astype(str))[counts.indices], counts.indptr),
                           shape=(S, len(store.genes)))
    counts.sort_indices()
    sp.save_npz(store.path(k, "spot_counts.npz"), counts, compressed=False)
    sides = sp.csr_matrix((np.ones(len(cell), np.float32), (cell * 2 + inside, store.gene_rank[gene])),
                          shape=(2 * len(names), len(store.genes)))
    sp.save_npz(store.path(k, "side_counts.npz"), sides, compressed=False)
    in_spot_order = store.gene_rank[gene][np.argsort(spot, kind="stable")]
    return {"obs": table.obs, "size": size, "inside": np.bincount(spot, weights=inside, minlength=S).astype(np.int64),
            "centroid": centroid, "spot_cell": spot_cell + store.cell_bounds[k], "audit": audit,
            "lens_genes": pd.unique(in_spot_order)}


# ---------------------------------------------------------------- Module 5
def _coordinates(rows: Mapping[str, np.ndarray], axes) -> np.ndarray:
    return np.column_stack([rows[a] for a in axes]).astype(np.float64)


def _nearest_distance(store: TranscriptStore, group_order: np.ndarray, seed: int, max_cells: int = 200) -> float:
    """``median_nearest_neighbour_distance`` on the cells it would draw; ``group_order``: cells in the caller's order."""
    from .spatial_gene_embedding import median_nearest_neighbour_distance

    if len(group_order) > max_cells:
        group_order = group_order[np.random.default_rng(seed).choice(len(group_order), max_cells, replace=False)]
    rows = store.sample(group_order, ("x_location", "y_location"))
    return median_nearest_neighbour_distance(rows["cell"], _coordinates(rows, ("x_location", "y_location")), max_cells=max_cells)


def _embedding_cells(store: TranscriptStore, group_order: np.ndarray, max_cells: int, seed: int) -> Dict[str, np.ndarray]:
    """Transcripts of the cells ``fit_gene_embedding`` would draw; ``group`` numbers them in the caller's cell order."""
    picked = np.arange(len(group_order))
    if len(group_order) > max_cells:
        picked = np.sort(np.random.default_rng(seed).choice(len(group_order), max_cells, replace=False))
    rows = store.sample(group_order[picked], (*store.axes, "in_nucleus"))
    rank = np.full(len(store.cell_names), -1, np.int64)
    rank[group_order] = np.arange(len(group_order))
    rows["group"] = rank[rows["cell"]]
    return rows


def _gene_embedding(store: TranscriptStore, m5: Mapping[str, Any], path: str) -> Dict[str, Any]:
    """Spatial gene embedding (``metaspot_gene_embedding``): genes fitted once, MetaSpot vectors written to ``path``."""
    from .metadomains import gene_embedding_options
    from .spatial_gene_embedding import (MULTISCALE_NN, NEIGHBOUR_RADIUS_NN, PAIR_RADIUS_NN, _metaspot_vectors,
                                         fit_gene_embedding, resolve_radius)

    options = gene_embedding_options(m5)
    scale = str(options["scale"] or "density").strip().lower()
    if scale not in {"density", "multiscale"}:
        raise ValueError("gene_embedding_scale must be 'density' or 'multiscale'")
    n_jobs, seed, G = _preferred_n_jobs(), options["seed"], len(store.genes)
    groups = np.argsort(store.file_rank)
    groups = groups[store.cell_sizes[groups] >= 2]
    nearest = _nearest_distance(store, groups, seed)
    rows = _embedding_cells(store, groups, options["max_cells"], seed)
    xyz, gene = _coordinates(rows, store.axes), store.gene_rank[rows["gene"]]
    multiples = [(m, m * NEIGHBOUR_RADIUS_NN / PAIR_RADIUS_NN) for m in MULTISCALE_NN] if scale == "multiscale" else [
        (PAIR_RADIUS_NN, NEIGHBOUR_RADIUS_NN)]
    S, fitted, radii = int(store.spot_offset[-1]), [], []
    for pair_nn, neighbour_nn in multiples:
        pr, nr = resolve_radius(options["pair_radius"], nearest, pair_nn), resolve_radius(options["neighbour_radius"], nearest, neighbour_nn)
        log.info("Spatial gene embedding radii (%dD, coordinate units): median nearest neighbour=%.4g, pair=%.4g, neighbourhood=%.4g",
                 len(store.axes), nearest, pr, nr)
        kept, embedding = fit_gene_embedding(rows["group"], gene, xyz, G, pair_radius=pr, dim=options["dim"],
                                             min_gene_count=options["min_gene_count"], pseudo_count=options["pseudo_count"],
                                             max_cells=options["max_cells"], seed=seed, n_jobs=n_jobs)
        fitted.append((kept, embedding))
        radii.append(nr)
    del rows, xyz, gene
    dims = [e.shape[1] for _, e in fitted]
    at = np.r_[0, np.cumsum(dims)]
    block = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(S, int(at[-1])))
    norms = np.zeros((len(fitted), S), np.float32)
    for k in range(store.n_shards):
        a, b = store.spot_offset[k], store.spot_offset[k + 1]
        cell, xyz, part = store.cell(k), store.xyz(k), store.load(k, "in_nucleus")
        gene, spot = store.gene_rank[store.load(k, "gene")], store.load(k, "spot").astype(np.int64)
        for i, (kept, embedding) in enumerate(fitted):
            vectors = _metaspot_vectors(cell, gene, xyz, part, spot, kept, embedding, G, b - a, radii[i], n_jobs)
            norms[i, a:b] = np.linalg.norm(vectors, axis=1)
            block[a:b, at[i]:at[i + 1]] = vectors
    vectors = [e for _, e in fitted]
    if len(fitted) > 1:  # 各尺度等权：除以全部 MetaSpot 的平均行范数
        factors = [max(float(n.mean()), 1e-12) for n in norms]
        for k in range(store.n_shards):
            a, b = store.spot_offset[k], store.spot_offset[k + 1]
            for i, factor in enumerate(factors):
                block[a:b, at[i]:at[i + 1]] = block[a:b, at[i]:at[i + 1]] / factor
        vectors = [v / f for v, f in zip(vectors, factors)]
    block.flush()
    return {"genes": store.genes[fitted[-1][0]].astype(str), "vectors": np.hstack(vectors).astype(np.float32),
            "scale_dims": np.asarray(dims), "neighbour_radii": np.asarray(radii, np.float64)}


class DiskTokens:
    """Token source of ``fit_lens`` on disk: one fixed-size record per MetaSpot (own transcripts, then context)."""

    def __init__(self, path: str, dtype: np.dtype, n_spots: int, n_rows: int, V: int, null_spots: np.ndarray, null_gene: np.ndarray):
        self.path, self.dtype, self.n_spots, self.n_rows, self.V = path, dtype, n_spots, n_rows, V
        self.null_spots, self.null_gene, self.null = null_spots, null_gene, False
        self.n_pos_columns = 3
        self.table_bytes = n_spots * dtype.itemsize

    def to(self, dev) -> None:
        import torch

        self.dev, self.tab_dev = dev, torch.device("cpu")
        self.table = np.memmap(self.path, dtype=np.uint8, mode="r", shape=(self.n_spots, self.dtype.itemsize))
        self.pool = ThreadPoolExecutor(max(1, _preferred_n_jobs()))

    def prepare(self, spots: np.ndarray) -> None:
        """Read the records of ``spots`` into memory, in file order and with several readers."""
        self.rows = np.unique(spots)
        cuts = np.linspace(0, len(self.rows), self.pool._max_workers + 1).astype(np.int64)
        records = np.empty((len(self.rows), self.dtype.itemsize), np.uint8)
        list(self.pool.map(lambda ab: np.take(self.table, self.rows[ab[0]:ab[1]], axis=0, out=records[ab[0]:ab[1]], mode="clip"),
                           [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]))
        self.records = records.view(self.dtype).reshape(-1)

    def take(self, spots: np.ndarray):
        import torch

        r = self.records[np.searchsorted(self.rows, spots)]
        T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(self.dev)
        gene = self.null_gene[np.searchsorted(self.null_spots, spots)] if self.null else r["gene"]
        valid = T(r["flag"] > 0)
        side = T((r["flag"] == 2).astype(np.float32)).unsqueeze(-1)
        radial = T(r["radial"]) if "radial" in self.dtype.names else valid.float().unsqueeze(-1).expand(-1, -1, 2) * 0.5
        return valid, T(gene.astype(np.int64)), torch.cat([radial, side], -1), T(r["rel"])

    def use_null(self, rng) -> None:
        self.null = True  # 打乱后的基因在建表时已按同一随机数序列算好


def _lens_tokens(store: TranscriptStore, spots: Mapping[str, Any], m5: Mapping[str, Any], path: str) -> Dict[str, Any]:
    """Input tables of LENS (first half of ``lens_embedding``), written shard by shard."""
    from .lens import (CONTEXT_NN, MAX_LEN, gene_tokens, lens_vocabulary, null_cell_sample, null_gene_shuffle, side_gene_counts,
                       token_rows)

    seed = int(m5.get("random_seed", 42))
    absolute = bool(m5.get("lens_absolute_position", False))
    null_cells = int(m5.get("lens_null_cells", 10000))
    rng = np.random.default_rng(seed)
    n_cells, sizes = len(store.cell_names), store.cell_sizes
    groups = np.flatnonzero(sizes >= 2)
    nn_dist = _nearest_distance(store, groups, seed)
    # 基因编号与内存路径一致：按 MetaSpot 排序后首次出现的顺序
    lens_order = pd.unique(np.concatenate(spots["lens_genes"]))
    lens_rank = np.empty(len(store.genes), np.int64)
    lens_rank[lens_order] = np.arange(len(lens_order))
    vocab, tok_of = lens_vocabulary(spots["gene_counts"][lens_order])
    V = len(vocab)
    fields = [("gene", np.min_scalar_type(V), 2 * MAX_LEN), ("flag", np.uint8, 2 * MAX_LEN), ("rel", np.float32, (2 * MAX_LEN, 3))]
    if absolute:
        fields.append(("radial", np.float32, (2 * MAX_LEN, 2)))
    dtype = np.dtype(fields)  # flag：0 空位，1 胞质，2 核内
    S = int(store.spot_offset[-1])
    r_null, picked = null_cell_sample(n_cells, null_cells, seed) if null_cells else (None, np.zeros(0, np.int64))
    is_null_cell = np.isin(np.arange(n_cells), picked)
    sides, null_gene, spot_key = [], [], []
    with open(path, "wb") as handle:
        for k in range(store.n_shards):
            spot = store.load(k, "spot")
            order = np.argsort(spot, kind="stable")
            spot = spot[order].astype(np.int64)
            cells, side = store.cell(k)[order], store.load(k, "in_nucleus")[order].astype(bool)
            tok = tok_of[lens_rank[store.gene_rank[store.load(k, "gene")]]][order]
            xyz = np.zeros((len(order), 3))
            xyz[:, :len(store.axes)] = store.xyz(k)[order]
            n_spots, n_sides = int(store.spot_offset[k + 1] - store.spot_offset[k]), 2 * (len(store.starts[k]) - 1)
            starts = np.searchsorted(spot, np.arange(n_spots))
            size = np.diff(np.r_[starts, len(spot)])
            centroid = np.add.reduceat(xyz, starts, axis=0) / size[:, None]
            key = cells * 2 + side
            own_key = cells[starts] * 2 + (np.add.reduceat(side.astype(float), starts) / size > 0.5)
            idx, ctx = token_rows(rng, xyz, key, spot, starts, own_key, centroid, CONTEXT_NN * nn_dist)
            sides.append(side_gene_counts(key, tok, n_sides, V))
            shuffled = null_gene_shuffle(tok, key, r_null.random(len(tok))) if null_cells else None
            radial = np.nan_to_num(np.column_stack([store.load(k, c)[order] for c in ("d_nuc_norm", "d_cell_norm")]), nan=0.5) if absolute else None
            feat, centre, unit = xyz.astype(np.float32), centroid.astype(np.float32), np.float32(10 * nn_dist)
            del xyz
            null_here = is_null_cell[cells[starts] + store.cell_bounds[k]]
            for a in range(0, n_spots, TOKEN_BUILD_SPOTS):
                rows = np.hstack([idx[a:a + TOKEN_BUILD_SPOTS], ctx[a:a + TOKEN_BUILD_SPOTS]])
                valid = rows >= 0
                record = np.zeros(len(rows), dtype)
                record["gene"] = np.where(valid, tok[rows], V)
                record["flag"] = np.where(valid, 1 + side[rows], 0)
                f = feat[rows]
                f[~valid] = 0
                record["rel"] = np.clip((f - centre[a:a + TOKEN_BUILD_SPOTS, None]) / unit, -3, 3)
                if absolute:
                    record["radial"] = radial[rows] * valid[..., None]
                record.tofile(handle)
                here = null_here[a:a + TOKEN_BUILD_SPOTS]
                if here.any():
                    null_gene.append(np.where(valid[here], shuffled[rows[here]], V).astype(dtype["gene"].base))
            spot_key.append(own_key + 2 * store.cell_bounds[k])
            log.info("LENS tokens: shard %d of %d written (%d MetaSpots)", k + 1, store.n_shards, n_spots)
    rows = _embedding_cells(store, groups, int(m5.get("gene_embedding_max_cells", 20000)), 0)
    xyz = np.zeros((len(rows["gene"]), 3))
    xyz[:, :len(store.axes)] = _coordinates(rows, store.axes)
    E0 = gene_tokens(rows["group"], lens_rank[store.gene_rank[rows["gene"]]], xyz[:, :len(store.axes)], len(lens_order), vocab,
                     nn_dist, min_gene_count=int(m5.get("gene_embedding_min_gene_count", 100)),
                     max_cells=int(m5.get("gene_embedding_max_cells", 20000)), n_jobs=_preferred_n_jobs())
    spot_key = np.concatenate(spot_key)
    return {"dtype": dtype, "n_spots": S, "n_rows": int(sizes.sum()), "V": V, "C": sp.vstack(sides, format="csr"), "E0": E0, "rng": rng,
            "spot_key": spot_key, "null_spots": np.flatnonzero(is_null_cell[spot_key // 2]),
            "null_gene": np.concatenate(null_gene) if null_gene else np.zeros((0, 2 * MAX_LEN), np.int64),
            "gene_names": store.genes[lens_order][vocab].astype(str), "absolute": absolute, "null_cells": null_cells, "seed": seed}


def _fit_lens(tables: Dict[str, Any], m5: Mapping[str, Any], path: str):
    from .lens import fit_lens

    spots_per_epoch = int(m5.get("lens_spots_per_epoch") or 0)
    if not spots_per_epoch:
        spots_per_epoch = LENS_SPOTS_PER_EPOCH
        log.info("LENS: sharded run trains each epoch on %d MetaSpots drawn from the whole section", spots_per_epoch)
    tokens = DiskTokens(path, tables["dtype"], tables["n_spots"], tables["n_rows"], tables["V"], tables["null_spots"], tables["null_gene"])
    z, diag = fit_lens(
        tokens, spot_cell=tables["spot_key"] // 2, spot_key=tables["spot_key"], n_cells=tables["C"].shape[0] // 2, C=tables["C"],
        E0=tables["E0"], rng=tables["rng"], max_epochs=int(m5.get("lens_max_epochs", 200)), patience=5, spots_per_epoch=spots_per_epoch,
        patience_units=4_000_000, max_units=100_000_000, batch_size=2048, lr=1e-3, seed=tables["seed"], device="auto", log=log.info,
        null_cells=tables["null_cells"], background=str(m5.get("lens_background", "own")), t0=time.time())
    diag.update(gene_names=tables["gene_names"], absolute_position=tables["absolute"])
    return z, diag


# ---------------------------------------------------------------- MetaDomains, annotation
def _side_counts(store: TranscriptStore, k: int) -> sp.csr_matrix:
    return sp.load_npz(store.path(k, "side_counts.npz"))


def _upper_genes(store: TranscriptStore):
    """(sorted upper-case gene names, gene x name matrix that merges genes equal in upper case)."""
    names, column = np.unique(np.array([str(g).upper() for g in store.genes], dtype=object), return_inverse=True)
    n = len(store.genes)
    return names, sp.csr_matrix((np.ones(n, np.float32), (np.arange(n), column)), shape=(n, len(names)))


def _nuclear_log_odds(store: TranscriptStore) -> pd.Series:
    """``gene_nuclear_log_odds`` from the cell side x gene counts."""
    from .metadomain_discovery import nuclear_log_odds

    names, merge = _upper_genes(store)
    obs, exp, n = np.zeros(len(names)), np.zeros(len(names)), np.zeros(len(names))
    for k in range(store.n_shards):
        m = (_side_counts(store, k) @ merge).astype(np.float64)
        nuc, whole = m[1::2], m[0::2] + m[1::2]
        share = np.asarray(nuc.sum(1)).ravel() / np.asarray(whole.sum(1)).ravel()
        obs += np.asarray(nuc.sum(0)).ravel()
        exp += whole.T @ share
        n += np.asarray(whole.sum(0)).ravel()
    return nuclear_log_odds(pd.DataFrame({"obs": obs, "exp": exp, "n": n}, index=pd.Index(names.astype(str), name="gene")))


def _axis_data(store: TranscriptStore, spots: Mapping[str, Any], cells: np.ndarray):
    """Keyword arguments -> AxisData; transcripts are loaded for ``cells`` only. Cells carry their input-order number."""
    from .structure_axes import AxisData

    def build(**settings):
        if len(cells):
            rows = store.sample(cells, ("spot", "in_nucleus", *store.axes))
            sample = {"spot": rows["spot"].astype(np.int64), "cell": store.file_rank[rows["cell"]], "gene": store.gene_rank[rows["gene"]],
                      "xyz": _coordinates(rows, store.axes), "in_nucleus": rows["in_nucleus"].astype(bool)}
        else:
            sample = dict.fromkeys(("spot", "cell", "gene", "xyz", "in_nucleus"))
        return AxisData.from_spots(spots["size"], spots["nuclear"], spots["centroid"], store.file_rank[spots["spot_cell"]], sample,
                                   store.genes.astype(str), **settings)
    return build


def _whole_section(store: TranscriptStore, spots: Mapping[str, Any], seed: int) -> Dict[str, Any]:
    """What ``run_evidence_annotation`` reads from a transcript table, from the shards (its ``whole`` argument)."""
    from .evidence_table import signal_counts

    names, merge = _upper_genes(store)
    n_cells = len(store.cell_names)
    cells = np.arange(n_cells)
    if n_cells > RESOLUTION_CELLS:
        cells = np.sort(np.random.default_rng(seed).choice(n_cells, RESOLUTION_CELLS, replace=False))
    rows = store.sample(cells, ("in_nucleus",))

    def counts_of_side(side, is_marker, top, covered):
        out = [np.zeros(n_cells) for _ in range(4)]
        for k in range(store.n_shards):
            m = (_side_counts(store, k)[int(side)::2] @ merge).tocsr()
            m.sort_indices()
            at = store.file_rank[store.cell_bounds[k]:store.cell_bounds[k + 1]]
            for total, x in zip(out, (*signal_counts(m, is_marker, top, covered), m @ is_marker.astype(np.float64))):
                total[at] = x
        marker, total, has_rna, all_markers = out
        return marker, total, has_rna > 0, all_markers

    return {"n_cells": n_cells, "genes": names, "gene_totals": pd.Series(merge.T @ spots["gene_counts"].astype(np.float64), index=names),
            "spot_cell": store.file_rank[spots["spot_cell"]], "spot_nuclear": spots["nuclear"],
            "resolution_sample": (rows["cell"], merge.indices[store.gene_rank[rows["gene"]]], rows["in_nucleus"].astype(bool)),
            "spot_side_size": lambda side: spots["inside"] if side else spots["size"] - spots["inside"],
            "signal_counts": counts_of_side}


def _metadomain_table(store: TranscriptStore, adata1: ad.AnnData) -> ad.AnnData:
    """Module 6 (``build_adata2_from_adata1_and_pointdf``) with the expression summed over shards."""
    from .metadomains import build_adata2_from_adata1_and_pointdf

    light = ad.AnnData(X=sp.csr_matrix(adata1.shape, dtype=np.float32), obs=adata1.obs, var=adata1.var)
    adata2 = build_adata2_from_adata1_and_pointdf(light, None)
    domain = pd.Index(adata2.obs_names).get_indexer(adata1.obs["meta-domain"].astype(str))
    size = np.bincount(domain, minlength=adata2.n_obs)
    mean, total = np.zeros(adata2.shape), np.zeros(adata2.shape)
    for k in range(store.n_shards):
        x = sp.load_npz(store.path(k, "spot_counts.npz")).astype(np.float64)
        d = domain[store.spot_offset[k]:store.spot_offset[k + 1]]
        member = sp.csr_matrix((np.ones(len(d)), (d, np.arange(len(d)))), shape=(adata2.n_obs, len(d)))
        total += (member @ x).toarray()
        mean += (member @ sp.diags(1.0 / np.maximum(np.asarray(x.sum(1)).ravel(), 1)) @ x).toarray()
    adata2.X = sp.csr_matrix((mean / size[:, None]).astype(np.float32))
    adata2.layers["counts"] = sp.csr_matrix(total.astype(np.float32))
    return adata2


# ---------------------------------------------------------------- 写出
def _write_adata1(store: TranscriptStore, adata1: ad.AnnData, path: str, compression: str) -> None:
    """adata1.h5ad with the MetaSpot x gene counts appended shard by shard."""
    import h5py

    temporary = f"{path}.tmp-{os.getpid()}"
    try:
        adata1.write_h5ad(temporary, compression=compression)
        with h5py.File(temporary, "r+") as handle:
            if "X" in handle:
                del handle["X"]
            group = handle.create_group("X")
            group.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": np.array(adata1.shape)})
            sets = {name: group.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype, chunks=(2**20,), compression=compression)
                    for name, dtype in (("data", np.int32), ("indices", np.int32), ("indptr", np.int64))}

            def append(name, values):
                n = sets[name].shape[0]
                sets[name].resize(n + len(values), axis=0)
                sets[name][n:] = values

            append("indptr", np.zeros(1, np.int64))
            for k in range(store.n_shards):
                x = sp.load_npz(store.path(k, "spot_counts.npz"))
                append("indptr", sets["data"].shape[0] + x.indptr[1:].astype(np.int64))
                append("data", x.data)
                append("indices", x.indices)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _write_transcripts(store: TranscriptStore, obs: pd.DataFrame, annotation: list, directory: str) -> None:
    """final_data_dataset/part-*.parquet: one file per shard, the columns of final_data.parquet, rows grouped by cell."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    temporary = f"{directory}.tmp"
    shutil.rmtree(temporary, ignore_errors=True)
    os.makedirs(temporary)
    text = {METASPOT_COL, *COMPACT_STRING_COLS}

    def table(k: int, a: int, b: int, cell: np.ndarray, loaded: Mapping[str, np.ndarray]) -> "pa.Table":
        spot = loaded["spot"][a:b] + store.spot_offset[k]

        def coded(codes, names, as_text):
            values = pa.DictionaryArray.from_arrays(pa.array(codes.astype(np.int32)), pa.array(np.asarray(names, dtype=object), pa.string()))
            return values.cast(pa.string()) if as_text else values

        out = {"cell_id": coded(cell[a:b], store.cell_names[store.cell_bounds[k]:store.cell_bounds[k + 1]], True)}
        for name in store.columns:
            if name == "overlaps_nucleus":
                x = loaded[name][a:b]
                out[name] = pa.array(x, mask=x == MISSING_FLAG)
            else:
                out[name] = pa.array(loaded[name][a:b], from_pandas=True)
            if name == ("z_location" if "z_location" in store.columns else "y_location"):
                out["feature_name"] = coded(store.gene_rank[loaded["gene"][a:b]], store.genes, False)
        out[METASPOT_LOCAL_COL] = pa.array(loaded[METASPOT_LOCAL_COL][a:b])
        low, high = int(spot.min()), int(spot.max()) + 1
        out[METASPOT_COL] = coded(spot - low, obs.index[low:high], True)
        for name in ["meta-domain", *annotation]:
            x = obs[name]
            if isinstance(x.dtype, pd.CategoricalDtype):
                out[name] = coded(x.cat.codes.to_numpy()[spot], x.cat.categories, name in text)
            else:
                out[name] = pa.array(x.to_numpy()[spot], from_pandas=True)
        return pa.table(out)

    parts = []
    with ThreadPoolExecutor(max(1, _preferred_n_jobs())) as pool:
        for k in range(store.n_shards):
            cell, n = store.cell(k), int(store.starts[k][-1])
            loaded = {name: store.load(k, name, mmap=True) for name in ["gene", "spot", METASPOT_LOCAL_COL, *store.columns]}
            writer, name = None, f"part-{k:05d}.parquet"
            ranges = [(a, min(a + WRITE_ROWS, n)) for a in range(0, n, WRITE_ROWS)]
            width = 2 * pool._max_workers
            for i in range(0, len(ranges), width):  # 分组提交，内存里最多留 width 批
                for t in pool.map(lambda ab: table(k, *ab, cell, loaded), ranges[i:i + width]):
                    if writer is None:
                        writer = pq.ParquetWriter(os.path.join(temporary, name), t.schema, compression="snappy")
                    writer.write_table(t)
            writer.close()
            parts.append({"file": name, "rows": n, "cells": int(len(store.starts[k]) - 1)})
    with open(os.path.join(temporary, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump({"schema_version": 1, "format": "partitioned_parquet", "partition_strategy": "sorted_cell_ranges",
                   "rows": sum(p["rows"] for p in parts), "n_parts": len(parts), "parts": parts}, handle, indent=2)
    open(os.path.join(temporary, "_SUCCESS"), "w").close()
    shutil.rmtree(directory, ignore_errors=True)
    os.replace(temporary, directory)


def _points(store: TranscriptStore, obs: pd.DataFrame, rows: Mapping[str, np.ndarray], columns) -> pd.DataFrame:
    """Transcript table with MetaSpot-level ``columns`` of ``obs`` for ``rows`` (cell and spot numbers over all shards)."""
    def category(codes, names):
        used, small = np.unique(codes, return_inverse=True)
        return pd.Categorical.from_codes(small, categories=names[used])

    out = {"cell_id": category(rows["cell"], store.cell_names), METASPOT_COL: category(rows["spot"], obs.index.to_numpy()),
           "feature_name": pd.Categorical.from_codes(store.gene_rank[rows["gene"]], categories=store.genes), "in_nucleus": rows["in_nucleus"]}
    out.update({a: rows[a] for a in store.axes})
    for name in columns:
        x = obs[name]
        out[name] = (pd.Categorical.from_codes(x.cat.codes.to_numpy()[rows["spot"]], categories=x.cat.categories)
                     if isinstance(x.dtype, pd.CategoricalDtype) else x.to_numpy()[rows["spot"]])
    return pd.DataFrame(out)


def _write_cell_tables(store: TranscriptStore, adata1: ad.AnnData, gold_data, out_dir: str) -> Dict[str, Optional[str]]:
    """cell_structure_features.parquet and gene_structure_composition.parquet from per-shard tables."""
    from .cell_features import LAYER_PREFIX, gene_structure_composition, structure_feature_table
    from .checkpoints import _atomic_dataframe_write
    from .pipeline import cell_feature_arguments

    arguments = cell_feature_arguments(adata1, store.genes, gold_data)
    columns = ["meta-domain", "subcellular_annotation"] + [c for c in adata1.obs.columns if c.startswith(LAYER_PREFIX)]
    tables, genes = [], []
    for k in range(store.n_shards):
        rows = {name: store.load(k, name) for name in ("gene", "spot", "in_nucleus", *store.axes)}
        rows["cell"], rows["spot"] = store.cell(k) + store.cell_bounds[k], rows["spot"] + store.spot_offset[k]
        points = _points(store, adata1.obs, rows, columns)
        if arguments is not None:
            tables.append(structure_feature_table(points, **arguments))
        genes.append(gene_structure_composition(points))
    written: Dict[str, Optional[str]] = {"cell_structure_features": None}
    if tables:
        written["cell_structure_features"] = os.path.join(out_dir, "cell_structure_features.parquet")
        _atomic_dataframe_write(pd.concat(tables, ignore_index=True), written["cell_structure_features"], file_format="parquet")
    composition = pd.concat(genes).groupby(["feature_name", "in_nucleus", "label"], as_index=False, sort=False).n_transcripts.sum()
    composition["fraction"] = composition.n_transcripts / composition.groupby(["feature_name", "in_nucleus"]).n_transcripts.transform("sum")
    written["gene_structure_composition"] = os.path.join(out_dir, "gene_structure_composition.parquet")
    _atomic_dataframe_write(composition, written["gene_structure_composition"], file_format="parquet")
    return written


def _write_figures(store: TranscriptStore, adata1: ad.AnnData, part: Mapping[str, Any], cell_features: Optional[str], gold_data, out_dir: str) -> None:
    from .pipeline import _reference_marker_sets
    from .run_figures import pick_example_cells, pick_lens_example_cell, write_run_figures

    depth = pd.Series(store.cell_sizes, index=store.cell_names)
    examples = pick_example_cells(depth.sort_values(ascending=False))
    lens_cell = pick_lens_example_cell(adata1.obs, adata1.uns["lens"].get("null_spots", ()))
    shown = pd.Index(store.cell_names).get_indexer(pd.unique(np.array(examples + [c for c in [lens_cell] if c is not None], dtype=object)))
    columns = [c for c in ("subcellular_annotation", "meta-domain") if c in adata1.obs.columns]
    points = _points(store, adata1.obs, store.sample(shown, ("spot", "in_nucleus", *store.axes)), columns)
    write_run_figures(out_dir, adata1, points, cell_features=pd.read_parquet(cell_features) if cell_features else None,
                      cell_bounds=part["cell_bounds"], nucleus_bounds=part["nucleus_bounds"], example_cells=examples,
                      markers=_reference_marker_sets(store.genes, gold_data))


# ---------------------------------------------------------------- 入口
def run_sharded(spatial_path: str, cell_path: str, nucleus_path: str, out_dir: str, *, config: Mapping[str, Any], fingerprint: str,
                gold_data=None, resume: bool = True, annotate: bool = True, keep_work: bool = True, compression: str = "lzf",
                progress_callback: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """All stages of the pipeline on a section processed in shards; returns what ``run_pipeline`` returns."""
    from .checkpoints import _intermediate_dir, _io_should_write_figures, _quarantine_stale_file, _sanitize_obs_for_h5ad
    from .config import resolve_annotation_configuration
    from .metadomain_discovery import discover_for_adata
    from .metadomains import lens_uns, record_metadomains
    from .outputs import _write_output_guide
    from .pipeline import _save_lens_training, add_domain_label, record_annotation_report
    from .provenance import atomic_write_json
    from .reference import _load_reference_scores
    from .scalable_execution import resolve_execution_plan

    say = progress_callback or (lambda _text: None)
    m1, m5 = config.get("module1", {}) or {}, config.get("module5", {}) or {}
    io_config = config.get("io", {}) or {}
    if not int(m5.get("lens_null_cells", 10000)):
        raise ValueError("MetaDomains need the gene-shuffled LENS null: set module5.lens_null_cells > 0")
    annotation_config = resolve_annotation_configuration(dict(config)) if annotate else {}
    if annotation_config.get("evidence_label_rule") == "lens_count":  # 先报错，不等前面几十小时跑完
        raise ValueError("annotation.evidence_label_rule: lens_count is not available in sharded runs")
    work = os.path.join(_intermediate_dir(out_dir), "sharded")
    steps = _Steps(work, fingerprint, resume)
    limit = int((config.get("execution", {}) or {}).get("shard_max_transcripts", DEFAULT_SHARD_TRANSCRIPTS))

    say("Sharded run · splitting the input")
    part = steps.run("partition", lambda: partition_input(
        spatial_path, cell_path, nucleus_path, work, max_transcripts=limit,
        use_input_nucleus_flags=bool(m1.get("use_input_nucleus_flags", False))))
    store = TranscriptStore(work, len(part["bounds"]) - 1)
    log.info("Sharded run | transcripts=%d | cells=%d | shards=%d", part["n_input"], len(part["cell_names"]), store.n_shards)

    say("Module 1 · Geometry Features")
    foreign = None
    if bool(m1.get("remove_foreign_transcripts", True)):
        foreign = steps.run("foreign", lambda: _foreign_table(work, part, out_dir, float(m1.get("foreign_max_relative_expression", 0.2))))
    shards = [steps.run(f"geometry-{k:05d}", lambda: _geometry_shard(store, k, part, foreign, m1)) for k in range(store.n_shards)]
    layout = steps.run("layout", lambda: _finish_store(store, part, shards, m1))
    for name in ("cell_names", "file_rank", "cell_bounds", "starts", "genes", "gene_rank", "axes"):
        setattr(store, name, layout[name])
    store.columns = [c for c in layout["columns"] if c != "feature_name"]
    del shards

    say("Module 2 · Composition Embeddings")
    composition = steps.run("composition", lambda: _composition_model(store, layout))
    say("Module 3 · MetaSpot Segmentation")
    spot_shards = [steps.run(f"metaspots-{k:05d}", lambda: _metaspot_shard(store, k, layout, composition, config.get("module3", {}) or {}))
                   for k in range(store.n_shards)]
    store.spot_offset = np.r_[0, np.cumsum([len(s["size"]) for s in spot_shards])]
    audit = pd.concat([s["audit"] for s in spot_shards])
    log.info("Module 3 audit: MetaSpots/cell median=%.1f, actual/requested median=%.3f, nucleus-mixed transcript fraction=%.6f",
             audit["actual_metaspots"].median(), audit["actual_to_requested_ratio"].median(),
             audit["mixed_transcripts"].sum() / max(1, audit["n_transcripts"].sum()))
    obs = pd.concat([s["obs"] for s in spot_shards])
    spots = {name: np.concatenate([s[name] for s in spot_shards]) for name in ("size", "inside", "centroid", "spot_cell")}
    spots.update(nuclear=spots["inside"] / spots["size"] > 0.5, gene_counts=layout["gene_counts"],
                 lens_genes=[s["lens_genes"] for s in spot_shards])
    del spot_shards
    adata1 = ad.AnnData(obs=obs, var=pd.DataFrame(index=store.genes.astype(str)))
    plan = resolve_execution_plan(config, n_metaspots=adata1.n_obs, n_transcripts=int(store.cell_sizes.sum())).to_dict()
    adata1.uns["execution_plan"] = plan
    atomic_write_json(os.path.join(_intermediate_dir(out_dir), "execution_plan.json"), {**plan, "shards": store.n_shards})

    say("Module 5 · LENS and MetaDomains")
    ge_path, token_path = os.path.join(work, "gene_embedding.npy"), os.path.join(work, "lens_tokens.bin")
    adata1.uns["gene_embedding"] = steps.run("gene_embedding", lambda: _gene_embedding(store, m5, ge_path))
    fitted = None
    if "lens" not in steps.state["done"]:
        tables = steps.run("lens_tokens", lambda: _lens_tokens(store, spots, m5, token_path))
        fitted = steps.run("lens", lambda: _fit_lens(tables, m5, token_path))
        del tables
    else:
        fitted = steps.run("lens", lambda: None)
    for name in (token_path, os.path.join(work, "lens_tokens.joblib")):
        if os.path.exists(name):
            os.unlink(name)
    adata1.obsm[LENS_REP], diag = fitted
    adata1.uns["lens"] = lens_uns(diag)
    _save_lens_training(adata1.uns["lens"], out_dir)
    adata1.obs["cell_id"] = pd.Categorical.from_codes(spots["spot_cell"], categories=store.cell_names)
    seed, q = int(m5.get("random_seed", 42)), float(m5.get("metadomain_q", 0.2))

    def find_domains():
        data = _axis_data(store, spots, np.zeros(0, np.int64))(seed=seed, smooth_transcripts=50.0)
        return discover_for_adata(adata1, None, q=q, seed=seed, data=data, gene_log_odds=_nuclear_log_odds(store))

    record_metadomains(adata1, *steps.run("metadomains", find_domains), seed, q)
    adata1.obs[METASPOT_COL] = adata1.obs_names.to_numpy()
    say("Module 6 · Aggregate Domains into Cluster Feature Table (adata2)")
    adata2 = _metadomain_table(store, adata1)

    annotation_columns: list = []
    if annotate:
        from .evidence_annotation import run_evidence_annotation

        say("Annotation (evidence)")
        null_cells = np.unique(spots["spot_cell"][np.asarray(adata1.uns["lens"]["null_spots"], np.int64)])
        table, report = run_evidence_annotation(
            None, _load_reference_scores(gold_data, annotation_config), annotation_config,
            {"ge": adata1.uns["gene_embedding"], "ge_block": np.load(ge_path, mmap_mode="r"), "lens": adata1.uns["lens"],
             "z": adata1.obsm[LENS_REP], "radial": adata1.obs["d_cell_norm_mean"].to_numpy(), "axis_data": _axis_data(store, spots, null_cells)},
            whole=_whole_section(store, spots, int(annotation_config.get("evidence_seed", 0))))
        table = table.drop(columns=METASPOT_COL)
        add_domain_label(table, pd.Series(adata1.obs["meta-domain"].astype(str).to_numpy()))
        annotation_columns = list(table.columns)
        _replace_obs_columns(adata1, {c: pd.Categorical(table[c]) if c in COMPACT_STRING_COLS else table[c].to_numpy() for c in table.columns})
        del table
        record_annotation_report(adata1, report, out_dir)

    say("Writing outputs")
    written: Dict[str, Any] = {name: os.path.join(out_dir, file) for name, file in (
        ("adata1", "adata1.h5ad"), ("adata2", "adata2.h5ad"), ("final_dataset", "final_data_dataset"))}
    written.update(final_parquet=None, final_csv=None, stale_final_parquet=_quarantine_stale_file(os.path.join(out_dir, "final_data.parquet")))
    _write_transcripts(store, adata1.obs, annotation_columns, written["final_dataset"])
    _write_adata1(store, _sanitize_obs_for_h5ad(adata1), written["adata1"], compression)
    _sanitize_obs_for_h5ad(adata2).write_h5ad(written["adata2"], compression=compression)
    if annotate and bool(io_config.get("cell_structure_features", False)):
        written.update(_write_cell_tables(store, adata1, gold_data, out_dir))
    if _io_should_write_figures():
        _write_figures(store, adata1, part, written.get("cell_structure_features"), gold_data, out_dir)
    counts = {"n_transcripts": int(store.cell_sizes.sum()), "n_cells": len(store.cell_names), "n_metaspots": adata1.n_obs,
              "n_metadomains": int(adata1.uns["module5_metadomain_clustering"]["n_metadomains"]) if adata2 is not None else None}
    written["output_guide"] = _write_output_guide(
        out_dir,
        counts=counts,
        label_rule=json.loads(adata1.uns["evidence_annotation"])["label_rule"] if annotate else None,
        primary_data_product=written["final_dataset"],
    )
    if not keep_work:
        shutil.rmtree(work)
    log.info("Pipeline finished successfully | transcripts=%s | cells=%s | metaspots=%s | metadomains=%s", *counts.values())
    return {**written, "counts": counts}

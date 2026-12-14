"""Transcripts of very large sections on disk, split into shards of whole cells.

A shard holds the transcripts of consecutive cells (cells sorted by ``cell_id + ":"``, so the MetaSpot names of the shards
put one after another are sorted as a whole). Every column is one ``.npy`` file; rows are ordered by cell and, inside a
cell, by input row (``source_row``), so any cell is a contiguous slice that is read without scanning the shard.

Cell numbers: ``cell`` = rank among the sorted cells; ``file_rank`` = order of first appearance in the input, which the
in-memory pipeline uses for its samples. Gene numbers index ``genes`` (order of first appearance in the input).
"""
from __future__ import annotations

import os
from typing import Any, Dict, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd

from .io import _is_parquet, _normalize_nucleus_flag, _table_columns, read_boundaries

READ_BATCH_ROWS = 16 * 2**20
MISSING_FLAG = -1  # overlaps_nucleus 缺失值在磁盘上的记法


def input_transcripts(path: str) -> Optional[int]:
    """Number of transcripts from the Parquet footer; None for CSV input."""
    if not _is_parquet(path):
        return None
    import pyarrow.parquet as pq

    return int(pq.ParquetFile(path).metadata.num_rows)


class _Codebook:
    """Integer codes of names, in order of first appearance over all batches."""

    def __init__(self):
        self.code: Dict[str, int] = {}

    def encode(self, local: np.ndarray, names: np.ndarray) -> np.ndarray:
        lookup = np.full(len(names), -1, np.int64)
        for i in pd.unique(local):
            lookup[i] = self.code.setdefault(names[i], len(self.code))
        return lookup[local]

    @property
    def names(self) -> np.ndarray:
        return np.array(list(self.code), dtype=object)


def _dictionary(column, what: str, strip: bool):
    """(code per row, names) of an Arrow column; text is handled once per distinct value."""
    import pyarrow as pa

    if not pa.types.is_dictionary(column.type):
        column = column.dictionary_encode()
    if column.null_count:
        raise ValueError(f"{what} contains {column.null_count} missing or empty values")
    names = column.dictionary.to_pandas().astype("string")
    if strip:
        names = names.str.strip()
    codes = column.indices.to_numpy(zero_copy_only=False)
    bad = (names.isna() | names.eq("")).to_numpy(bool)
    if bad.any() and bad[codes].any():
        raise ValueError(f"{what} contains {int(bad[codes].sum())} missing or empty values")
    return codes, names.to_numpy(object)


def _batches(path: str, columns: Sequence[str]) -> Iterator[Any]:
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).iter_batches(batch_size=READ_BATCH_ROWS, columns=list(columns))


def _flags(column) -> np.ndarray:
    return _normalize_nucleus_flag(column.to_pandas()).fillna(MISSING_FLAG).to_numpy(np.int8)


def shard_bounds(counts: np.ndarray, max_transcripts: int) -> np.ndarray:
    """Cell boundaries of shards with at most ``max_transcripts`` transcripts each (a larger cell is a shard of its own)."""
    bounds, total = [0], 0
    for i, n in enumerate(counts):
        if total and total + n > max_transcripts:
            bounds.append(i)
            total = 0
        total += int(n)
    return np.array(bounds + [len(counts)])


def partition_input(spatial_path: str, cell_path: str, nucleus_path: str, directory: str, *, max_transcripts: int,
                    use_input_nucleus_flags: bool) -> Dict[str, Any]:
    """Split the input into per-shard raw column files. Cells are kept as in ``pipeline.preprocess``: present in all three
    tables and, with ``use_input_nucleus_flags``, holding both flag values. Returns the description of the partition."""
    available = set(_table_columns(spatial_path))
    missing = {"cell_id", "x_location", "y_location", "feature_name"} - available
    if missing:
        raise ValueError(f"Missing columns in spatial file {spatial_path}: {sorted(missing)}")
    has_flag = "overlaps_nucleus" in available
    if use_input_nucleus_flags and not has_flag:
        raise ValueError("spatial input is missing overlaps_nucleus while module1.use_input_nucleus_flags=true")
    cell_bounds, nucleus_bounds = read_boundaries(cell_path), read_boundaries(nucleus_path)

    # 第一遍：每个细胞的转录本数
    book = _Codebook()
    counts, seen = np.zeros(0, np.int64), np.zeros((0, 2), bool)
    for batch in _batches(spatial_path, ["cell_id"] + (["overlaps_nucleus"] if use_input_nucleus_flags else [])):
        cell = book.encode(*_dictionary(batch.column("cell_id"), "cell_id", strip=True))
        n = len(book.code)
        grown = np.zeros(n, np.int64)
        grown[:len(counts)] = counts
        counts = grown + np.bincount(cell, minlength=n)
        if use_input_nucleus_flags:
            seen = np.vstack([seen, np.zeros((n - len(seen), 2), bool)])
            flag = _flags(batch.column("overlaps_nucleus"))
            seen[cell[flag >= 0], flag[flag >= 0]] = True
    names = book.names
    keep = pd.Index(names).isin(cell_bounds["cell_id"]) & pd.Index(names).isin(nucleus_bounds["cell_id"])
    if use_input_nucleus_flags:
        keep &= seen.all(axis=1)
    kept = np.flatnonzero(keep)
    if not len(kept):
        raise ValueError("no cell is present in the transcript, cell boundary and nucleus boundary tables")
    order = np.array(sorted(kept, key=lambda i: names[i] + ":"), np.int64)  # 排序后的细胞 -> 首次出现编号
    cell_of = np.full(len(names), -1, np.int64)
    cell_of[order] = np.arange(len(order))
    bounds = shard_bounds(counts[order], max_transcripts)
    shard_of = np.repeat(np.arange(len(bounds) - 1), np.diff(bounds))

    # 第二遍：按分片追加写出，保持输入行序
    positions = ["x_location", "y_location"] + (["z_location"] if "z_location" in available else [])
    columns = ["cell_id", "feature_name"] + positions + (["overlaps_nucleus"] if has_flag else [])
    files = {}
    genes, row = _Codebook(), 0
    try:
        for batch in _batches(spatial_path, columns):
            cell = cell_of[book.encode(*_dictionary(batch.column("cell_id"), "cell_id", strip=True))]
            use = np.flatnonzero(cell >= 0)
            local, gene_names = _dictionary(batch.column("feature_name"), "feature_name", strip=False)
            values = {"cell": cell[use].astype(np.int32), "gene": genes.encode(local[use], gene_names).astype(np.int32),
                      "source_row": row + use}
            for name in positions:
                x = pd.to_numeric(batch.column(name).to_pandas(), errors="raise").to_numpy(np.float32)[use]
                if name != "z_location" and not np.isfinite(x).all():
                    raise ValueError(f"{name} contains missing or infinite values")
                values[name] = x
            if has_flag:
                values["overlaps_nucleus"] = _flags(batch.column("overlaps_nucleus"))[use]
            row += batch.num_rows
            shard = shard_of[values["cell"]]
            by_shard = np.argsort(shard, kind="stable")
            cut = np.searchsorted(shard[by_shard], np.arange(len(bounds)))
            for name, x in values.items():
                x = x[by_shard]
                for k in np.flatnonzero(np.diff(cut)):
                    if (k, name) not in files:
                        os.makedirs(raw_directory(directory, k), exist_ok=True)
                        files[k, name] = open(os.path.join(raw_directory(directory, k), name), "wb")
                    x[cut[k]:cut[k + 1]].tofile(files[k, name])
    finally:
        for handle in files.values():
            handle.close()
    cell_names = names[order]
    common = pd.Index(cell_names)
    return {"cell_names": cell_names, "first_seen": order, "bounds": bounds, "genes": genes.names, "n_input": row,
            "raw_dtypes": {name: x.dtype for name, x in values.items()},
            "cell_bounds": cell_bounds[cell_bounds["cell_id"].isin(common)].reset_index(drop=True),
            "nucleus_bounds": nucleus_bounds[nucleus_bounds["cell_id"].isin(common)].reset_index(drop=True)}


def raw_directory(directory: str, shard: int) -> str:
    return os.path.join(directory, f"raw-{shard:05d}")


def read_raw(directory: str, shard: int, dtypes: Dict[str, Any], columns: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
    return {name: np.fromfile(os.path.join(raw_directory(directory, shard), name), dtype=dtypes[name]) for name in (columns or dtypes)}


class TranscriptStore:
    """Columns of all shards after Module 1. ``cell_names`` etc. cover the cells that still have transcripts."""

    def __init__(self, directory: str, n_shards: int):
        self.directory, self.n_shards = directory, n_shards
        self.cell_names = self.file_rank = self.cell_bounds = self.genes = self.gene_rank = None
        self.starts: List[np.ndarray] = []  # 每个分片内各细胞的起始行（末尾多一个总行数）
        self.spot_offset = None             # 各分片第一个 MetaSpot 的全局编号
        self.columns: List[str] = []        # 转录本表的列（按写出顺序）
        self.axes: List[str] = []           # 邻居搜索用的坐标列

    def path(self, shard: int, name: str) -> str:
        return os.path.join(self.directory, f"shard-{shard:05d}", name)

    def save(self, shard: int, name: str, values: np.ndarray) -> None:
        os.makedirs(os.path.dirname(self.path(shard, name)), exist_ok=True)
        np.save(self.path(shard, name + ".npy"), values)

    def load(self, shard: int, name: str, mmap: bool = False) -> np.ndarray:
        return np.load(self.path(shard, name + ".npy"), mmap_mode="r" if mmap else None)

    def cell(self, shard: int) -> np.ndarray:
        """Cell number (within the shard) of every transcript."""
        return np.repeat(np.arange(len(self.starts[shard]) - 1), np.diff(self.starts[shard]))

    def xyz(self, shard: int) -> np.ndarray:
        return np.column_stack([self.load(shard, a) for a in self.axes]).astype(np.float64)

    @property
    def cell_sizes(self) -> np.ndarray:
        return np.concatenate([np.diff(s) for s in self.starts])

    def sample(self, cells: np.ndarray, columns: Sequence[str] = (), file_order: bool = True) -> Dict[str, np.ndarray]:
        """Transcripts of ``cells``: cell, gene and ``columns``; ``spot`` is the number over all shards. Rows follow the
        input when ``file_order``, else cell by cell."""
        cells = np.unique(cells)
        parts: List[Dict[str, np.ndarray]] = []
        for k in range(self.n_shards):
            inside = cells[(cells >= self.cell_bounds[k]) & (cells < self.cell_bounds[k + 1])]
            if not len(inside):
                continue
            a, b = self.starts[k][inside - self.cell_bounds[k]], self.starts[k][inside - self.cell_bounds[k] + 1]
            part = {"cell": np.repeat(inside, b - a)}
            for name in ("gene", *columns, *(("source_row",) if file_order else ())):
                x = self.load(k, name, mmap=True)
                part[name] = np.concatenate([x[i:j] for i, j in zip(a, b)])
            if "spot" in part:
                part["spot"] = part["spot"] + self.spot_offset[k]
            parts.append(part)
        out = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
        if file_order:
            order = np.argsort(out.pop("source_row"), kind="stable")
            out = {name: x[order] for name, x in out.items()}
        return out

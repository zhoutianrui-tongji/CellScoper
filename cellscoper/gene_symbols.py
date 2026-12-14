"""Match panel gene names to the reference genes, which carry current HGNC symbols.

A panel may name a gene by a previous symbol or an alias (NCL for NUCLEOLIN, TMEM173 for STING1). ``hgnc_symbol_map.tsv``
lists every such name that can stand for a reference gene, with all the approved symbols it can stand for (written by
``scripts/update_reference_symbols.py``). A panel name is read as an approved symbol when exactly one of its candidates is
not itself on the panel: COX1 means MT-CO1 on a panel that also measures PTGS1.

Mitochondrially encoded genes are never matched this way. Panels that measure them under MT- names get them through
``evidence_annotation.add_mito_encoded_markers``; panels with only one or two (CosMx COX1, COX2) keep them out of the
reference, because these transcripts are among the most abundant on the panel and would decide a structure's amount.
"""
from functools import lru_cache
from typing import Dict, Iterable, List, Mapping

import pandas as pd

from .resource_paths import bundled_resource_path

SYMBOL_MAP_FILE = "hgnc_symbol_map.tsv"


@lru_cache(maxsize=1)
def _candidates() -> Dict[str, frozenset]:
    """Upper-case previous symbol or alias -> the approved symbols it can stand for."""
    table = pd.read_csv(bundled_resource_path(SYMBOL_MAP_FILE), sep="\t", comment="#", dtype=str)
    return {name: frozenset(group) for name, group in table.symbol.str.upper().groupby(table.name.str.upper())}


def reference_to_panel(panel_genes: Iterable[str]) -> Dict[str, str]:
    """Reference symbol -> panel name, for the panel names that are a previous symbol or alias of a reference gene.
    Names are upper case. A symbol reached from two panel names is left out."""
    panel = {str(g).upper() for g in panel_genes}
    table = _candidates()
    found: Dict[str, List[str]] = {}
    for name in panel:
        targets = table.get(name, frozenset()) - panel
        if len(targets) == 1:
            symbol = next(iter(targets))
            if not symbol.startswith("MT-"):
                found.setdefault(symbol, []).append(name)
    return {symbol: names[0] for symbol, names in found.items() if len(names) == 1}


def markers_on_panel(marker_sets: Mapping[str, Iterable[str]], panel_genes: Iterable[str],
                     exclude: Iterable[str] = ()) -> Dict[str, List[str]]:
    """Marker sets renamed to the panel's names; genes in ``exclude`` (upper case, either name) are dropped."""
    rename = reference_to_panel(panel_genes)
    excluded = {str(g).upper() for g in exclude}
    return {structure: sorted({rename.get(g, g) for g in genes if g not in excluded} - excluded)
            for structure, genes in marker_sets.items()}


def evidence_on_panel(evidence: pd.DataFrame, panel_genes: Iterable[str], exclude: Iterable[str] = ()) -> pd.DataFrame:
    """Evidence table (column ``gene``, upper case) renamed to the panel's names; genes in ``exclude`` are dropped."""
    rename = reference_to_panel(panel_genes)
    excluded = {str(g).upper() for g in exclude}
    genes = evidence.gene.map(lambda g: rename.get(g, g))
    keep = ~(genes.isin(excluded) | evidence.gene.isin(excluded))
    renamed = evidence.assign(gene=genes).loc[keep]
    return renamed.drop_duplicates(["structure", "study", "gene"]).reset_index(drop=True)


__all__ = ["SYMBOL_MAP_FILE", "evidence_on_panel", "markers_on_panel", "reference_to_panel"]

"""Rename the genes of the bundled evidence table to current HGNC symbols and write the symbol table used to match panels that
still carry older names.

Usage: python scripts/update_reference_symbols.py <hgnc_complete_set.txt> <download date, YYYY-MM-DD>
(hgnc_complete_set.txt: the HGNC complete set, https://www.genenames.org/download/archive/)

Rules:
- An approved symbol stays. Otherwise a previous symbol, then an alias, is replaced by its approved symbol when it names
  exactly one gene; names of several genes (for example MUM1) stay as they are and match nothing.
- An antisense, intronic, overlapping or divergent transcript (-AS1, -IT1, -OT1, -DT) is a different RNA from its host
  gene and is never renamed to it.
- MERFISH blank probes (BLANK-0001 ...) are dropped.
The evidence table keeps the published name in ``source_gene``; reruns start from that column, so the file can be
updated with a newer HGNC release.

``src/hgnc_symbol_map.tsv`` lists, for every previous symbol or alias that is not itself an approved symbol and names at
least one evidence-table gene, each approved symbol it can stand for (see ``cellscoper.gene_symbols``).
"""
import os
import re
import sys
from collections import defaultdict

import pandas as pd

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
LOCUS_RNA = re.compile(r"-(AS|IT|OT|DT)\d*$")
BLANK_PROBE = re.compile(r"^BLANK-\d+$")
# Values pandas reads as missing (the runtime readers do too); "NA" would otherwise become XK.
MISSING = {"", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA",
           "NULL", "NaN", "None", "n/a", "nan", "null"}


def read_table(path):
    """The table as strings, and its line ending and whether it ends with one (both kept on writing)."""
    with open(path, "rb") as handle:
        raw = handle.read()
    newline = "\r\n" if b"\r\n" in raw[:10000] else "\n"
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False), (newline, raw.endswith(b"\n"))


def write_table(table, path, layout):
    newline, final = layout
    text = table.to_csv(sep="\t", index=False, lineterminator=newline)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text if final else text[: -len(newline)])


def hgnc_tables(path):
    """Approved symbols and, per previous symbol and per alias, the approved symbols it names (all upper case)."""
    h = pd.read_csv(path, sep="\t", dtype=str, usecols=["symbol", "status", "alias_symbol", "prev_symbol"])
    h = h[h.status == "Approved"]
    prev, alias = defaultdict(set), defaultdict(set)
    for symbol, aliases, previous in zip(h.symbol.str.upper(), h.alias_symbol.fillna(""), h.prev_symbol.fillna("")):
        for table, names in ((alias, aliases), (prev, previous)):
            for name in filter(None, names.upper().split("|")):
                table[name].add(symbol)
    return set(h.symbol.str.upper()), prev, alias


def candidates(name, approved, prev, alias):
    """Approved symbols ``name`` can stand for: previous symbols before aliases, locus transcripts never to their host."""
    if name in approved:
        return {name}
    targets = prev.get(name) or alias.get(name) or set()
    if LOCUS_RNA.search(name):
        targets = {t for t in targets if LOCUS_RNA.search(t)}
    return targets


def current_symbol(name, tables, spelling):
    """The approved symbol in HGNC spelling (C1orf198), or ``name`` unchanged when it is approved or cannot be resolved."""
    if name.strip() in MISSING:
        return name
    upper = name.strip().upper()
    targets = candidates(upper, *tables)
    if len(targets) != 1 or upper in targets:
        return name
    return spelling[next(iter(targets))]


def rename_with_source(path, column, tables, spelling):
    """Rename ``column`` from the published names (``source_gene``), drop blank probes; returns (renamed, dropped)."""
    t, layout = read_table(path)
    if "source_gene" not in t.columns:
        t["source_gene"] = t[column]
    blank = t.source_gene.str.upper().str.match(BLANK_PROBE)
    t = t[~blank]
    t[column] = [current_symbol(g, tables, spelling) for g in t.source_gene]
    write_table(t, path, layout)
    return int((t[column].str.upper() != t.source_gene.str.upper()).sum()), int(blank.sum())


def write_symbol_map(path, tables, reference_genes, date):
    approved, prev, alias = tables
    rows = []
    for name in sorted((set(prev) | set(alias)) - approved):
        targets = candidates(name, *tables)
        if targets & reference_genes:
            rows += [(name, t) for t in sorted(targets)]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"# HGNC previous symbols and aliases naming a bundled reference gene; HGNC complete set {date}\n")
        pd.DataFrame(rows, columns=["name", "symbol"]).to_csv(handle, sep="\t", index=False)
    return len(rows)


def main(hgnc_path, date):
    tables = hgnc_tables(hgnc_path)
    symbols = pd.read_csv(hgnc_path, sep="\t", dtype=str, usecols=["symbol"]).symbol
    spelling = dict(zip(symbols.str.upper(), symbols))
    p = lambda name: os.path.join(SRC, name)
    print("evidence table renamed/dropped:", rename_with_source(p("rna_localization_evidence.tsv"), "gene", tables, spelling))
    genes = set(pd.read_csv(p("rna_localization_evidence.tsv"), sep="\t", dtype=str, usecols=["gene"]).gene.dropna().str.upper())
    print("symbol map rows:", write_symbol_map(p("hgnc_symbol_map.tsv"), tables, genes, date))


if __name__ == "__main__":
    main(*sys.argv[1:3])

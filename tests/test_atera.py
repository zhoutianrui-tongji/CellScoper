from pathlib import Path
from unittest import TestCase

import pandas as pd


class AteraTests(TestCase):
    def test_three_tables_describe_the_same_cells(self):
        source = Path(__file__).resolve().parents[1] / "examples" / "atera"
        rna = pd.read_parquet(source / "spatial_transcripts.parquet", columns=["cell_id"])
        self.assertEqual(len(rna), 2_839_925)
        ids = set(rna.cell_id)
        self.assertEqual(len(ids), 1000)
        for table in ["cell_boundaries", "nucleus_boundaries"]:
            vertices = pd.read_parquet(source / f"{table}.parquet")
            self.assertEqual(set(vertices.cell_id), ids)
            self.assertGreaterEqual(vertices.groupby("cell_id").size().min(), 3)

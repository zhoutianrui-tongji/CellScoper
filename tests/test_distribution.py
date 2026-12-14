from importlib.metadata import distribution
from pathlib import Path
from unittest import TestCase

import cellscoper


class DistributionTests(TestCase):
    def test_release_metadata_and_bundled_resources(self):
        package = distribution("CellScoper")
        self.assertEqual(package.version, cellscoper.__version__)
        self.assertIn("Documentation, https://zhoutianrui-tongji.github.io/CellScoper/",
                      package.metadata.get_all("Project-URL", []))
        root = Path(__file__).resolve().parents[1]
        expected = [root / "config/params.yaml", *(root / "src").glob("*")]
        for source in expected:
            with self.subTest(source=source.name):
                installed = Path(cellscoper.__file__).parent / "data" / source.name
                self.assertEqual(installed.read_bytes(), source.read_bytes())

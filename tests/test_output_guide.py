from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from cellscoper.outputs import _write_output_guide


class OutputGuideTests(TestCase):
    def test_annotation_section_follows_annotation_switch(self):
        for annotation_enabled in (True, False):
            with self.subTest(annotation_enabled=annotation_enabled), TemporaryDirectory() as directory:
                path = _write_output_guide(
                    directory, counts={"n_metadomains": 0}, annotation_enabled=annotation_enabled
                )
                guide = Path(path).read_text()
                self.assertIn("0 MetaDomains", guide)
                self.assertIn("background", guide)
                self.assertEqual("Subcellular annotation" in guide, annotation_enabled)
                self.assertNotIn("lens_count", guide)

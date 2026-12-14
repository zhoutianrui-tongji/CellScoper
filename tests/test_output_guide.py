from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from cellscoper.outputs import _write_output_guide


class OutputGuideTests(TestCase):
    def test_rule_specific_guidance(self):
        for rule, description in [
            ("evidence_table", "evidence_layer_amount"),
            ("lens_count", "Otsu"),
            ("axis", "evidence_axis_q"),
            (None, None),
        ]:
            with self.subTest(rule=rule), TemporaryDirectory() as directory:
                path = _write_output_guide(
                    directory, counts={"n_metadomains": 0}, label_rule=rule
                )
                guide = Path(path).read_text()
                self.assertIn("0 MetaDomains", guide)
                self.assertIn("background", guide)
                if rule is None:
                    self.assertNotIn("Subcellular annotation", guide)
                else:
                    self.assertIn(description, guide)
                    self.assertIn(rule, guide)
                if rule == "lens_count":
                    self.assertNotIn("evidence_axis_q", guide)
                    self.assertNotIn("relaxed", guide)

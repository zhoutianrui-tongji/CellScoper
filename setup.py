from setuptools import setup
from setuptools.command.build_py import build_py as _build_py
import pathlib

here = pathlib.Path(__file__).parent.resolve()
_BUNDLED_FILES = (
	(here / "config" / "params.yaml", "params.yaml"),
	(here / "src" / "2019_CELL_APEXSeq.tsv", "2019_CELL_APEXSeq.tsv"),
	(here / "src" / "RNALocateV3.txt", "RNALocateV3.txt"),
	(here / "src" / "extra_reference_markers.tsv", "extra_reference_markers.tsv"),
	(here / "src" / "rna_localization_evidence.tsv", "rna_localization_evidence.tsv"),
	(here / "src" / "hgnc_symbol_map.tsv", "hgnc_symbol_map.tsv"),
)


class build_py(_build_py):
	"""Copy runtime resources into the importable package in built wheels."""

	def run(self):
		super().run()
		target = pathlib.Path(self.build_lib) / "cellscoper" / "data"
		target.mkdir(parents=True, exist_ok=True)
		for source, name in _BUNDLED_FILES:
			self.copy_file(str(source), str(target / name))

	def get_outputs(self, include_bytecode=1):
		outputs = list(super().get_outputs(include_bytecode=include_bytecode))
		target = pathlib.Path(self.build_lib) / "cellscoper" / "data"
		outputs.extend(str(target / name) for _, name in _BUNDLED_FILES)
		return outputs


setup(cmdclass={"build_py": build_py})

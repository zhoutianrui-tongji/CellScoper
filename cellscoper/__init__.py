__version__ = "1.3.1"

__all__ = [
    "run_pipeline",
    "read_structures",
    "plot_cell",
    "__version__",
]


def __getattr__(name):
    """Import the result helpers on first use, so that ``import cellscoper`` stays light."""
    if name in ("read_structures", "plot_cell"):
        from . import results

        return getattr(results, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def run_pipeline(*args, **kwargs):
    """Lazily import the heavy pipeline for library callers."""
    from .pipeline import run_pipeline as _run_pipeline

    return _run_pipeline(*args, **kwargs)

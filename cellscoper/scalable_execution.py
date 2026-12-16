"""Resolve an explicit, provenance-friendly execution plan by realized scale.

The profile (``exact`` up to ``execution.exact_max_metaspots`` MetaSpots, ``sampled`` up to
``execution.sampled_max_metaspots``, ``streaming`` above) is recorded with the run; an explicit ``exact`` above its
limit stops the run.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping


@dataclass(frozen=True)
class ExecutionPlan:
    schema_version: int
    requested_profile: str
    effective_profile: str
    n_metaspots: int
    n_transcripts: int
    exact_max_metaspots: int
    sampled_max_metaspots: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_PROFILES = ("auto", "exact", "sampled", "streaming")


def resolve_execution_plan(
    config: Mapping[str, Any],
    *,
    n_metaspots: int,
    n_transcripts: int = 0,
) -> ExecutionPlan:
    """Resolve the exact / sampled / streaming profile from the realized MetaSpot count."""
    if n_metaspots < 1:
        raise ValueError("Execution planning requires at least one MetaSpot")
    options = dict(config or {}).get("execution", {}) or {}
    if not isinstance(options, Mapping):
        raise ValueError("execution must be a mapping")
    requested = str(options.get("profile", "auto")).strip().lower()
    if requested not in _PROFILES:
        raise ValueError("execution.profile must be one of {'auto','exact','sampled','streaming'}")
    exact_max = int(options.get("exact_max_metaspots", 200_000))
    sampled_max = int(options.get("sampled_max_metaspots", 2_000_000))
    if exact_max < 1 or sampled_max < exact_max:
        raise ValueError(
            "execution thresholds must satisfy 1 <= exact_max_metaspots <= "
            "sampled_max_metaspots"
        )
    if requested == "auto":
        if n_metaspots <= exact_max:
            effective = "exact"
        elif n_metaspots <= sampled_max:
            effective = "sampled"
        else:
            effective = "streaming"
    else:
        effective = requested
    if effective == "exact" and n_metaspots > exact_max:
        raise ValueError(
            f"execution.profile='exact' received {n_metaspots:,} MetaSpots, "
            f"above execution.exact_max_metaspots={exact_max:,}"
        )
    return ExecutionPlan(
        schema_version=3,
        requested_profile=requested,
        effective_profile=effective,
        n_metaspots=int(n_metaspots),
        n_transcripts=int(n_transcripts),
        exact_max_metaspots=exact_max,
        sampled_max_metaspots=sampled_max,
    )

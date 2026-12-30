from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


def _clip01(value: Any) -> float:
    try:
        v = float(value)
    except Exception:
        return 0.0
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


@dataclass(frozen=True)
class RootnessFeatures:
    global_score: float = 0.0
    channel_score: float = 0.0
    channel_rank_score: float = 0.0
    local_change: float = 0.0
    ownership: float = 0.0
    locality: float = 0.0
    persistence: float = 0.0
    instance_owned_score: float = 0.0
    sibling_contrast: float = 0.0
    symptomness: float = 0.0
    causal_source_score: float = 0.0
    outgoing_propagation: float = 0.0
    incoming_symptomness: float = 0.0

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "RootnessFeatures":
        return cls(
            global_score=_clip01(values.get("global_score", 0.0)),
            channel_score=_clip01(values.get("channel_score", 0.0)),
            channel_rank_score=_clip01(values.get("channel_rank_score", 0.0)),
            local_change=_clip01(values.get("local_change", 0.0)),
            ownership=_clip01(values.get("ownership", 0.0)),
            locality=_clip01(values.get("locality", 0.0)),
            persistence=_clip01(values.get("persistence", 0.0)),
            instance_owned_score=_clip01(values.get("instance_owned_score", 0.0)),
            sibling_contrast=_clip01(values.get("sibling_contrast", 0.0)),
            symptomness=_clip01(values.get("symptomness", 0.0)),
            causal_source_score=_clip01(values.get("causal_source_score", 0.0)),
            outgoing_propagation=_clip01(values.get("outgoing_propagation", 0.0)),
            incoming_symptomness=_clip01(values.get("incoming_symptomness", 0.0)),
        )


class RootnessRanker:
    """Telemetry-only rootness scoring shared by dataset adapters.

    The ranker intentionally uses bounded, interpretable feature groups rather
    than dataset-specific constants.  Dataset adapters provide schema-level
    ownership and canonicalization; this class combines evidence uniformly.
    """

    def score(self, features: RootnessFeatures) -> float:
        f = features
        structural = (
            0.34 * f.global_score
            + 0.28 * f.channel_score
            + 0.08 * f.channel_rank_score
        )
        local = (
            0.14 * f.local_change
            + 0.08 * f.ownership
            + 0.05 * f.locality
            + 0.03 * f.persistence
            + 0.05 * f.instance_owned_score
            + 0.03 * f.sibling_contrast
        )
        propagation = (
            0.16 * f.causal_source_score
            + 0.12 * f.outgoing_propagation
        )
        score = structural + local + propagation
        local_support = max(f.ownership, f.locality, 0.5 * f.local_change)
        effective_incoming = f.incoming_symptomness * max(0.0, 1.0 - local_support)
        symptom = max(f.symptomness, effective_incoming)
        if symptom > 0.0:
            score *= max(0.45, 1.0 - 0.45 * symptom)
        return max(0.0, float(score))

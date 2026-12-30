from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List


@dataclass
class CandidateHypothesis:
    component: str
    reason: str
    datetime: str = ""
    evidence: List[str] = field(default_factory=list)
    score: float = 0.0
    source: str = "llm"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

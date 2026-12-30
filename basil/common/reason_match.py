"""Reason <-> metric matching with the per-system mapping in configs/reason_mapping/.

The mapping lists, for every failure reason of a system, the metrics whose abnormal values reflect that mechanism.
It was written once per system by an LLM from metric names and value profiles only (basil.index.reason_mapping);
no incident labels are involved.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Dict, Optional

MAPPING_DIR = os.path.join("configs", "reason_mapping")


@lru_cache(maxsize=None)
def reason_mapping(dataset: str) -> Optional[Dict[str, set]]:
    path = os.path.join(MAPPING_DIR, str(dataset or "").replace("/", "_") + ".json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return {r: set(v.get("metrics") or []) for r, v in dict(data.get("mapping") or {}).items()}


def mapped_match(metric_name: str, reason: str, dataset: str) -> Optional[bool]:
    """True/False when the mapping covers (dataset, reason); None -> the caller falls back to keyword tokens."""
    mapping = reason_mapping(dataset)
    if mapping is not None and str(reason or "") in mapping:
        return str(metric_name or "") in mapping[str(reason)]
    return None

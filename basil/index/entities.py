"""Entity type of a telemetry ID (host, pod, mesh endpoint, or the name prefix such as `redis`)."""
from __future__ import annotations

import re


def entity_type(raw: str, ds: str) -> str:
    if ds.startswith("Market"):
        if re.fullmatch(r"node-\d+", raw): return "node"
        if re.fullmatch(r"node-\d+\..+", raw): return "pod"
        if re.search(r"\.(source|destination)\.", raw): return "mesh"
        return "other"
    m = re.match(r"([A-Za-z]+)", raw)
    return (m.group(1).lower() if m else "other")

from __future__ import annotations

import os



def resolve_date_dir(dataset: str, date_dir: str) -> str:
    base = os.path.join("dataset", str(dataset), "telemetry")
    raw = str(date_dir or "").strip()
    if not raw:
        return raw
    candidates = [raw]
    if "-" in raw:
        candidates.append(raw.replace("-", "_"))
    if "_" in raw:
        candidates.append(raw.replace("_", "-"))
    for cand in candidates:
        if os.path.isdir(os.path.join(base, cand)):
            return cand
    return raw

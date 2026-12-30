"""Index query settings of the screening stage: shared defaults < configs/datasets/<dataset>.yaml < adapter overrides."""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

from basil.common.config import load_dataset_config
from basil.common.tasks import task_need_flags

DEFAULTS: Dict[str, Any] = {
    "top_k": 12,
    "bucket_size_s": 300,
    "block_size": 32,
    "max_lag_s": 900,
    "severity_floor": 0.0,
    "w_local": 1.0,
    "w_causal": 0.45,
    "w_reason": 0.25,
    "approximate_epsilon": 0.0,
    "max_trace_rows": None,
    "persist_memory": True,
    "memory_cache_dir": "cache/screening",
    "similarity_ts_weight": 0.45,
    "similarity_topology_weight": 0.30,
    "similarity_pattern_weight": 0.25,
    "history_decay_lambda": 0.03,
    "historical_top_k": 5,
    "min_evidence_threshold": 2,
    "rerank_top_n": 20,
    "candidate_reason_top_r": 3,
    "time_tolerance_s": 300,
}


def infer_basil_task_type(*, required_fields: Optional[Iterable[str]] = None, task_id: Optional[int] = None) -> str:
    fields = {str(x).lower() for x in (required_fields or []) if str(x).strip()}
    if not fields and task_id is not None:
        tid = int(task_id)
        if tid == 1:
            fields = {"time"}
        elif tid == 2:
            fields = {"reason"}
        elif tid == 3:
            fields = {"component"}
        elif tid == 4:
            fields = {"time", "reason"}
        elif tid == 5:
            fields = {"component", "time"}
        elif tid == 6:
            fields = {"component", "reason"}
        elif tid == 7:
            fields = {"component", "reason", "time"}

    if fields == {"time"}:
        return "TIME_ONLY"
    if fields == {"reason"}:
        return "REASON_ONLY"
    if fields == {"component"}:
        return "COMPONENT_ONLY"
    if fields == {"reason", "time"}:
        return "REASON_TIME"
    if fields == {"component", "time"}:
        return "COMPONENT_TIME"
    if fields == {"component", "reason"}:
        return "COMPONENT_REASON"
    if fields == {"component", "reason", "time"}:
        return "COMPONENT_REASON_TIME"
    return "COMPONENT_REASON_TIME"


def screening_query_config(dataset: str, *, task_id: int, adapter: Any) -> Dict[str, Any]:
    out = dict(DEFAULTS)
    out["task_type"] = infer_basil_task_type(task_id=task_id)
    index_cfg = load_dataset_config(dataset).get("index") or {}
    cache_cfg, build_cfg, query_cfg = (index_cfg.get(k) or {} for k in ("cache", "build", "query"))
    if "enabled" in cache_cfg:
        out["persist_memory"] = bool(cache_cfg["enabled"])
    if cache_cfg.get("dir"):
        out["memory_cache_dir"] = str(cache_cfg["dir"])
    if "bucket_size_seconds" in build_cfg:
        out["bucket_size_s"] = int(build_cfg["bucket_size_seconds"] or out["bucket_size_s"])
    if "severity_floor" in build_cfg:
        out["severity_floor"] = float(build_cfg["severity_floor"] or 0.0)
    if "time_tolerance_seconds" in query_cfg:
        out["time_tolerance_s"] = int(query_cfg["time_tolerance_seconds"] or out["time_tolerance_s"])
    need_time, need_comp, need_reason = task_need_flags(task_id)
    out.update(adapter.basil_query_config_overrides(task_id=task_id, need_time=need_time, need_comp=need_comp,
                                                    need_reason=need_reason, component_level=""))
    return out

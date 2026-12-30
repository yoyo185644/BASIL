from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from basil.screening.component_candidates import _normalize_metric_file, parse_time_window_generic
from basil.common.io import resolve_date_dir
from basil.common.reason_match import mapped_match


@dataclass(frozen=True)
class TimeEvidence:
    datetime: str
    source: str
    metric_at_this_time: List[Dict[str, Any]] = field(default_factory=list)
    trace_at_this_time: Dict[str, Any] = field(default_factory=dict)
    metric_1min_before: List[Dict[str, Any]] = field(default_factory=list)
    metric_1min_after: List[Dict[str, Any]] = field(default_factory=list)
    evidence_for: List[str] = field(default_factory=list)
    evidence_against: List[str] = field(default_factory=list)
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


@lru_cache(maxsize=64)
def _metric_long_cached(dataset: str, date_dir: str) -> pd.DataFrame:
    metric_dir = os.path.join("dataset", dataset, "telemetry", date_dir, "metric")
    if not os.path.isdir(metric_dir):
        return pd.DataFrame(columns=["ts_s", "component", "metric", "value"])
    frames = []
    for name in os.listdir(metric_dir):
        if not name.endswith(".csv"):
            continue
        p = os.path.join(metric_dir, name)
        try:
            long = _normalize_metric_file(p)
        except Exception:
            continue
        if not long.empty:
            frames.append(long)
    if not frames:
        return pd.DataFrame(columns=["ts_s", "component", "metric", "value"])
    out = pd.concat(frames, ignore_index=True)
    out["ts_s"] = pd.to_numeric(out["ts_s"], errors="coerce")
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out = out.dropna(subset=["ts_s", "component", "metric", "value"])
    out["ts_s"] = out["ts_s"].astype("int64")
    out["component"] = out["component"].astype(str)
    out["metric"] = out["metric"].astype(str)
    return out[["ts_s", "component", "metric", "value"]]


# ---------------------------------------------------------------------------
# Row-index cache.  The day-level frames (metric_long, trace_minute_p95, p95
# maps) are lru-cached singletons with tens of millions of rows on Market.
# Filtering them with `df["component"] == x` scans every row with a Python
# string comparison, once per candidate per helper -- minutes per candidate.
# Build a component -> row-position index and a time-sorted order once per
# frame and slice by position instead.  `_rows` returns exactly the rows (in
# the same order) that the equivalent boolean mask would.
# ---------------------------------------------------------------------------
_ROW_INDEX_CACHE: Dict[int, Tuple[pd.DataFrame, str, Dict[str, np.ndarray], np.ndarray, np.ndarray]] = {}
_INDEX_CACHE_MAX = 16


def _row_index(df: pd.DataFrame):
    key = id(df)
    ent = _ROW_INDEX_CACHE.get(key)
    if ent is not None and ent[0] is df:
        return ent
    ts_col = "ts_s" if "ts_s" in df.columns else ("minute" if "minute" in df.columns else "")
    comp_pos: Dict[str, np.ndarray] = {}
    if len(df) and "component" in df.columns:
        comp_pos = {str(k): np.asarray(v, dtype=np.int64) for k, v in df.groupby("component", sort=False).indices.items()}
    if len(df) and ts_col:
        ts = df[ts_col].to_numpy()
        order = np.argsort(ts, kind="stable")
        ts_sorted = ts[order]
    else:
        order = np.array([], dtype=np.int64)
        ts_sorted = np.array([])
    if len(_ROW_INDEX_CACHE) >= _INDEX_CACHE_MAX:
        _ROW_INDEX_CACHE.pop(next(iter(_ROW_INDEX_CACHE)))
    ent = (df, ts_col, comp_pos, order, ts_sorted)
    _ROW_INDEX_CACHE[key] = ent
    return ent


def _rows(df: pd.DataFrame, component: Optional[str] = None, start: Optional[int] = None, end: Optional[int] = None) -> pd.DataFrame:
    """Rows with component == `component` (if given) and start <= ts <= end (inclusive)."""
    if df.empty:
        return df
    _df, ts_col, comp_pos, order, ts_sorted = _row_index(df)
    pos: Optional[np.ndarray] = None
    if component is not None:
        pos = comp_pos.get(str(component))
        if pos is None:
            return df.iloc[0:0]
    if (start is not None or end is not None) and ts_col:
        lo_v = -np.inf if start is None else int(start)
        hi_v = np.inf if end is None else int(end)
        if pos is not None:
            ts = df[ts_col].to_numpy()[pos]
            pos = pos[(ts >= lo_v) & (ts <= hi_v)]
        else:
            lo = int(np.searchsorted(ts_sorted, lo_v, side="left"))
            hi = int(np.searchsorted(ts_sorted, hi_v, side="right"))
            pos = np.sort(order[lo:hi])
    if pos is None:
        return df
    return df.iloc[pos]


_REASON_TOKENS: Dict[str, List[str]] = {
    # Telecom
    "network loss": ["loss", "drop", "retrans", "timeout", "reset", "error"],
    "network delay": ["tnsping", "ping", "rtt", "latency", "delay"],
    "db connection limit": ["login", "session", "sess", "tps", "exec", "connection", "conn"],
    "db close": ["on_off", "logout", "disconnect", "hang", "shutdown", "restart", "close", "reset"],
    "CPU fault": ["proc", "cpu", "load", "iowait", "util"],
    # Bank -- previously missing entirely, so the reason-consistency check was
    # a silent no-op for every Bank query (verified empirically: zero
    # evidence_for/evidence_against lines for any of these 8 labels).
    "JVM Out of Memory (OOM) Heap": ["jvm", "heap", "oom", "gc", "outofmemory"],
    "high CPU usage": ["cpu", "util", "load", "processor"],
    "high JVM CPU load": ["jvm", "cpu", "load", "util"],
    "high disk I/O read usage": ["disk", "read", "r_s", "rkb", "await", "svctm", "io"],
    "high disk space usage": ["disk", "space", "used", "usage", "fs_"],
    "high memory usage": ["mem", "memory", "rss", "used"],
    "network latency": ["latency", "delay", "rtt", "ping"],
    "network packet loss": ["loss", "drop", "packet", "retrans"],
    # Market/cloudbed -- also previously missing (except a couple entries
    # duplicated from the out-of-sync copy in basil/screening/indexes.py).
    "container CPU load": ["container", "cpu", "util", "load"],
    "container memory load": ["container", "mem", "memory", "rss"],
    "container network latency": ["container", "latency", "delay", "rtt"],
    "container network packet corruption": ["container", "corrupt", "checksum", "crc", "error"],
    "container network packet retransmission": ["container", "retrans", "retry"],
    "container packet loss": ["container", "loss", "drop", "packet"],
    "container process termination": ["container", "restart", "kill", "terminate", "exit", "oom"],
    "container read I/O load": ["container", "read", "r_s", "rkb", "io"],
    "container write I/O load": ["container", "write", "w_s", "wkb", "io"],
    "node CPU load": ["node", "cpu", "load", "util"],
    "node CPU spike": ["node", "cpu", "spike", "load", "util"],
    "node disk read I/O consumption": ["node", "disk", "read", "r_s", "rkb", "io"],
    "node disk space consumption": ["node", "disk", "space", "used", "usage", "fs_"],
    "node disk write I/O consumption": ["node", "disk", "write", "w_s", "wkb", "io"],
    "node memory consumption": ["node", "mem", "memory", "rss"],
}

# Same vocabulary, exposed under the name used by the deviation-based reason
# evidence path below. Deliberately the *same dict object* (not a copy) so it
# cannot independently drift out of sync the way the old evidence_builder /
# indexes.py copies did.
REASON_METRIC_GROUPS: Dict[str, List[str]] = _REASON_TOKENS

# Each dataset only ever uses its own small reason vocabulary (verified
# against every dataset's record.csv). Reason-ranking has to be restricted to
# this per-dataset subset, not the full 28-label union across all 4 datasets
# -- otherwise e.g. Market-only labels like "container read I/O load" (whose
# tokens include the 2-char substring "io", which matches unrelated Bank
# metrics like "CPUWio") end up "winning" the ranking on Bank components purely
# from token collisions, even though that reason could never actually apply
# there. Confirmed empirically: without this restriction, Bank's Redis02 and
# IG01 both ranked "container read I/O load" above their own true reason.
DATASET_REASON_VOCAB: Dict[str, Tuple[str, ...]] = {
    "Bank": (
        "JVM Out of Memory (OOM) Heap",
        "high CPU usage",
        "high JVM CPU load",
        "high disk I/O read usage",
        "high disk space usage",
        "high memory usage",
        "network latency",
        "network packet loss",
    ),
    "Telecom": (
        "CPU fault",
        "db close",
        "db connection limit",
        "network delay",
        "network loss",
    ),
    "Market": (
        "container CPU load",
        "container memory load",
        "container network latency",
        "container network packet corruption",
        "container network packet retransmission",
        "container packet loss",
        "container process termination",
        "container read I/O load",
        "container write I/O load",
        "node CPU load",
        "node CPU spike",
        "node disk read I/O consumption",
        "node disk space consumption",
        "node disk write I/O consumption",
        "node memory consumption",
    ),
}


def _reason_vocab_for_dataset(dataset: str) -> Tuple[str, ...]:
    ds = str(dataset or "")
    if ds.startswith("Market"):
        return DATASET_REASON_VOCAB["Market"]
    if ds in DATASET_REASON_VOCAB:
        return DATASET_REASON_VOCAB[ds]
    # Unknown dataset name -- fall back to the full vocabulary rather than
    # silently scoring nothing.
    return tuple(REASON_METRIC_GROUPS.keys())


# A few reason labels are compound concepts: they only make sense if BOTH a
# domain marker AND a symptom marker are present on the same metric, not
# either one alone. Plain OR-token matching made these indistinguishable from
# their non-JVM counterpart: on real Bank data "high JVM CPU load" and "high
# CPU usage" scored identically on Redis02 (a non-JVM component) because both
# token lists share "cpu"/"load"/"util", so a generic OS-level CPU metric
# satisfied "JVM CPU load" even with zero actual JVM metrics in the match.
# These reasons require a match from every one of the listed token groups
# instead of any token from a single flat list.
_REASON_TOKEN_GROUPS_AND: Dict[str, Tuple[List[str], ...]] = {
    "high JVM CPU load": (["jvm"], ["cpu", "load", "util"]),
    "JVM Out of Memory (OOM) Heap": (["jvm"], ["heap", "oom", "gc", "outofmemory"]),
}


def _metric_matches_reason(metric_name: str, reason: str, dataset: str = "") -> bool:
    mapped = mapped_match(metric_name, reason, dataset)
    if mapped is not None:
        return mapped
    m = str(metric_name or "").lower()
    and_groups = _REASON_TOKEN_GROUPS_AND.get(str(reason or ""))
    if and_groups:
        return all(any(t and t.lower() in m for t in group) for group in and_groups)
    tokens = REASON_METRIC_GROUPS.get(str(reason or ""), [])
    return any(t and t.lower() in m for t in tokens)


@lru_cache(maxsize=64)
def _metric_baseline_stats_cached(dataset: str, date_dir: str) -> pd.DataFrame:
    """Per (component, metric) robust baseline center/spread -- median and IQR
    -- computed from that metric's own full-day distribution.

    This replaces p95-ratio as the normalization used for reason-evidence
    scoring. p95-ratio, (value - p95)/p95, is not comparable across metric
    types: a percent-of-100 metric that's already sitting at a high baseline
    (e.g. MEMUsedMemPerc) has structurally little room to post a large
    *relative* breach even during a real incident, while an already-near-zero
    metric (e.g. iowait%) can show a huge relative multiple for a modest
    absolute move. Verified on real Bank data: Redis02's true root cause,
    "high memory usage", scored lower under breach_ratio than "high CPU
    usage" on the same component/window, purely from this scale mismatch, not
    because memory was actually less anomalous. A median/IQR z-score puts
    every metric on the same "how many of its own typical spreads away from
    its own typical value" scale before anything gets compared.
    """
    long = _metric_long_cached(dataset, date_dir)
    if long.empty:
        return pd.DataFrame(columns=["component", "metric", "median", "iqr"])
    g = long.groupby(["component", "metric"])["value"]
    median = g.median().rename("median")
    p25 = g.quantile(0.25).rename("p25")
    p75 = g.quantile(0.75).rename("p75")
    stats = pd.concat([median, p25, p75], axis=1).reset_index()
    stats["iqr"] = (stats["p75"] - stats["p25"]).abs()
    return stats[["component", "metric", "median", "iqr"]]

from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence

from basil.common.text import service_base
from basil.common.tasks import required_root_count_from_instruction, task_need_flags
from basil.screening.adapters.registry import get_dataset_adapter
from basil.screening.pipeline import BasilCorePipeline
from basil.screening.indexes import REASON_TOKENS


def _required_root_count(result: Any, instruction: str) -> int:
    evidence = dict(getattr(result, "evidence", {}) or {})
    try:
        count = int(evidence.get("required_root_count") or 0)
    except Exception:
        count = 0
    if count > 0:
        return int(count)
    return max(1, int(required_root_count_from_instruction(str(instruction or ""))))


def _need_flags(task_id: int) -> tuple[bool, bool, bool]:
    return task_need_flags(int(task_id))


def _difficulty(task_id: int) -> str:
    t = int(task_id)
    if t <= 3:
        return "easy"
    if t <= 6:
        return "middle"
    return "hard"


def _unique(items: Sequence[Any]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for item in items or []:
        s = str(item or "").strip()
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _candidate_component_family(component: str) -> str:
    comp = str(component or "").strip().lower()
    if not comp:
        return ""
    if comp.startswith("db_"):
        return "db"
    if comp.startswith(("docker_", "container")):
        return "container"
    if comp.startswith(("os_", "node-")):
        return "node"
    if comp.startswith("redis"):
        return "cache"
    return service_base(comp) or comp


def _candidate_time_cluster(dt: str) -> str:
    text = str(dt or "").strip()
    if not text:
        return ""
    match = re.search(r"(\d{2}):(\d{2})(?::(\d{2}))?", text)
    if not match:
        return text
    hour = int(match.group(1))
    minute = int(match.group(2))
    cluster_minute = (minute // 5) * 5
    return f"{hour:02d}:{cluster_minute:02d}"


def _candidate_epoch_hint(dt: str) -> int:
    text = str(dt or "").strip()
    if not text:
        return 10**18
    try:
        return int(time.mktime(time.strptime(text[:19].replace("T", " "), "%Y-%m-%d %H:%M:%S")))
    except Exception:
        pass
    match = re.search(r"(\d{2}):(\d{2})(?::(\d{2}))?", text)
    if not match:
        return 10**18
    try:
        return int(match.group(1)) * 3600 + int(match.group(2)) * 60 + int(match.group(3) or 0)
    except Exception:
        return 10**18


def _root_likelihood_order(items: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Order candidates by root-likelihood without dataset-specific weights.

    The ordering keeps coarse global evidence as the first signal, while using
    channel-local rank and first-anomaly time to break ties inside the same
    score band. Channel preservation expands recall; it should not let a very
    weak channel representative outrank strong current evidence.
    """

    rows = [dict(x) for x in list(items or []) if isinstance(x, Mapping)]
    if not rows:
        return []
    by_channel: Dict[str, List[Dict[str, Any]]] = {}
    for item in rows:
        comp = str(item.get("component", "") or "")
        ch = str(item.get("component_type") or item.get("channel") or _candidate_component_family(comp) or "default")
        by_channel.setdefault(ch, []).append(item)

    channel_rank: Dict[int, int] = {}
    for ch_items in by_channel.values():
        ranked = sorted(ch_items, key=lambda x: float(x.get("score", 0.0) or 0.0), reverse=True)
        for rank, item in enumerate(ranked, start=1):
            channel_rank[id(item)] = int(rank)

    max_score = max([float(x.get("score", 0.0) or 0.0) for x in rows] + [1.0])

    def _feature(item: Mapping[str, Any], name: str, default: float = 0.0) -> float:
        features = item.get("rootness_features", {})
        if isinstance(features, Mapping) and name in features:
            try:
                return float(features.get(name, default) or default)
            except Exception:
                return float(default)
        try:
            return float(item.get(name, default) or default)
        except Exception:
            return float(default)

    def effective_score(item: Mapping[str, Any]) -> float:
        raw = float(item.get("score", 0.0) or 0.0)
        local_support = max(
            0.0,
            min(
                1.0,
                max(
                    _feature(item, "instance_owned_score"),
                    _feature(item, "ownership"),
                    _feature(item, "locality"),
                ),
            ),
        )
        sibling_contrast = max(0.0, min(1.0, _feature(item, "sibling_contrast")))
        symptomness = max(
            0.0,
            min(
                1.0,
                max(
                    _feature(item, "symptomness"),
                    _feature(item, "incoming_symptomness") * max(0.0, 1.0 - local_support),
                ),
            ),
        )
        # Keep current evidence primary, but prefer candidates whose anomaly is
        # owned by the candidate instance/channel and discount broad downstream
        # symptoms.  This is intentionally based on generic rootness features,
        # not dataset labels or task-specific rules.
        return (
            raw * max(0.20, 1.0 - 0.65 * symptomness)
            + 0.20 * local_support
            + 0.08 * sibling_contrast
        )

    def score_band(item: Mapping[str, Any]) -> int:
        # Bucket scores coarsely so tiny numeric differences do not dominate
        # earlier onset/channel-rank evidence.
        s = effective_score(item) / max(max_score, 1e-9)
        return int(max(0.0, min(1.0, s)) * 10)

    def key(item: Dict[str, Any]) -> tuple:
        dt = str(item.get("datetime", "") or item.get("first_anomaly_time", "") or "")
        symptomness = max(_feature(item, "symptomness"), _feature(item, "incoming_symptomness"))
        local_support = max(
            _feature(item, "instance_owned_score"),
            _feature(item, "ownership"),
            _feature(item, "locality"),
        )
        sibling_contrast = _feature(item, "sibling_contrast")
        return (
            -score_band(item),
            -local_support,
            -sibling_contrast,
            symptomness,
            channel_rank.get(id(item), 10**6),
            _candidate_epoch_hint(dt),
            -effective_score(item),
            -float(item.get("score", 0.0) or 0.0),
        )

    return sorted(rows, key=key)


def _preview_propagation_table(context: Mapping[str, Any]):
    """Diagnostic-only propagation evidence for candidate previews.

    Same signals as the adapters' _component_propagation_features (BASIL causal scores + causal edges with
    temporal direction), but (a) matched through ID aliases (host prefixes such as ``node-6.x`` and replica
    suffixes ``x-0``), and (b) outgoing/incoming are NOT clipped per component but normalised by the maximum
    over all components, so they stay discriminative. Does not affect any decision.
    """
    def _f(v):
        try:
            return float(v)
        except Exception:
            return 0.0

    def _t(v):
        try:
            import pandas as _pd
            ts = _pd.Timestamp(str(v))
            return float(ts.timestamp()) if not _pd.isna(ts) else 0.0
        except Exception:
            return 0.0

    def _ev(e, k):
        return e.get(k) if isinstance(e, Mapping) else getattr(e, k, None)

    cs = dict((context or {}).get("causal_scores", {}) or {})
    edges = list((context or {}).get("causal_edges", []) or [])
    ft = dict((context or {}).get("component_first_times", {}) or {})
    max_cs = max([abs(_f(v)) for v in cs.values()] + [1e-9])
    max_e = max([max(_f(_ev(e, "score")), _f(_ev(e, "transfer_max")), _f(_ev(e, "lift_max"))) for e in edges] + [1e-9])
    out_raw: Dict[str, float] = {}
    in_raw: Dict[str, float] = {}
    for e in edges:
        src, dst = str(_ev(e, "src") or ""), str(_ev(e, "dst") or "")
        if not src or not dst:
            continue
        sc = max(_f(_ev(e, "score")), _f(_ev(e, "transfer_max")), _f(_ev(e, "lift_max"))) / max_e
        if sc <= 0:
            continue
        ts, td = _t(ft.get(src)), _t(ft.get(dst))
        temporal = (1.0 if ts <= td else 0.25) if (ts > 0 and td > 0) else 0.6
        out_raw[src] = out_raw.get(src, 0.0) + sc * temporal
        in_raw[dst] = in_raw.get(dst, 0.0) + sc * temporal
    max_out = max(list(out_raw.values()) + [1e-9])
    max_in = max(list(in_raw.values()) + [1e-9])
    keys = set(cs) | set(out_raw) | set(in_raw) | set(ft)

    def lookup(comp: str) -> Dict[str, Any]:
        if not comp:
            return {}
        pat = re.compile(r"(?:[^.]+\.)?" + re.escape(comp) + r"(?:-\d+)?")
        al = [k for k in keys if k == comp or pat.fullmatch(k)]
        if not al:
            return {}
        res = {
            "causal_source_score": max([abs(_f(cs.get(k, 0.0))) / max_cs for k in al] + [0.0]),
            "outgoing_propagation": max([out_raw.get(k, 0.0) / max_out for k in al] + [0.0]),
            "incoming_symptomness": max([in_raw.get(k, 0.0) / max_in for k in al] + [0.0]),
        }
        times = sorted(str(ft[k]) for k in al if ft.get(k))
        if times:
            res["_first_time"] = times[0]
        return res

    return lookup


def _candidate_pool_diagnostics(
    candidates: Sequence[Mapping[str, Any]],
    *,
    context: Mapping[str, Any],
    need_time: bool,
    need_comp: bool,
    need_reason: bool,
    preview_n: int = 8,
) -> Dict[str, Any]:
    rows = [dict(x) for x in list(candidates or []) if isinstance(x, Mapping)]

    components = {
        str(x.get("component", "") or "").strip()
        for x in rows
        if str(x.get("component", "") or "").strip()
    }
    reasons = {
        str(x.get("reason", "") or "").strip()
        for x in rows
        if str(x.get("reason", "") or "").strip()
    }
    datetimes = {
        str(x.get("datetime", "") or x.get("occurrence_datetime", "") or "").strip()
        for x in rows
        if str(x.get("datetime", "") or x.get("occurrence_datetime", "") or "").strip()
    }
    time_clusters = {_candidate_time_cluster(x) for x in datetimes if x}
    component_families = {_candidate_component_family(x) for x in components if x}

    preview: List[Dict[str, Any]] = []
    try:
        _prop_lookup = _preview_propagation_table(context)
    except Exception:
        _prop_lookup = lambda _c: {}  # noqa: E731
    for item in rows[: max(0, int(preview_n))]:
        rootness_features = dict(item.get("rootness_features", {}) or {}) if isinstance(item.get("rootness_features", {}), Mapping) else {}
        _comp = str(item.get("component", "") or "").strip()
        _pp = _prop_lookup(_comp) if _comp else {}
        if _pp and not any(_f in rootness_features for _f in ("causal_source_score", "outgoing_propagation", "incoming_symptomness")):
            rootness_features.update({k: v for k, v in _pp.items() if not k.startswith("_")})
        if _pp.get("_first_time") and not str(item.get("first_anomaly_time", "") or ""):
            item["first_anomaly_time"] = str(_pp["_first_time"])
        preview.append(
            {
                "component": str(item.get("component", "") or ""),
                "reason": str(item.get("reason", "") or ""),
                "datetime": str(item.get("datetime", "") or item.get("occurrence_datetime", "") or ""),
                "first_anomaly_time": str(item.get("first_anomaly_time", "") or ""),
                "component_type": str(item.get("component_type", "") or item.get("channel", "") or ""),
                "supporting_metrics": [str(x) for x in list(item.get("supporting_metrics", []) or [])[:6]],
                "symptomness": float(item.get("symptomness", 0.0) or 0.0),
                "instance_owned_score": float(rootness_features.get("instance_owned_score", 0.0) or 0.0),
                "sibling_contrast": float(rootness_features.get("sibling_contrast", 0.0) or 0.0),
                "causal_source_score": float(rootness_features.get("causal_source_score", 0.0) or 0.0),
                "outgoing_propagation": float(rootness_features.get("outgoing_propagation", 0.0) or 0.0),
                "incoming_symptomness": float(rootness_features.get("incoming_symptomness", 0.0) or 0.0),
                "score": float(item.get("score", 0.0) or 0.0),
                "source": str(item.get("source", "") or ""),
            }
        )

    return {
        "candidate_pool_count": int(len(rows)),
        "candidate_component_count": int(len(components)),
        "candidate_reason_count": int(len(reasons)),
        "candidate_time_count": int(len(datetimes)),
        "candidate_component_family_count": int(len(component_families)),
        "candidate_time_cluster_count": int(len(time_clusters)),
        "llm_max_prompt_candidates": int((context or {}).get("llm_max_prompt_candidates", 0) or 0),
        "needs_component": bool(need_comp),
        "needs_reason": bool(need_reason),
        "needs_time": bool(need_time),
        "candidate_pool_preview": preview,
    }


def _candidate_component_type(item: Mapping[str, Any], context: Mapping[str, Any]) -> str:
    ctype = str(item.get("component_type", "") or item.get("channel", "") or "").strip()
    if ctype:
        return ctype
    comp = str(item.get("component", "") or "").strip()
    adapter = get_dataset_adapter(str((context or {}).get("dataset", "") or ""))
    if adapter is not None and comp:
        try:
            return str(adapter.component_semantic_type(comp) or "")
        except Exception:
            return ""
    return ""


def _reason_family(reason: str) -> str:
    text = str(reason or "").lower()
    if any(tok in text for tok in ("network", "packet", "latency", "loss", "retrans", "corrupt")):
        return "network"
    if "cpu" in text:
        return "cpu"
    if "memory" in text or "mem" in text:
        return "memory"
    if any(tok in text for tok in ("read", "write", "disk", "i/o", "io", "space")):
        return "io"
    if any(tok in text for tok in ("process", "termination", "restart", "kill")):
        return "process"
    return text.strip()


def _local_evidence_strength(item: Mapping[str, Any], context: Mapping[str, Any]) -> float:
    features = dict(item.get("rootness_features", {}) or {}) if isinstance(item.get("rootness_features", {}), Mapping) else {}
    metrics = [str(x) for x in list(item.get("supporting_metrics", []) or []) if str(x or "").strip()]
    comp = str(item.get("component", "") or "").strip()
    if not metrics:
        metrics = [str(x) for x in list((context or {}).get("top_metrics", {}).get(comp, []) or []) if str(x or "").strip()]
    owned = max(
        float(features.get("instance_owned_score", 0.0) or 0.0),
        float(features.get("ownership", 0.0) or 0.0),
        float(item.get("instance_owned_score", 0.0) or 0.0),
    )
    sibling = float(features.get("sibling_contrast", 0.0) or item.get("sibling_contrast", 0.0) or 0.0)
    metric_bonus = min(1.0, len(metrics) / 6.0)
    symptomness = max(
        float(item.get("symptomness", 0.0) or 0.0),
        float(features.get("incoming_symptomness", 0.0) or 0.0),
    )
    return float(owned + 0.35 * sibling + 0.25 * metric_bonus - 0.35 * symptomness)


def _reason_metric_match_score(item: Mapping[str, Any], context: Mapping[str, Any]) -> float:
    """How well this candidate's metrics support `reason` (fallback path).

    Only used when the dataset adapter's own `_reason_metric_support_score`
    returns exactly 0 (no adapter, or truly no keyword overlap). The previous
    implementation bucketed reasons into 4 coarse groups (cpu/memory/network/
    disk-io) and returned a flat 1.0 for ANY reason in a group as soon as the
    metrics blob contained ANY one matching token -- e.g. "container network
    packet corruption", "container network latency", "container packet loss",
    and "node disk space consumption" could all score an identical 1.0 off
    the same metrics list, even though they are semantically distinct and
    only some are actually supported. Combined with `_llm_only_challenger_
    expansion`'s `base_score + 0.25 * support` formula, several unrelated
    reasons ended up with byte-identical final scores, so which one "won"
    came down to arbitrary tie-break order rather than evidence. This
    version scores each reason against its OWN token list (REASON_TOKENS,
    shared with the rest of the pipeline) and returns the matched fraction,
    so reasons with more/stronger matches score higher than ones with a
    single incidental shared word.
    """
    reason = str(item.get("reason", "") or "").strip()
    if not reason:
        return 0.0
    comp = str(item.get("component", "") or "").strip()
    metrics = [str(x).lower() for x in list(item.get("supporting_metrics", []) or []) if str(x or "").strip()]
    metrics.extend(str(x).lower() for x in list((context or {}).get("top_metrics", {}).get(comp, []) or []) if str(x or "").strip())
    if not metrics:
        return 0.0
    token_set: set = set()
    for m in metrics:
        token_set.add(m)
        for part in m.replace(".", "_").split("_"):
            if part:
                token_set.add(part)
    toks = REASON_TOKENS.get(reason, [])
    if not toks:
        toks = [t for t in reason.lower().replace("-", " ").split() if t]
    if not toks:
        return 0.0
    # "container"/"node"/"docker"/"service" are dataset-namespace prefixes,
    # not real discriminating signal: in Market almost every container-level
    # metric is literally named "container_*", so this token alone matches
    # any "container X" reason regardless of whether X (cpu/memory/network/
    # disk-io/...) is actually what's anomalous. Left uncorrected, every
    # "container ..." reason shares this one hit and floors at the same
    # non-zero score (e.g. 1/3 for a 3-token reason), reintroducing a
    # smaller version of the flat-tie bug this function was rewritten to
    # fix. A generic token only counts once a genuinely specific token
    # (cpu, memory, read, retrans, corrupt, ...) has ALSO matched.
    generic_tokens = {"container", "node", "docker", "service"}
    matched = [t for t in toks if t and t.lower() in token_set]
    specific_hits = [t for t in matched if t.lower() not in generic_tokens]
    if not specific_hits:
        return 0.0
    hits = len(matched)
    return min(1.0, hits / max(1.0, min(3.0, float(len(toks)))))


def _attach_topology_context_to_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    adapter: Any,
    context: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for raw in list(rows or []):
        if not isinstance(raw, Mapping):
            continue
        item = dict(raw)
        if not isinstance(item.get("topology_context", {}), Mapping):
            item.pop("topology_context", None)
        if not item.get("topology_context") and adapter is not None:
            comp = str(item.get("component", "") or "").strip()
            if comp:
                try:
                    topo = dict(adapter.topology_context_for_component(component=comp, context=context) or {})
                except Exception:
                    topo = {}
                if topo:
                    item["topology_context"] = topo
        out.append(item)
    return out


def _llm_only_challenger_expansion(
    candidates: Sequence[Mapping[str, Any]],
    context: Mapping[str, Any],
    *,
    need_time: bool,
    need_comp: bool,
    need_reason: bool,
    max_extra: int = 16,
) -> List[Dict[str, Any]]:
    """Build label-free challenger tuples for the LLM prompt only.

    The deterministic ranker may be conservative and omit low-ranked reason
    families.  For LLM reranking, however, a challenger is useful only if it
    covers a genuinely different component/reason/time dimension.  This helper
    combines observed components with adapter taxonomy reasons using runtime
    metric support.  It does not read query labels or historical records, and
    the returned rows are not used for deterministic output.
    """
    rows = [dict(x) for x in list(candidates or []) if isinstance(x, Mapping)]
    if not rows:
        return []
    adapter = get_dataset_adapter(str((context or {}).get("dataset", "") or ""))
    prompt_limit = max(1, int((context or {}).get("llm_max_prompt_candidates", 6) or 6))
    visible = rows[: min(len(rows), prompt_limit)]
    visible_reason_families = {
        _reason_family(str(x.get("reason", "") or ""))
        for x in visible
        if str(x.get("reason", "") or "").strip()
    }
    visible_component_types = {
        _candidate_component_type(x, context)
        for x in visible
        if _candidate_component_type(x, context)
    }

    reasons: List[str] = []
    if need_reason:
        for r in list((context or {}).get("allowed_reasons") or []):
            rr = str(r or "").strip()
            if rr and rr not in reasons:
                reasons.append(rr)
        if adapter is not None:
            try:
                for r in list(adapter.basil_reason_taxonomy() or []):
                    rr = str(r or "").strip()
                    if rr and rr not in reasons:
                        reasons.append(rr)
            except Exception:
                pass

    component_rows: Dict[str, Dict[str, Any]] = {}
    for item in rows[: max(24, prompt_limit * 4)]:
        comp = str(item.get("component", "") or "").strip()
        if not comp:
            continue
        current = component_rows.get(comp)
        if current is None or _local_evidence_strength(item, context) > _local_evidence_strength(current, context):
            component_rows[comp] = dict(item)
    for comp in list((context or {}).get("allowed_components") or []):
        c = str(comp or "").strip()
        if c and c not in component_rows:
            component_rows[c] = {
                "component": c,
                "reason": "",
                "datetime": "",
                "score": float(dict((context or {}).get("component_scores") or {}).get(c, 0.0) or 0.0),
                "source": "llm_only_allowed_component",
                "supporting_metrics": list(dict((context or {}).get("top_metrics") or {}).get(c, []) or [])[:6],
            }

    time_by_component: Dict[str, str] = {}
    if need_time:
        for item in rows:
            comp = str(item.get("component", "") or "").strip()
            dt = str(item.get("datetime", "") or "").strip()
            if comp and dt and comp not in time_by_component:
                time_by_component[comp] = dt
        for item in list((context or {}).get("time_candidates") or []):
            if not isinstance(item, Mapping):
                continue
            comp = str(item.get("component", "") or "").strip()
            dt = str(item.get("datetime", "") or "").strip()
            if comp and dt and comp not in time_by_component:
                time_by_component[comp] = dt

    existing = {
        (
            str(x.get("component", "") or ""),
            str(x.get("reason", "") or ""),
            str(x.get("datetime", "") or ""),
        )
        for x in rows
    }
    extras: List[Dict[str, Any]] = []

    if need_reason and reasons:
        if not need_comp:
            reason_scores = dict((context or {}).get("reason_scores") or {})
            existing_reasons = {
                str(x.get("reason", "") or "").strip()
                for x in rows
                if str(x.get("reason", "") or "").strip()
            }
            existing_reason_families = {_reason_family(r) for r in existing_reasons if r}
            family_best: Dict[str, Dict[str, Any]] = {}
            family_variants: List[Dict[str, Any]] = []
            for reason in reasons:
                fam = _reason_family(reason)
                if not fam:
                    continue
                score = float(reason_scores.get(reason, 0.0) or 0.0)
                item = {
                    "component": "",
                    "reason": reason,
                    "datetime": str((context or {}).get("time_choice", "") or "") if need_time else "",
                    "score": max(0.01, score),
                    "source": "llm_only_reason_taxonomy_family_challenger",
                    "llm_only_challenger": True,
                    "llm_challenger_reason": "reason_family_taxonomy_coverage",
                }
                if fam not in existing_reason_families:
                    prev = family_best.get(fam)
                    if prev is None or float(prev.get("score", 0.0) or 0.0) < float(item.get("score", 0.0) or 0.0):
                        family_best[fam] = item
                elif reason not in existing_reasons:
                    item["source"] = "llm_only_reason_taxonomy_variant_challenger"
                    item["llm_challenger_reason"] = "reason_variant_coverage"
                    family_variants.append(item)
            extras.extend(family_best.values())
            family_variants.sort(key=lambda x: float(x.get("score", 0.0) or 0.0), reverse=True)
            # Keep same-family variants too.  Many RCA labels differ inside a
            # family (read vs write I/O, packet loss vs corruption).  A family
            # level challenger is not enough for reason-only and reason-time
            # tasks, because evaluation is exact-label based.
            extras.extend(family_variants[: max(2, prompt_limit)])

        for comp, base in component_rows.items():
            metrics = [str(x) for x in list(base.get("supporting_metrics", []) or []) if str(x or "").strip()]
            if not metrics:
                metrics = [str(x) for x in list(dict((context or {}).get("top_metrics") or {}).get(comp, []) or []) if str(x or "").strip()]
            for reason in reasons:
                fam = _reason_family(reason)
                support = 0.0
                if adapter is not None:
                    try:
                        support = float(adapter._reason_metric_support_score(component=comp, reason=reason, metrics=metrics))  # noqa: SLF001
                    except Exception:
                        support = 0.0
                if support <= 0.0:
                    probe = dict(base)
                    probe["reason"] = reason
                    support = _reason_metric_match_score(probe, context)
                # Always keep one representative for a missing family when it
                # has any concrete metric support; also keep strong same-family
                # variants because exact RCA reason labels often differ within
                # one broad family.
                if fam in visible_reason_families and support < 0.35:
                    continue
                if support < 0.12:
                    continue
                dt = time_by_component.get(comp, str(base.get("datetime", "") or "")) if need_time else ""
                sig = (comp, reason, dt)
                if sig in existing:
                    continue
                item = dict(base)
                item.update(
                    {
                        "component": comp,
                        "reason": reason,
                        "datetime": dt,
                        "score": float(max(float(base.get("score", 0.0) or 0.0), 0.01) + 0.25 * support),
                        "source": f"{base.get('source', 'basil_tuple')}+llm_only_reason_family_challenger",
                        "supporting_metrics": metrics[:6],
                        "llm_only_challenger": True,
                        "llm_challenger_reason": "reason_family_coverage",
                    }
                )
                extras.append(item)

    if need_comp:
        for comp, base in component_rows.items():
            ctype = _candidate_component_type(base, context)
            if ctype and ctype not in visible_component_types:
                dt = time_by_component.get(comp, str(base.get("datetime", "") or "")) if need_time else str(base.get("datetime", "") or "")
                reason = str(base.get("reason", "") or "")
                sig = (comp, reason, dt)
                if sig in existing:
                    continue
                item = dict(base)
                item.update(
                    {
                        "datetime": dt,
                        "source": f"{base.get('source', 'basil_tuple')}+llm_only_component_type_challenger",
                        "llm_only_challenger": True,
                        "llm_challenger_reason": "component_type_coverage",
                    }
                )
                extras.append(item)

    if need_time:
        visible_clusters = {
            _candidate_time_cluster(str(x.get("datetime", "") or ""))
            for x in visible
            if str(x.get("datetime", "") or "").strip()
        }
        for item in list((context or {}).get("time_candidates") or []):
            if not isinstance(item, Mapping):
                continue
            dt = str(item.get("datetime", "") or "").strip()
            comp = str(item.get("component", "") or "").strip()
            if not dt or (need_comp and not comp):
                continue
            cluster = _candidate_time_cluster(dt)
            if cluster in visible_clusters:
                continue
            base = dict(component_rows.get(comp, {}))
            if not base and comp:
                base = {"component": comp, "supporting_metrics": list(dict((context or {}).get("top_metrics") or {}).get(comp, []) or [])[:6]}
            reason = str(base.get("reason", "") or "")
            sig = (comp, reason, dt)
            if sig in existing:
                continue
            base.update(
                {
                    "component": comp,
                    "reason": reason,
                    "datetime": dt,
                    "score": float(item.get("score", base.get("score", 0.0)) or 0.0),
                    "source": f"{item.get('source', 'indexed_time_candidate')}+llm_only_time_cluster_challenger",
                    "llm_only_challenger": True,
                    "llm_challenger_reason": "time_cluster_coverage",
                }
            )
            extras.append(base)

    extras.sort(
        key=lambda x: (
            _reason_metric_match_score(x, context),
            _local_evidence_strength(x, context),
            float(x.get("score", 0.0) or 0.0),
        ),
        reverse=True,
    )
    out: List[Dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in extras:
        sig = (
            str(item.get("component", "") or ""),
            str(item.get("reason", "") or ""),
            str(item.get("datetime", "") or ""),
        )
        if sig in existing or sig in seen:
            continue
        out.append(dict(item))
        seen.add(sig)
        if len(out) >= max(0, int(max_extra)):
            break
    return out


class CandidateBuilder:
    """Turns the index query result into candidate tuples and the context the pipeline ranks them with."""

    def deterministic_select(self, *, result: Any, k: int) -> List[Dict[str, Any]]:
        # NOTE: `k` here is the raw candidate-pool size hint (pool_k, always
        # >= 5), not the number of root causes the query actually needs --
        # component-diversity enforcement for multi-root queries belongs in
        # BasilCorePipeline._diverse_top_k_by_component, which has access to
        # the true required root count. Gating on this `k` would wrongly
        # apply diversity logic to single-root-cause tasks too.
        tuples = list(getattr(result, "tuples", []) or [])
        if not tuples:
            tuples = self._tuples_from_hypotheses(result)
        selected: List[Dict[str, Any]] = []
        used_family_reason: set[tuple[str, str]] = set()
        deferred: List[Dict[str, Any]] = []
        for item in tuples:
            comp = str((item or {}).get("component") or "")
            reason = str((item or {}).get("reason") or "")
            family = str((item or {}).get("family") or (service_base(comp) if comp else ""))
            key = (family or comp, reason)
            if key in used_family_reason:
                deferred.append(dict(item))
                continue
            selected.append(dict(item))
            if comp or reason:
                used_family_reason.add(key)
            if len(selected) >= max(1, int(k)):
                break
        if len(selected) < max(1, int(k)):
            seen_exact = {
                (
                    str(item.get("component") or ""),
                    str(item.get("reason") or ""),
                    str(item.get("datetime") or ""),
                )
                for item in selected
            }
            for item in deferred:
                key = (
                    str(item.get("component") or ""),
                    str(item.get("reason") or ""),
                    str(item.get("datetime") or ""),
                )
                if key in seen_exact:
                    continue
                selected.append(dict(item))
                seen_exact.add(key)
                if len(selected) >= max(1, int(k)):
                    break
        if not selected and tuples:
            selected = [dict(tuples[0])]
        if not selected:
            times = list(getattr(result, "times", []) or [])
            if times:
                selected = [{"datetime": str(times[0]), "score": 1.0, "source": "indexed_time"}]
        return selected

    def _tuples_from_hypotheses(self, result: Any) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for hyp in list(getattr(result, "hypotheses", []) or []):
            comp = str(getattr(hyp, "component", "") or "").strip()
            reason = str(getattr(hyp, "reason", "") or "").strip()
            evidence = dict(getattr(hyp, "evidence", {}) or {})
            dt = ""
            onset_s = getattr(hyp, "onset_s", None)
            if onset_s is not None:
                try:
                    dt = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(int(onset_s)))
                except Exception:
                    dt = ""
            if not dt:
                expanded = evidence.get("expanded_candidate")
                if isinstance(expanded, Mapping):
                    dt = str(expanded.get("occurrence_time", "") or "").strip()
            if not dt:
                dt = str(evidence.get("first_anomaly_time", "") or "").strip()
            out.append(
                {
                    "component": comp,
                    "reason": reason,
                    "datetime": dt,
                    "score": float(getattr(hyp, "score", 0.0) or 0.0),
                    "source": "basil_hypothesis",
                    "supporting_metrics": list(evidence.get("supporting_metrics", []) or []),
                    "component_type": str(evidence.get("component_type", "") or ""),
                    "first_anomaly_time": str(evidence.get("first_anomaly_time", "") or ""),
                    "symptomness": float(evidence.get("symptomness", 0.0) or 0.0),
                }
            )
        if out:
            return sorted(out, key=lambda x: float(x.get("score", 0.0) or 0.0), reverse=True)

        candidates = list(getattr(result, "candidates", []) or [])
        scores = dict(getattr(result, "combined_scores", {}) or {})
        first_times = dict(getattr(result, "first_times", {}) or {})
        top_metrics = dict(getattr(result, "top_metrics", {}) or {})
        for comp in candidates:
            c = str(comp or "").strip()
            if not c:
                continue
            out.append(
                {
                    "component": c,
                    "reason": "",
                    "datetime": str(first_times.get(c, "") or "").strip(),
                    "score": float(scores.get(c, 0.0) or 0.0),
                    "source": "basil_component",
                    "supporting_metrics": list(top_metrics.get(c, []) or []),
                    "component_type": _candidate_component_family(c),
                    "first_anomaly_time": str(first_times.get(c, "") or "").strip(),
                    "symptomness": 0.0,
                }
            )
        return sorted(out, key=lambda x: float(x.get("score", 0.0) or 0.0), reverse=True)

    def _reason_scores(self, result: Any) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        tuples = list(getattr(result, "tuples", []) or [])
        for item in tuples:
            reason = str((item or {}).get("reason") or "").strip()
            if not reason:
                continue
            scores[reason] = max(float(scores.get(reason, 0.0)), float((item or {}).get("score", 0.0) or 0.0))
        for reason in list(getattr(result, "global_reasons", []) or []):
            r = str(reason or "").strip()
            if r:
                scores.setdefault(r, 1.0)
        return scores

    def _time_candidates(self, result: Any) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        seen: set[tuple[str, str, str]] = set()
        for item in list(getattr(result, "tuples", []) or []):
            dt = str((item or {}).get("datetime") or "").strip()
            if not dt:
                continue
            key = (dt, str((item or {}).get("component") or ""), str((item or {}).get("reason") or ""))
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "datetime": dt,
                    "source": "indexed_tuple_time",
                    "score": float((item or {}).get("score", 0.0) or 0.0),
                    "component": str((item or {}).get("component") or ""),
                    "reason": str((item or {}).get("reason") or ""),
                    "evidence": {"from_index_tuple": True},
                }
            )
        scores = (((getattr(result, "evidence", {}) or {}).get("time_evidence") or {}).get("scores") or {})
        for dt, score in scores.items():
            key = (str(dt), "", "")
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "datetime": str(dt),
                    "source": "indexed_time_evidence",
                    "score": float(score or 0.0),
                    "component": "",
                    "reason": "",
                    "evidence": {"from_time_evidence": True},
                }
            )
        return sorted(out, key=lambda x: float(x.get("score", 0.0) or 0.0), reverse=True)

    def _build_context(
        self,
        *,
        result: Any,
        task_id: int,
        pool_size: int,
        instruction: str,
    ) -> Dict[str, Any]:
        need_time, need_comp, need_reason = _need_flags(int(task_id))
        adapter = get_dataset_adapter(str(getattr(result, "dataset", "") or ""))
        root_count = int(_required_root_count(result=result, instruction=str(instruction or "")))
        comp_ev = getattr(result, "component_evidence", None)
        comp_scores = dict(getattr(comp_ev, "combined_scores", {}) or {})
        if not comp_scores:
            comp_scores = dict(getattr(result, "combined_scores", {}) or {})
        component_candidates = list(getattr(comp_ev, "candidates", []) or [])
        if not component_candidates:
            component_candidates = list(getattr(result, "candidates", []) or [])
        all_tuples = [dict(x) for x in (list(getattr(result, "tuples", []) or []) or self._tuples_from_hypotheses(result)) if isinstance(x, Mapping)]
        reasons = _unique(list(getattr(result, "global_reasons", []) or []) + list((getattr(result, "reasons_by_component", {}) or {}).values()))
        if not reasons and adapter is None:
            reasons = ["unknown"]
        if not component_candidates:
            component_candidates = ["unknown"]
        top_metrics = dict(getattr(comp_ev, "top_metrics", {}) or {})
        if not top_metrics:
            top_metrics = dict(getattr(result, "top_metrics", {}) or {})
        causal_scores = dict(getattr(comp_ev, "causal_scores", {}) or {})
        if not causal_scores:
            causal_scores = dict(getattr(result, "causal_scores", {}) or {})
        causal_edges = []
        for edge in list(getattr(comp_ev, "causal_edges", []) or getattr(result, "causal_edges", []) or []):
            if isinstance(edge, Mapping):
                causal_edges.append(dict(edge))
            else:
                try:
                    causal_edges.append(edge.to_dict())
                except Exception:
                    causal_edges.append(
                        {
                            "src": str(getattr(edge, "src", "") or ""),
                            "dst": str(getattr(edge, "dst", "") or ""),
                            "edge_type": str(getattr(edge, "edge_type", "") or ""),
                            "score": float(getattr(edge, "score", 0.0) or 0.0),
                            "support_count": int(getattr(edge, "support_count", 0) or 0),
                        }
                    )
        component_level = ""
        if adapter is not None:
            try:
                # scoring_points contains evaluation labels.  Do not use it to
                # infer dataset-specific candidate hints during inference.
                component_level = ""
            except Exception:
                component_level = ""

        adapter_context_overrides: Dict[str, Any] = {}
        adapter_reason_scores: Dict[str, float] = {}
        if adapter is not None and bool(need_reason):
            try:
                reasons, adapter_reason_scores, adapter_context_overrides = adapter.augment_index_reasons(
                    reasons=list(reasons or []),
                    result=result,
                    instruction=str(instruction or ""),
                    task_id=int(task_id),
                    need_reason=True,
                )
            except Exception:
                adapter_reason_scores = {}
                adapter_context_overrides = {}

        tuple_limit = 50 if root_count > 1 else 20
        tuple_candidates = all_tuples[: int(tuple_limit)]

        component_first_times = dict(getattr(comp_ev, "first_times", {}) or {})
        component_peak_times = dict(getattr(comp_ev, "peak_times", {}) or {})
        use_structured_time = bool(adapter is not None and adapter.enable_structured_time_candidates())
        if use_structured_time:
            if not component_first_times:
                component_first_times = dict(getattr(result, "first_times", {}) or {})
            if not component_peak_times:
                component_peak_times = dict(getattr(result, "peak_times", {}) or {})

        time_candidates = self._time_candidates(result)
        if use_structured_time:
            query_start_local = str(getattr(result, "start_local", "") or "")
            query_end_local = str(getattr(result, "end_local", "") or "")
            for item in time_candidates:
                if not isinstance(item, dict):
                    continue
                ev = item.get("evidence")
                if not isinstance(ev, dict):
                    ev = {}
                ev.setdefault("query_start_local", query_start_local)
                ev.setdefault("query_end_local", query_end_local)
                item["evidence"] = ev
            seen_time_keys = {
                (
                    str(item.get("datetime", "") or ""),
                    str(item.get("component", "") or ""),
                    str(item.get("source", "") or ""),
                )
                for item in time_candidates
                if isinstance(item, Mapping)
            }
            max_comp_score = max([abs(float(v)) for v in comp_scores.values()] + [1.0])
            for comp, dt in list(component_first_times.items()):
                dts = str(dt or "").strip()
                c = str(comp or "").strip()
                if not dts or not c:
                    continue
                src = f"{adapter.__class__.__name__.replace('Adapter', '').lower()}_basil_first_time" if adapter is not None else "basil_first_time"
                key = (dts, c, src)
                if key in seen_time_keys:
                    continue
                seen_time_keys.add(key)
                time_candidates.append(
                    {
                        "datetime": dts,
                        "source": src,
                        "score": max(0.05, float(comp_scores.get(c, 0.0) or 0.0) / max(max_comp_score, 1e-9)),
                        "component": c,
                        "reason": "",
                        "evidence": {"from_basil_first_times": True, "query_start_local": query_start_local, "query_end_local": query_end_local},
                    }
                )
            for comp, dt in list(component_peak_times.items()):
                dts = str(dt or "").strip()
                c = str(comp or "").strip()
                if not dts or not c:
                    continue
                src = f"{adapter.__class__.__name__.replace('Adapter', '').lower()}_basil_peak_time" if adapter is not None else "basil_peak_time"
                key = (dts, c, src)
                if key in seen_time_keys:
                    continue
                seen_time_keys.add(key)
                time_candidates.append(
                    {
                        "datetime": dts,
                        "source": src,
                        "score": 0.72 * max(0.05, float(comp_scores.get(c, 0.0) or 0.0) / max(max_comp_score, 1e-9)),
                        "component": c,
                        "reason": "",
                        "evidence": {"from_basil_peak_times": True, "query_start_local": query_start_local, "query_end_local": query_end_local},
                    }
                )
            time_candidates.sort(key=lambda x: float(x.get("score", 0.0) or 0.0), reverse=True)

        if adapter is not None and bool(need_time):
            try:
                time_candidates = adapter.augment_index_time_candidates(
                    time_candidates=list(time_candidates),
                    result=result,
                    instruction=str(instruction or ""),
                    task_id=int(task_id),
                    need_time=True,
                    component_scores=comp_scores,
                    component_first_times=component_first_times,
                    component_peak_times=component_peak_times,
                    context_overrides=adapter_context_overrides,
                )
            except Exception:
                pass

        context = {
            "instruction": str(instruction or ""),
            "dataset": str(getattr(result, "dataset", "") or ""),
            "task_id": int(task_id),
            "need_time": bool(need_time),
            "need_comp": bool(need_comp),
            "need_reason": bool(need_reason),
            "difficulty": _difficulty(int(task_id)),
            "required_root_count": int(_required_root_count(result, instruction)),
            "allowed_components": list(component_candidates),
            "allowed_reasons": list(reasons),
            "candidate_tuples": tuple_candidates,
            "component_scores": comp_scores,
            "reason_scores": adapter_reason_scores if adapter_reason_scores else self._reason_scores(result),
            "time_candidates": time_candidates,
            "time_choice": (list(getattr(result, "times", []) or [""])[0] if list(getattr(result, "times", []) or []) else ""),
            "component_first_times": component_first_times,
            "component_peak_times": component_peak_times,
            "top_metrics": top_metrics,
            "causal_scores": causal_scores,
            "causal_edges": causal_edges,
            "basil_supporting_metrics": top_metrics,
            "metric_scores": comp_scores,
            "matched_metrics": top_metrics,
            "component_level": component_level,
            "date_dir": str(getattr(result, "date_dir", "") or ""),
            **dict(adapter_context_overrides or {}),
            "query_start_local": str(getattr(result, "start_local", "") or ""),
            "query_end_local": str(getattr(result, "end_local", "") or ""),
            "candidate_pool_preview_n": int(pool_size),
            # number of candidates the challenger expansion is sized for
            "llm_max_prompt_candidates": (
                min(8, max(len(reasons), 3))
                if bool(need_reason) and not bool(need_comp)
                else min(8, max(5, int(_required_root_count(result, instruction)) * 4))
            ),
        }
        if adapter is not None:
            try:
                plan = adapter.core_plan(
                    task_id=int(task_id),
                    need_time=bool(need_time),
                    need_comp=bool(need_comp),
                    need_reason=bool(need_reason),
                    context=context,
                )
                context["dataset_skill"] = dict(adapter.skill_summary() or {})
                context["basil_core_modules"] = dict(plan.to_dict() or {})
            except Exception:
                context.setdefault("dataset_skill", {})
                context.setdefault("basil_core_modules", {})

        # Inject lightweight per-reason evidence from the BASIL index result.
        # In indexed mode this must not call dataset solve_reason() fallbacks:
        # those may re-scan raw telemetry and dominate latency.  Every dataset
        # adapter can expose reason scores/metric hints through
        # augment_index_reasons(); otherwise we fall back to component
        # top_metrics already stored in the BASIL evidence result.
        if bool(need_reason):
            try:
                reason_metrics: List[str] = []
                for key, value in dict(adapter_context_overrides or {}).items():
                    key_l = str(key).lower()
                    if "reason" not in key_l and "metric" not in key_l:
                        continue
                    if isinstance(value, Mapping):
                        for vv in value.values():
                            if isinstance(vv, (list, tuple, set)):
                                reason_metrics.extend(str(x) for x in vv if str(x).strip())
                            elif isinstance(vv, str) and vv.strip():
                                reason_metrics.append(str(vv))
                    elif isinstance(value, (list, tuple, set)):
                        reason_metrics.extend(str(x) for x in value if str(x).strip())
                    elif isinstance(value, str) and value.strip():
                        reason_metrics.append(str(value))
                if not reason_metrics:
                    for values in dict(top_metrics or {}).values():
                        reason_metrics.extend(str(x) for x in list(values or []) if str(x).strip())
                reason_metrics = list(dict.fromkeys(reason_metrics))
                if adapter_reason_scores:
                    per_reason: Dict[str, Any] = {}
                    for reason, score in sorted(adapter_reason_scores.items(), key=lambda kv: float(kv[1] or 0.0), reverse=True):
                        keywords: List[str] = []
                        if adapter is not None:
                            try:
                                keywords = [str(x).lower() for x in list(adapter.reason_metric_keywords(str(reason)) or []) if str(x).strip()]
                            except Exception:
                                keywords = []
                        matched = [
                            m
                            for m in reason_metrics
                            if not keywords or any(k in str(m).lower() for k in keywords)
                        ][:5]
                        per_reason[str(reason)] = {
                            "score": round(float(score or 0.0), 3),
                            "top_metrics": matched,
                            "breach_count": len(matched),
                            "distinct_metrics": len(set(matched)),
                            "source": "basil_index_top_metrics",
                        }
                    context["reason_evidence"] = {
                        "per_reason_evidence": per_reason,
                        "source": "basil_index_lightweight_no_raw_scan",
                    }
            except Exception:
                pass
        return context

    def _adapter_rerank_selected(
        self,
        *,
        result: Any,
        task_id: int,
        context: Dict[str, Any],
        selected: List[Dict[str, Any]],
        k: int,
    ) -> List[Dict[str, Any]]:
        adapter = get_dataset_adapter(str(getattr(result, "dataset", "") or ""))
        if adapter is None:
            return list(selected or [])
        need_time, need_comp, need_reason = _need_flags(int(task_id))
        if bool(need_reason) and not bool(need_comp):
            rows = [dict(x) for x in list(selected or []) if isinstance(x, Mapping)]
            if rows and all(not str(x.get("component", "") or "").strip() for x in rows) and any(
                str(x.get("reason", "") or "").strip() for x in rows
            ):
                # Reason-only / reason+time tasks evaluate the reason surface,
                # not latent component identity.  If the adapter or generic
                # reason scorer has already folded evidence into component-free
                # reason candidates, do not reintroduce component tuples here.
                try:
                    quick = getattr(adapter, "postprocess_reason_only_index_rows", None)
                    if callable(quick):
                        return list(quick(rows=rows, context=dict(context or {})) or rows)
                except Exception:
                    pass
                return rows

        # ── Supplement pool: metric-scan + closed-set (universal recall fix) ──
        core_modules = dict((context or {}).get("basil_core_modules", {}) or {})
        if (bool(need_comp) or bool(need_reason)) and bool(core_modules.get("typed_channel_recall", True)):
            try:
                date_dir = str((context or {}).get("date_dir", "") or getattr(result, "date_dir", "") or "")
                supplement = adapter.supplement_candidate_pool(
                    list(selected or []),
                    dict(context or {}),
                    date_dir=date_dir,
                )
                if supplement:
                    selected = list(selected or []) + supplement
            except Exception:
                pass

        candidates = []
        for item in list(selected or []):
            if not isinstance(item, Mapping):
                continue
            try:
                from basil.screening.hypothesis import CandidateHypothesis

                cand = CandidateHypothesis(
                    component=str(item.get("component", "") or ""),
                    reason=str(item.get("reason", "") or ""),
                    datetime=str(item.get("datetime", "") or ""),
                    evidence=[str(x) for x in list(item.get("supporting_metrics", []) or []) if str(x).strip()],
                    score=float(item.get("score", 0.0) or 0.0),
                    source=str(item.get("source", "") or "basil_deterministic"),
                )
                if isinstance(item.get("rootness_features", {}), Mapping):
                    setattr(cand, "rootness_features", dict(item.get("rootness_features", {}) or {}))
                setattr(cand, "symptomness", float(item.get("symptomness", 0.0) or 0.0))
                setattr(cand, "reason_metric_support", float(item.get("reason_metric_support", 0.0) or 0.0))
                candidates.append(cand)
            except Exception:
                return list(selected or [])
        if not candidates:
            return list(selected or [])
        try:
            reranked = adapter.rerank_candidate_hypotheses(
                candidates=candidates,
                context=dict(context or {}),
                component_level=str((context or {}).get("component_level", "") or ""),
                need_comp=bool(need_comp),
                need_reason=bool(need_reason),
                need_time=bool(need_time),
            )
        except Exception:
            reranked = None
        if not reranked:
            return list(selected or [])
        time_candidates = [x for x in list((context or {}).get("time_candidates") or []) if isinstance(x, Mapping)]

        avoid_reused_time_clusters = bool(need_time) and int((context or {}).get("required_root_count", 1) or 1) > 1

        def time_cluster(dt: str) -> str:
            text = str(dt or "").strip()
            m = re.match(r"^(\d{4}-\d{2}-\d{2} \d{2}):(\d{2}):", text)
            if not m:
                return text
            try:
                minute = int(m.group(2))
            except Exception:
                minute = 0
            return f"{m.group(1)}:{(minute // 5) * 5:02d}"

        def pick_dt(component: str, reason: str, used_clusters: Optional[set[str]] = None) -> str:
            if not time_candidates:
                return ""
            filtered_time_candidates = list(time_candidates)
            if avoid_reused_time_clusters and used_clusters:
                tmp = [
                    item
                    for item in filtered_time_candidates
                    if time_cluster(str(item.get("datetime", "") or "")) not in used_clusters
                ]
                if tmp:
                    filtered_time_candidates = tmp
            try:
                override = adapter.select_time_candidate_override(
                    time_candidates=filtered_time_candidates,
                    component=str(component or ""),
                    reason=str(reason or ""),
                    need_comp=bool(need_comp),
                    need_reason=bool(need_reason),
                    need_time=bool(need_time),
                    fallback=str((context or {}).get("time_choice", "") or ""),
                )
                if override is not None and str(override[0] or "").strip():
                    return str(override[0])
            except Exception:
                pass
            for item in filtered_time_candidates:
                dt = str(item.get("datetime", "") or "").strip()
                if not dt:
                    continue
                c0 = str(item.get("component", "") or "").strip()
                if component and c0 and str(component) not in {c0, service_base(c0), service_base(component)}:
                    continue
                rr = str(item.get("reason", "") or "").strip()
                if reason and rr and rr != reason:
                    continue
                return dt
            return str((context or {}).get("time_choice", "") or "")

        out: List[Dict[str, Any]] = []
        used_time_clusters: set[str] = set()
        for cand in list(reranked or [])[: max(1, int(k))]:
            comp = str(getattr(cand, "component", "") or "")
            reason = str(getattr(cand, "reason", "") or "")
            dt = pick_dt(comp, reason, used_time_clusters) if need_time else ""
            if avoid_reused_time_clusters and dt:
                used_time_clusters.add(time_cluster(dt))
            evidence_items = [str(x) for x in list(getattr(cand, "evidence", []) or []) if str(x).strip()]
            original = next(
                (
                    dict(item)
                    for item in list(selected or [])
                    if isinstance(item, Mapping)
                    and str(item.get("component", "") or "") == comp
                    and str(item.get("reason", "") or "") == reason
                ),
                {},
            )
            comp_type = str(original.get("component_type", "") or "")
            if not comp_type and adapter is not None:
                try:
                    comp_type = str(adapter.component_semantic_type(comp) or "")
                except Exception:
                    comp_type = ""
            rootness_features = dict(getattr(cand, "rootness_features", {}) or {})
            if not rootness_features and isinstance(original.get("rootness_features", {}), Mapping):
                rootness_features = dict(original.get("rootness_features", {}) or {})
            topology_context = {}
            if isinstance(original.get("topology_context", {}), Mapping):
                topology_context = dict(original.get("topology_context", {}) or {})
            elif adapter is not None and comp:
                try:
                    topology_context = dict(adapter.topology_context_for_component(component=comp, context=context) or {})
                except Exception:
                    topology_context = {}
            out.append(
                {
                    "component": comp,
                    "reason": reason,
                    "datetime": dt,
                    "score": float(getattr(cand, "score", 0.0) or 0.0),
                    "source": str(getattr(cand, "source", "") or "adapter_rerank"),
                    "supporting_metrics": evidence_items or [str(x) for x in list(original.get("supporting_metrics", []) or [])],
                    "component_type": comp_type,
                    "first_anomaly_time": str(original.get("first_anomaly_time", "") or ""),
                    "symptomness": float(getattr(cand, "symptomness", original.get("symptomness", 0.0)) or 0.0),
                    "reason_metric_support": float(
                        getattr(cand, "reason_metric_support", original.get("reason_metric_support", 0.0)) or 0.0
                    ),
                    "rootness_features": rootness_features,
                    "topology_context": topology_context,
                }
            )
        if bool(need_comp) and not bool(need_reason) and not bool(need_time):
            out = _root_likelihood_order(out)
        try:
            out = adapter.postprocess_output_tuples(
                out,
                context=dict(context or {}),
                need_comp=bool(need_comp),
                need_reason=bool(need_reason),
                need_time=bool(need_time),
            )
        except Exception:
            pass
        return out or list(selected or [])


def build_candidate_pool(result: Any, *, instruction: str, task_id: int, size: int) -> List[Dict[str, Any]]:
    """Ranked, compact candidate pool (component, reason, datetime, scores) of one query."""
    builder = CandidateBuilder()
    need_time, need_comp, need_reason = _need_flags(int(task_id))
    context = builder._build_context(result=result, task_id=task_id, pool_size=size, instruction=instruction)
    return BasilCorePipeline(
        adapter=get_dataset_adapter(str(getattr(result, "dataset", "") or "")),
        need_time=bool(need_time),
        need_comp=bool(need_comp),
        need_reason=bool(need_reason),
        task_id=int(task_id),
        k=max(1, int(_required_root_count(result, instruction))),
        result=result,
        context=context,
        deterministic_select=builder.deterministic_select,
        root_order=_root_likelihood_order,
        adapter_rerank=builder._adapter_rerank_selected,
        attach_topology=_attach_topology_context_to_rows,
        llm_extra=_llm_only_challenger_expansion,
        diagnostics=_candidate_pool_diagnostics,
    ).build()["candidate_pool_preview"]

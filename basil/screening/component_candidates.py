import os
import re
from functools import lru_cache
from typing import Dict, List, Tuple

import pandas as pd

from basil.screening.telemetry_cache import TelemetryCache


_MONTH = {
    "january": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}


def parse_time_window_generic(instruction: str, tz: str = "Asia/Shanghai") -> Tuple[str, pd.Timestamp, pd.Timestamp]:
    text = str(instruction)
    text_l = text.lower()
    date = ""
    y = mo = d = None
    m = re.search(r"([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,)?\s*(\d{4})", text)
    if m:
        mon, day, year = m.groups()
        mo = _MONTH.get(mon.lower())
        if mo is None:
            raise ValueError("Cannot parse time window from instruction.")
        d = int(day)
        y = int(year)
        date = f"{y:04d}-{mo:02d}-{d:02d}"
    else:
        m = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text)
        if m:
            y, mo, d = [int(x) for x in m.groups()]
            date = f"{y:04d}-{mo:02d}-{d:02d}"
        else:
            m = re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日?", text)
            if m:
                y, mo, d = [int(x) for x in m.groups()]
                date = f"{y:04d}-{mo:02d}-{d:02d}"

    hm1 = hm2 = ""
    m = re.search(r"from\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*to\s*(\d{1,2}:\d{2}(?::\d{2})?)", text_l)
    if m:
        hm1, hm2 = m.groups()
    else:
        m = re.search(r"between\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*(?:and|to)\s*(\d{1,2}:\d{2}(?::\d{2})?)", text_l)
        if m:
            hm1, hm2 = m.groups()
        else:
            m = re.search(r"(\d{1,2}:\d{2}(?::\d{2})?)\s*(?:-|–|—|~|～|to|至|到)\s*(\d{1,2}:\d{2}(?::\d{2})?)", text_l)
            if m:
                hm1, hm2 = m.groups()
            else:
                m = re.search(r"从\s*(\d{1,2}:\d{2}(?::\d{2})?)\s*(?:到|至)\s*(\d{1,2}:\d{2}(?::\d{2})?)", text)
                if m:
                    hm1, hm2 = m.groups()

    hm1 = str(hm1 or "").strip()
    hm2 = str(hm2 or "").strip()
    if len(hm1) >= 5:
        hm1 = hm1[:5]
    if len(hm2) >= 5:
        hm2 = hm2[:5]

    if date and hm1 and hm2 and y is not None and mo is not None and d is not None:
        start = pd.Timestamp(f"{date} {hm1}:00", tz=tz)
        end = pd.Timestamp(f"{date} {hm2}:00", tz=tz)
        if end < start:
            end = end + pd.Timedelta(days=1)
        return f"{y:04d}_{mo:02d}_{d:02d}", start, end

    date_matches: List[Tuple[int, int, int]] = []
    for dm in re.finditer(r"([A-Za-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,)?\s*(\d{4})", text):
        mon, day, year = dm.groups()
        mo2 = _MONTH.get(mon.lower())
        if mo2 is None:
            continue
        date_matches.append((int(year), int(mo2), int(day)))
    for dm in re.finditer(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", text):
        yy, mm, dd = [int(x) for x in dm.groups()]
        date_matches.append((yy, mm, dd))
    for dm in re.finditer(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日?", text):
        yy, mm, dd = [int(x) for x in dm.groups()]
        date_matches.append((yy, mm, dd))

    times = re.findall(r"\b(\d{1,2}:\d{2})(?::\d{2})?\b", text_l)
    times = [str(t).strip() for t in times if str(t).strip()]
    if date_matches and len(times) >= 2:
        (sy, smo, sd) = date_matches[0]
        (ey, emo, ed) = date_matches[-1]
        start_date = f"{sy:04d}-{smo:02d}-{sd:02d}"
        end_date = f"{ey:04d}-{emo:02d}-{ed:02d}"
        hm1 = times[0][:5]
        hm2 = times[-1][:5]
        start = pd.Timestamp(f"{start_date} {hm1}:00", tz=tz)
        end = pd.Timestamp(f"{end_date} {hm2}:00", tz=tz)
        if end < start and (sy, smo, sd) == (ey, emo, ed):
            end = end + pd.Timedelta(days=1)
        return f"{sy:04d}_{smo:02d}_{sd:02d}", start, end

    raise ValueError("Cannot parse time window from instruction.")


def _to_epoch_seconds(ts: pd.Timestamp) -> int:
    if ts.tz is None:
        ts = ts.tz_localize("Asia/Shanghai")
    return int(ts.tz_convert("UTC").timestamp())


def _ts_to_seconds(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if s.dropna().empty:
        return s
    v = float(s.dropna().iloc[0])
    if v > 10**12:
        return (s // 1000).astype("Int64")
    return s.astype("Int64")


def _normalize_metric_file(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if df.empty:
        return pd.DataFrame(columns=["ts_s", "component", "metric", "value"])

    cols = set(df.columns)
    ts_col = "timestamp" if "timestamp" in cols else ("startTime" if "startTime" in cols else None)
    if ts_col is None:
        return pd.DataFrame(columns=["ts_s", "component", "metric", "value"])

    comp_col = None
    for c in ["cmdb_id", "cmdbId", "tc", "serviceName", "service"]:
        if c in cols:
            comp_col = c
            break
    if comp_col is None:
        return pd.DataFrame(columns=["ts_s", "component", "metric", "value"])

    if "value" in cols:
        metric_col = "name" if "name" in cols else ("kpi_name" if "kpi_name" in cols else None)
        if metric_col is None:
            return pd.DataFrame(columns=["ts_s", "component", "metric", "value"])
        out = df[[ts_col, comp_col, metric_col, "value"]].copy()
        out = out.rename(columns={ts_col: "ts", comp_col: "component", metric_col: "metric"})
        out["ts_s"] = _ts_to_seconds(out["ts"])
        out["value"] = pd.to_numeric(out["value"], errors="coerce")
        out = out.dropna(subset=["ts_s", "component", "metric", "value"])
        out["component"] = out["component"].astype(str)
        out["metric"] = out["metric"].astype(str)
        return out[["ts_s", "component", "metric", "value"]]

    value_cols = [c for c in df.columns if c not in [ts_col, comp_col] and pd.api.types.is_numeric_dtype(df[c])]
    if not value_cols:
        value_cols = [c for c in df.columns if c not in [ts_col, comp_col] and c not in ["rr", "sr", "cnt", "mrt"]]
    if not value_cols:
        return pd.DataFrame(columns=["ts_s", "component", "metric", "value"])

    out = df[[ts_col, comp_col] + value_cols].copy()
    out = out.rename(columns={ts_col: "ts", comp_col: "component"})
    out["ts_s"] = _ts_to_seconds(out["ts"])
    out = out.dropna(subset=["ts_s", "component"])
    out["component"] = out["component"].astype(str)
    melted = out.melt(id_vars=["ts_s", "component"], value_vars=value_cols, var_name="metric", value_name="value")
    melted["value"] = pd.to_numeric(melted["value"], errors="coerce")
    melted = melted.dropna(subset=["value"])
    melted["metric"] = melted["metric"].astype(str)
    return melted[["ts_s", "component", "metric", "value"]]


@lru_cache(maxsize=64)
def _normalize_metric_file_cached(path: str) -> pd.DataFrame:
    return _normalize_metric_file(path)


def _metric_component_scores(
    metric_dir: str, start_s: int, end_s: int, top_k_metrics: int = 8
) -> Tuple[Dict[str, float], Dict[str, str], Dict[str, str], Dict[str, List[str]]]:
    paths = [os.path.join(metric_dir, p) for p in os.listdir(metric_dir) if p.endswith(".csv")]
    total: Dict[str, float] = {}
    peak_time: Dict[str, str] = {}
    first_time: Dict[str, str] = {}
    top_metrics: Dict[str, List[str]] = {}

    for p in paths:
        try:
            long = _normalize_metric_file_cached(p)
        except Exception:
            continue
        if long.empty:
            continue
        # Robust deviation scoring: (value - median) / scale, where scale is the
        # metric's own IQR (p75-p25) normally, but falls back to the metric's own
        # historical "big excursion" size (p99 - median) when the IQR is degenerate
        # (near-zero). A plain p95-ratio with a flat epsilon fallback (the old
        # approach) makes near-always-zero counters (e.g. pgmajfault, which can be
        # 0 at both p50 and p95 for a given component) blow up to the max clipped
        # score on ANY nonzero blip, letting them dominate top_metrics regardless
        # of whether that blip is actually large relative to the metric's own
        # historical spikes. Falling back to p99-median instead of a flat 1.0
        # keeps the scale tied to what "big" actually looks like for that metric.
        # Single vectorized multi-quantile groupby (fast) instead of four separate
        # per-group Python lambdas (which is materially slower on large files).
        qs = long.groupby(["component", "metric"])["value"].quantile([0.25, 0.5, 0.75, 0.99]).unstack()
        qs.columns = ["p25", "median", "p75", "p99"]
        baseline = qs.reset_index()
        baseline["iqr"] = (baseline["p75"] - baseline["p25"]).abs()
        baseline["fallback_scale"] = (baseline["p99"] - baseline["median"]).abs()
        eps = 1e-6
        degenerate = baseline["iqr"] <= eps
        baseline["scale"] = baseline["iqr"].where(~degenerate, baseline["fallback_scale"])
        # still-degenerate metrics (constant even at p99, e.g. always exactly 0)
        # get a small absolute floor so they can still register, but not explode.
        baseline["scale"] = baseline["scale"].where(baseline["scale"].abs() > eps, 1.0)

        win = long[(long["ts_s"] >= start_s) & (long["ts_s"] <= end_s)].copy()
        if win.empty:
            continue
        win = win.merge(baseline[["component", "metric", "median", "scale"]], on=["component", "metric"], how="left").dropna(subset=["median", "scale"]).copy()
        win["breach_ratio"] = (win["value"] - win["median"]) / (win["scale"].abs() + eps)
        win["breach_ratio"] = win["breach_ratio"].clip(lower=0.0, upper=10.0)
        win = win[win["breach_ratio"] > 0].copy()
        if win.empty:
            continue

        by_metric = (
            win.groupby(["component", "metric"], as_index=False)["breach_ratio"]
            .sum()
            .sort_values(["component", "breach_ratio"], ascending=[True, False])
        )
        topm = by_metric.groupby("component", as_index=False).head(int(top_k_metrics))
        by_comp = topm.groupby("component", as_index=False)["breach_ratio"].sum()
        for _, r in by_comp.iterrows():
            c = str(r["component"])
            total[c] = total.get(c, 0.0) + float(r["breach_ratio"])

        win["minute"] = (win["ts_s"] // 60) * 60
        for c, g in win.groupby("component"):
            m = g.groupby("minute", as_index=False)["breach_ratio"].sum().sort_values("breach_ratio", ascending=False)
            if not m.empty and str(c) not in peak_time:
                peak_s = int(m.iloc[0]["minute"])
                peak_time[str(c)] = pd.to_datetime(peak_s, unit="s", utc=True).tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M:%S")
            if not m.empty and str(c) not in first_time:
                ms = g.groupby("minute", as_index=False)["breach_ratio"].sum().sort_values("minute")
                mx = float(ms["breach_ratio"].max()) if not ms.empty else 0.0
                if mx > 0:
                    thr = 0.30 * mx
                    cand = ms[ms["breach_ratio"] >= thr]
                    if not cand.empty:
                        first_s = int(cand.iloc[0]["minute"])
                        first_time[str(c)] = pd.to_datetime(first_s, unit="s", utc=True).tz_convert("Asia/Shanghai").strftime("%Y-%m-%d %H:%M:%S")
            mt = (
                g.groupby("metric", as_index=False)["breach_ratio"]
                .sum()
                .sort_values("breach_ratio", ascending=False)
                .head(top_k_metrics)["metric"]
                .astype(str)
                .tolist()
            )
            if mt and str(c) not in top_metrics:
                top_metrics[str(c)] = mt

    return total, peak_time, first_time, top_metrics


def _trace_component_scores(
    trace_path: str,
    start_s: int,
    end_s: int,
    dataset: str = "",
    date_dir: str = "",
) -> Dict[str, float]:
    if not os.path.exists(trace_path):
        return {}
    if dataset and date_dir:
        try:
            cached = TelemetryCache.get_trace_minute_p95(dataset, date_dir, trace_path)
            if not cached.empty:
                start_minute = int((int(start_s) // 60) * 60)
                end_minute = int((int(end_s) // 60) * 60)
                win = cached[
                    (cached["minute"] >= start_minute)
                    & (cached["minute"] <= end_minute)
                    & (cached["component"] != "__all__")
                ].copy()
                if not win.empty:
                    p95 = win.groupby("component")["p95"].quantile(0.95)
                    baseline = float(p95.median()) if not p95.empty else 0.0
                    if baseline > 0:
                        out = ((p95 / baseline) - 1.0).clip(lower=0.0)
                        return {str(k): float(v) for k, v in out.items()}
                return {}
        except Exception:
            pass
    df = pd.read_csv(trace_path, low_memory=False)
    if df.empty or "cmdb_id" not in df.columns:
        return {}
    ts_col = "timestamp" if "timestamp" in df.columns else ("startTime" if "startTime" in df.columns else None)
    dur_col = "duration" if "duration" in df.columns else ("elapsedTime" if "elapsedTime" in df.columns else None)
    if ts_col is None or dur_col is None:
        return {}
    df = df[[ts_col, "cmdb_id", dur_col]].copy()
    df["ts_s"] = _ts_to_seconds(df[ts_col])
    df["cmdb_id"] = df["cmdb_id"].astype(str)
    df["dur"] = pd.to_numeric(df[dur_col], errors="coerce")
    df = df.dropna(subset=["ts_s", "cmdb_id", "dur"])
    df = df[(df["ts_s"] >= start_s) & (df["ts_s"] <= end_s)].copy()
    if df.empty:
        return {}
    p95 = df.groupby("cmdb_id")["dur"].quantile(0.95)
    baseline = float(p95.median()) if not p95.empty else 0.0
    if baseline <= 0:
        return {}
    out = ((p95 / baseline) - 1.0).clip(lower=0.0)
    return {str(k): float(v) for k, v in out.items()}


def _select_failure_minute_from_p95(p95: pd.Series, start_s: int) -> int:
    p95 = p95.sort_index()
    if p95.empty:
        return int((start_s // 60) * 60)
    baseline = float(p95.median())
    diff = p95.diff().fillna(0.0)
    thr_level = baseline * 1.2
    if baseline > 0:
        mx = float(p95.max())
        if mx > 0:
            strong = p95[p95 >= max(thr_level, 0.8 * mx)]
            if not strong.empty:
                return int(strong.index[0])
    thr_jump = max(1.0, baseline * 0.1)
    candidates = p95[(p95 >= thr_level) & (diff >= thr_jump)]
    if not candidates.empty:
        return int(candidates.index[0])
    return int(p95.sort_values(ascending=False).index[0])


def _estimate_failure_time_from_trace(
    trace_path: str,
    start_s: int,
    end_s: int,
    dataset: str = "",
    date_dir: str = "",
) -> int:
    if not os.path.exists(trace_path):
        return int((start_s // 60) * 60)
    if dataset and date_dir:
        try:
            cached = TelemetryCache.get_trace_minute_p95(dataset, date_dir, trace_path)
            if not cached.empty:
                start_minute = int((int(start_s) // 60) * 60)
                end_minute = int((int(end_s) // 60) * 60)
                win = cached[
                    (cached["minute"] >= start_minute)
                    & (cached["minute"] <= end_minute)
                    & (cached["component"] == "__all__")
                ].copy()
                if not win.empty:
                    p95 = win.set_index("minute")["p95"]
                    return _select_failure_minute_from_p95(p95, start_s)
                return int((start_s // 60) * 60)
        except Exception:
            pass
    df = pd.read_csv(trace_path, low_memory=False)
    if df.empty:
        return int((start_s // 60) * 60)
    ts_col = "timestamp" if "timestamp" in df.columns else ("startTime" if "startTime" in df.columns else None)
    dur_col = "duration" if "duration" in df.columns else ("elapsedTime" if "elapsedTime" in df.columns else None)
    if ts_col is None or dur_col is None:
        return int((start_s // 60) * 60)
    df = df[[ts_col, dur_col]].copy()
    df["ts_s"] = _ts_to_seconds(df[ts_col])
    df["dur"] = pd.to_numeric(df[dur_col], errors="coerce")
    df = df.dropna(subset=["ts_s", "dur"])
    df = df[(df["ts_s"] >= start_s) & (df["ts_s"] <= end_s)].copy()
    if df.empty:
        return int((start_s // 60) * 60)
    df["minute"] = (df["ts_s"] // 60) * 60
    p95 = df.groupby("minute")["dur"].quantile(0.95).sort_index()
    return _select_failure_minute_from_p95(p95, start_s)

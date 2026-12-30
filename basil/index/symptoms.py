"""Log and trace symptoms of the query window versus a local baseline (0.5-3 h before and after it)."""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

import basil.index.metrics as eb

def load_mapping(ds):
    p = os.path.join("configs/reason_mapping", ds.replace("/", "_") + ".json")
    return json.load(open(p))["mapping"]


def owner_of(c, t):
    if t == "pod": return re.sub(r"^node-\d+\.", "", c)
    if t == "mesh": return c.split(".")[0]
    return c


def matched(z, R, ds, cache):
    if R not in cache:
        cache[R] = np.array([bool(eb._metric_matches_reason(m, R, ds)) for m in z.metric], dtype=bool)
    return cache[R]


def hypotheses(ds, z, mapping, mcache):
    """{(component, reason): dict(strength, dom, prank, onset)} for every reason and its applicable peer groups."""
    out = {}
    for R, spec in mapping.items():
        types = set(spec.get("entity_types") or [])
        zz = z[matched(z, R, ds, mcache)]
        if not len(zz): continue
        groups = []
        for t, g in zz.groupby("etype"):
            if types and t not in types: continue
            groups.append((t, g.groupby("owner").agg(v=("z", "max"), onset=("onset", "min"))))
            if ds.startswith("Market") and t == "pod":  # service level = best replica
                sv = g.assign(svc=g.owner.str.replace(r"-\d+$", "", regex=True)).groupby("svc").agg(v=("z", "max"), onset=("onset", "min"))
                groups.append(("service", sv))
        for t, tab in groups:
            tab = tab.sort_values("v", ascending=False)
            vals = tab.v.to_numpy()
            for i, (o, row) in enumerate(tab.iterrows()):
                other = np.delete(vals, i).max() if len(vals) > 1 else 0.0
                rank = 1 + int((vals > row.v).sum())
                out[(o, R)] = dict(v=float(row.v), dom=float(row.v / (other + 1e-6)) if row.v > 0 else 0.0,
                                   prank=rank, n=len(vals), onset=row.onset)
    return out


_RAWT = {}


def _raw_tables(ds, dd):
    k = (ds, dd)
    if k not in _RAWT:
        base = os.path.join("cache/raw_evidence", ds.replace("/", "_"))
        lg = os.path.join(base, f"{dd}_log.pkl"); tr = os.path.join(base, f"{dd}_trace.pkl")
        _RAWT[k] = (pd.read_pickle(lg) if os.path.exists(lg) else None, pd.read_pickle(tr) if os.path.exists(tr) else None)
    return _RAWT[k]


def raw_scores(ds, dd, S, E):
    """Peer-comparable raw-evidence abnormality per cmdb id (logs: new/bursting templates; traces: errors, latency,
    slow calls, volume change), window vs. a local baseline 0.5-3 h around it. Same rules as the agent cards."""
    lg, tr = _raw_tables(ds, dd)
    w0, w1 = S - 60, E
    nw = max(1.0, (w1 - w0) / 60.0 + 1)
    def is_base(m): return ((m >= S - 3 * 3600) & (m < S - 1800)) | ((m > E + 1800) & (m <= E + 3 * 3600))
    out = {}
    if lg is not None and len(lg):
        W = lg[(lg.minute >= w0) & (lg.minute <= w1)]; B = lg[is_base(lg.minute)]
        nb = max(1.0, float(lg.minute[is_base(lg.minute)].nunique()))
        cw = W.groupby(["cmdb_id", "src", "template"])["count"].sum()
        cb = B.groupby(["cmdb_id", "src", "template"])["count"].sum().reindex(cw.index).fillna(0.0)
        ratio = (cw / nw + 0.05) / (cb / nb + 0.05)
        ok = (cw >= 3) & ((cb == 0) | (ratio >= 3))
        sc = (np.log1p(cw) * np.log1p(ratio))[ok]
        if len(sc):
            for c, v in sc.groupby(level=0).max().items(): out[str(c)] = out.get(str(c), 0.0) + float(v)
    if tr is not None and len(tr):
        W = tr[(tr.minute >= w0) & (tr.minute <= w1)].groupby(["cmdb_id", "kind"])[["n", "err", "dur_sum", "slow"]].sum()
        B = tr[is_base(tr.minute)].groupby(["cmdb_id", "kind"])[["n", "err", "dur_sum", "slow"]].sum().reindex(W.index).fillna(0.0)
        nb = max(1.0, float(tr.minute[is_base(tr.minute)].nunique()))
        er_w = W.err / W.n.clip(lower=1); er_b = B.err / B.n.clip(lower=1)
        d_w = W.dur_sum / W.n.clip(lower=1); d_b = B.dur_sum / B.n.clip(lower=1)
        sl_w = W.slow / W.n.clip(lower=1); sl_b = B.slow / B.n.clip(lower=1)
        rt = (W.n / nw) / ((B.n / nb).replace(0, np.nan))
        sev = pd.Series(0.0, index=W.index)
        sev += np.where((er_w > 0.01) & (er_w > 3 * er_b), 3 * er_w / np.maximum(er_b, 0.001), 0.0)
        lat = (d_w / d_b.replace(0, np.nan)).fillna(0.0)
        sev += np.where(lat >= 1.5, lat, 0.0)
        sev += np.where((sl_w > 0.05) & (sl_w > 3 * np.maximum(sl_b, 0.005)), sl_w / np.maximum(sl_b, 0.005), 0.0)
        sev += np.where(rt.notna() & ((rt < 0.5) | (rt > 2)), 1.0, 0.0)
        sev = np.log1p(sev)
        for c, v in sev.groupby(level=0).max().items():
            if v > 0: out[str(c)] = out.get(str(c), 0.0) + float(v)
    return out


_ERRW = re.compile(r"error|fail|exception|timeout|timed out|refused|reset|unavailable|killed|oom|out of memory|denied|abort|panic|fatal|\\[status [45]\\d\\d|flags (?!-)", re.I)


def typed_raw(ds, dd, S, E):
    """cmdb id -> observed symptom strengths (window vs local baseline), one value per generic symptom dimension:
    call_latency, call_errors, volume_drop_or_gap, log_anomaly (+ log_errors). Same baseline as the evidence cards."""
    lg, tr = _raw_tables(ds, dd)
    w0, w1 = S - 60, E
    nw = max(1.0, (w1 - w0) / 60.0 + 1)
    def is_base(m): return ((m >= S - 3 * 3600) & (m < S - 1800)) | ((m > E + 1800) & (m <= E + 3 * 3600))
    out = {}
    def put(c, k, v):
        d_ = out.setdefault(str(c), {}); d_[k] = max(d_.get(k, 0.0), float(v))
    if tr is not None and len(tr):
        nb = max(1.0, float(tr.minute[is_base(tr.minute)].nunique()))
        W = tr[(tr.minute >= w0) & (tr.minute <= w1)].groupby(["cmdb_id", "kind"])[["n", "err", "dur_sum", "slow"]].sum()
        B = tr[is_base(tr.minute)].groupby(["cmdb_id", "kind"])[["n", "err", "dur_sum", "slow"]].sum()
        J = W.join(B, rsuffix="_b", how="outer").fillna(0.0)
        lat = (J.dur_sum / J.n.clip(lower=1)) / (J.dur_sum_b / J.n_b.clip(lower=1)).replace(0, np.nan)
        slow = J.slow / J.n.clip(lower=1) - J.slow_b / J.n_b.clip(lower=1)
        err = J.err / J.n.clip(lower=1) - J.err_b / J.n_b.clip(lower=1)
        vol = (J.n / nw) / (J.n_b / nb).replace(0, np.nan)
        for (c, k), v in np.log(lat.clip(lower=1e-3)).fillna(0).clip(lower=0).items(): put(c, "call_latency", v)
        for (c, k), v in (slow.clip(lower=0) * 5).items(): put(c, "call_latency", v)
        for (c, k), v in (err.clip(lower=0) * 20).items(): put(c, "call_errors", v)
        for (c, k), v in (-np.log(vol.clip(lower=1e-3))).fillna(0).clip(lower=0).items(): put(c, "volume_drop_or_gap", v)
    if lg is not None and len(lg):
        nb = max(1.0, float(lg.minute[is_base(lg.minute)].nunique()))
        W = lg[(lg.minute >= w0) & (lg.minute <= w1)]; B = lg[is_base(lg.minute)]
        cw = W.groupby(["cmdb_id", "src", "template"])["count"].sum()
        cb = B.groupby(["cmdb_id", "src", "template"])["count"].sum().reindex(cw.index).fillna(0.0)
        ratio = (cw / nw + 0.05) / (cb / nb + 0.05)
        ok = (cw >= 3) & ((cb == 0) | (ratio >= 3))
        sc = (np.log1p(cw) * np.log1p(ratio))[ok]
        if len(sc):
            for c, v in sc.groupby(level=0).sum().items(): put(c, "log_anomaly", np.log1p(v))
            errm = np.array([bool(_ERRW.search(str(t))) for t in sc.index.get_level_values(2)])
            if errm.any():
                for c, v in sc[errm].groupby(level=0).sum().items(): put(c, "log_errors", np.log1p(v))
                for c, v in sc[errm].groupby(level=0).sum().items(): put(c, "call_errors", np.log1p(v) / 2)
        # total log volume drop (process killed -> logs stop)
        tw = W.groupby("cmdb_id")["count"].sum() / nw; tb = B.groupby("cmdb_id")["count"].sum() / nb
        drop = -np.log(((tw.reindex(tb.index).fillna(0) + 0.1) / (tb + 0.1)).clip(lower=1e-3))
        for c, v in drop.clip(lower=0).items(): put(c, "volume_drop_or_gap", v)
    return out


def raw_onsets(ds, dd, S, E):
    """cmdb id -> first minute in the window with abnormal raw evidence (unusual log template or abnormal trace minute)."""
    lg, tr = _raw_tables(ds, dd)
    w0, w1 = S - 60, E
    nw = max(1.0, (w1 - w0) / 60.0 + 1)
    def is_base(m): return ((m >= S - 3 * 3600) & (m < S - 1800)) | ((m > E + 1800) & (m <= E + 3 * 3600))
    out = {}
    if lg is not None and len(lg):
        W = lg[(lg.minute >= w0) & (lg.minute <= w1)]; B = lg[is_base(lg.minute)]
        nb = max(1.0, float(lg.minute[is_base(lg.minute)].nunique()))
        cw = W.groupby(["cmdb_id", "src", "template"])["count"].sum()
        cb = B.groupby(["cmdb_id", "src", "template"])["count"].sum().reindex(cw.index).fillna(0.0)
        ratio = (cw / nw + 0.05) / (cb / nb + 0.05)
        ok = cw[(cw >= 3) & ((cb == 0) | (ratio >= 3))].index
        if len(ok):
            first = W.set_index(["cmdb_id", "src", "template"]).loc[ok].groupby(level=0)["minute"].min()
            for c, m in first.items(): out[str(c)] = min(out.get(str(c), 1e18), float(m))
    if tr is not None and len(tr):
        B = tr[is_base(tr.minute)].groupby(["cmdb_id", "kind"])[["n", "err", "slow"]].sum()
        er_b = (B.err / B.n.clip(lower=1)); sl_b = (B.slow / B.n.clip(lower=1))
        W = tr[(tr.minute >= w0) & (tr.minute <= w1)].copy()
        if len(W):
            W = W.join(er_b.rename("er_b"), on=["cmdb_id", "kind"]).join(sl_b.rename("sl_b"), on=["cmdb_id", "kind"]).fillna({"er_b": 0.0, "sl_b": 0.0})
            er = W.err / W.n.clip(lower=1); sl = W.slow / W.n.clip(lower=1)
            ab = W[((er > 0.01) & (er > 3 * W.er_b)) | ((sl > 0.05) & (sl > 3 * W.sl_b.clip(lower=0.005)))]
            for c, m in ab.groupby("cmdb_id").minute.min().items(): out[str(c)] = min(out.get(str(c), 1e18), float(m))
    return out


def require_index(ds):
    """Stop with a clear message if the raw log/trace index was not built; a missing file would silently drop evidence."""
    d = os.path.join("cache/raw_evidence", ds.replace("/", "_"))
    days = {f.rsplit("_", 1)[0] for f in os.listdir(d) if f.endswith(".pkl")} if os.path.isdir(d) else set()
    lost = [f"{day}_{kind}.pkl" for day in sorted(days) for kind in ("log", "trace", "fine") if not os.path.exists(os.path.join(d, f"{day}_{kind}.pkl"))]
    if not days or lost:
        raise SystemExit(f"Evidence index incomplete in {d} ({'missing ' + ', '.join(lost[:5]) if lost else 'nothing built'}). "
                         f"Run first: python -m basil.index.build {ds}")

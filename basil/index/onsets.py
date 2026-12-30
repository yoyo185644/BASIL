"""Per-component onset estimates for a query window (label-free).

The old index stored, per component, the first minute any metric crossed z>=3 against the full-day baseline.  That is
dominated by metrics that are already off-baseline before the incident and lands ~10 min too early.  Here every
component gets several onset estimates, each a different, principled reading of "when did this component change":

  local   onset of the component's strongest *local* change: baseline = [S-60m, S-5m] (median / MAD), the metric must be
          normal at the window start, first sustained |z_local|>=3 (2 of 3 samples); time = midpoint between the last
          normal and the first abnormal sample (the change happened somewhere in that sampling gap)
  cp      single change point with the largest standardized mean shift (CUSUM statistic) over [S-30m, E], located
          inside the window
  trace   first sustained abnormal 10-s trace bucket (error rate, latency, or volume collapse vs. [S-3h, S-30m])
  raw     first minute with an unusual log template or abnormal trace minute (rescore_eval.raw_onsets)

  component_onsets(ds, dd, S, E, owners=None) -> {owner: {kind: (epoch_s, strength)}}
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

import basil.index.metrics as eb
from basil.index.entities import entity_type
from basil.index.symptoms import owner_of, raw_onsets

_FINE: dict = {}


def _first_sustained(ts, flag, need=2, look=3):
    for i in range(len(flag)):
        if flag[i] and flag[i:i + look].sum() >= min(need, len(flag) - i):
            return i
    return None


def _aliases(ds, c):
    s = {c}
    if ds.startswith("Market"):
        s |= {re.sub(r"-\d+$", "", c), re.sub(r"2?-\d+$", "", c)}
    return s


def _put(out, ds, owner, kind, t, strength):
    for n in _aliases(ds, str(owner)):
        cur = out.setdefault(n, {}).get(kind)
        if cur is None or strength > cur[1]:
            out[n][kind] = (float(t), float(strength))


def component_onsets(ds: str, dd: str, S: int, E: int) -> dict:
    out: dict = {}
    ml = eb._metric_long_cached(ds, dd)
    w = eb._rows(ml, None, S - 3600, E)
    if len(w):
        w = w.sort_values("ts_s")
        w = w.assign(etype=w.component.map(lambda c: entity_type(c, ds)))
        w = w.assign(owner=[owner_of(c, t) for c, t in zip(w.component, w.etype)])
        for (comp, met), g in w.groupby(["component", "metric"], sort=False):
            ts = g.ts_s.to_numpy(); v = g.value.to_numpy().astype(float)
            owner = g.owner.iloc[0]
            if len(v) < 6 or not np.isfinite(v).all():
                v = np.nan_to_num(v)
            lb = (ts >= S - 3600) & (ts < S - 300)
            if lb.sum() < 3:
                lb = ts < S
            win = ts >= S
            if lb.sum() >= 3 and win.any():
                med = np.median(v[lb]); mad = np.median(np.abs(v[lb] - med)) * 1.4826
                zl = np.abs(v - med) / max(mad, 0.05 * abs(med), 1e-6)
                idx = np.where(win)[0]
                if zl[idx[0]] < 3:
                    k = _first_sustained(ts[idx], zl[idx] >= 3)
                    if k is not None:
                        j = idx[k]
                        t = (ts[j - 1] + ts[j]) / 2 if j > 0 else ts[j]
                        _put(out, ds, owner, "local", t, float(np.max(zl[idx])))
            # change point over [S-30m, E]
            m = ts >= S - 1800
            tv, vv = ts[m], v[m]
            n = len(vv)
            if n >= 6 and np.std(vv) > 0:
                cs = np.cumsum(vv); tot = cs[-1]
                k = np.arange(1, n)
                stat = np.abs(cs[:-1] / k - (tot - cs[:-1]) / (n - k)) / (np.std(vv) + 1e-9) * np.sqrt(k * (n - k) / n)
                ok = (tv[1:] >= S) & (tv[1:] <= E)
                if ok.any():
                    stat = np.where(ok, stat, -1); b = int(np.argmax(stat))
                    _put(out, ds, owner, "cp", (tv[b] + tv[b + 1]) / 2, float(stat[b]))
    # 10-s trace buckets
    fp = os.path.join("cache/raw_evidence", ds.replace("/", "_"), f"{dd}_fine.pkl")
    if fp not in _FINE:
        _FINE.clear(); _FINE[fp] = pd.read_pickle(fp) if os.path.exists(fp) else None
    fine = _FINE[fp]
    if fine is not None and len(fine):
        f = fine[(fine.b >= S - 3 * 3600) & (fine.b <= E)]
        for c, g0 in f.groupby(f.cmdb_id.astype(str)):
            g = g0.groupby("b")[["n", "err", "dur_sum"]].sum().sort_index()
            bb = g[(g.index >= S - 3 * 3600) & (g.index < S - 1800)]
            if len(bb) < 6:
                continue
            er_b = bb.err.sum() / max(bb.n.sum(), 1); du_b = bb.dur_sum.sum() / max(bb.n.sum(), 1); n_b = bb.n.mean()
            W = g[(g.index >= S - 600) & (g.index <= E)]
            if not len(W):
                continue
            er = W.err / W.n.clip(lower=1); du = W.dur_sum / W.n.clip(lower=1)
            sev = np.maximum.reduce([(er / max(0.01, 3 * er_b)).to_numpy(), (du / (2 * max(du_b, 1e-9))).to_numpy(),
                                     ((0.3 * n_b) / W.n.clip(lower=1)).to_numpy()])
            k = _first_sustained(W.index.to_numpy(), sev >= 1)
            if k is not None:
                _put(out, ds, c, "trace", W.index[k], float(sev.max()))
    for c, t in raw_onsets(ds, dd, S, E).items():
        _put(out, ds, c, "raw", t, 1.0)
    return out

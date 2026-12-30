"""The evidence view an agent queries for one incident window (no LLM, no labels).

Built once per query window from the evidence index:
  * per component / metric: value before (median of [S-60m, S-5m]) and peak deviation in the window, local change
    z = |peak - before| / scale, specificity versus peer components, and the local onset (basil.index.onsets)
  * per component: onset estimates (local change, change point, 10-s trace, raw log/trace), trace symptom strengths
    (latency, errors, volume drop), bursting log templates with a sample line
  * the ranked candidates of the screening stage (basil.screening) as a starting point -- shown, never enforced

Tool outputs (compact text): overview(), component(name), timeline(start, end).
"""
from __future__ import annotations

import json
import re
import time
from functools import lru_cache

import numpy as np
import pandas as pd

import basil.index.metrics as eb
from basil.index.entities import entity_type
from basil.index.onsets import component_onsets
from basil.index.symptoms import _raw_tables, owner_of, typed_raw

FIELD = {"t": "root cause occurrence datetime", "c": "root cause component", "r": "root cause reason"}

# event-like KPIs: connection states, errors, drops, retransmissions, restarts ...
_EVENT_RE = (r"(?i)(wait|close|fin[-_]|syn|estab|conn|err|fail|drop|retrans|reset|timeout|restart|kill|oom|zombie|abort|"
             r"reject|refus|loss|corrupt|discard|exception|terminat|crash|deadlock)")


@lru_cache(maxsize=None)
def clock_offset(ds: str) -> float:
    """Median lag (s) between trace onsets and metric co-onset starts of one system; 0 when it is not calibrated."""
    with open("configs/clock_offsets.json", encoding="utf-8") as fh:
        return float((json.load(fh).get(ds) or {}).get("offset_s", 0.0))


_P99: dict = {}
_SORT: dict = {}


def _day_sorted(ds, dd, ml):
    """(component, metric) -> sorted full-day values (cached per day)."""
    key = (ds, dd)
    if key not in _SORT:
        _SORT.clear()
        _SORT[key] = {k: np.sort(g.to_numpy(dtype=float)) for k, g in ml.groupby(["component", "metric"])["value"]}
    return _SORT[key]


def _fmt_t(ts, tz):
    if ts is None or (isinstance(ts, float) and not np.isfinite(ts)):
        return "-"
    return pd.Timestamp(int(round(ts)), unit="s", tz="UTC").tz_convert(tz).strftime("%H:%M:%S")


def _num(x):
    x = float(x)
    if abs(x) >= 1e5 or (abs(x) < 1e-2 and x != 0):
        return f"{x:.3g}"
    return f"{x:.2f}".rstrip("0").rstrip(".")


class IndexView:
    """All evidence for one query window, precomputed (label-free)."""

    def __init__(self, ds: str, instruction: str, mapping: dict, screening_pool: list):
        t0 = time.time()
        self.ds, self.mapping = ds, mapping
        dd, s, e = eb.parse_time_window_generic(instruction)
        self.dd = eb.resolve_date_dir(ds, dd)
        self.tz = s.tz
        self.S, self.E = int(s.tz_convert("UTC").timestamp()), int(e.tz_convert("UTC").timestamp())
        self.win_txt = f"{s.strftime('%Y-%m-%d %H:%M')} - {e.strftime('%H:%M')} (UTC+8)"
        self._metrics()
        self.onsets = component_onsets(ds, self.dd, self.S, self.E)
        self.typed = {}
        for c, d in typed_raw(ds, self.dd, self.S, self.E).items():
            self.typed[str(c)] = d
        self._logs()
        self.prior = screening_pool   # ranked candidates from the screening stage: shown to the agent, never enforced
        self.build_seconds = time.time() - t0

    # ---- evidence ----
    def _metrics(self):
        ds, S, E = self.ds, self.S, self.E
        ml = eb._metric_long_cached(ds, self.dd); base = eb._metric_baseline_stats_cached(ds, self.dd)
        w = eb._rows(ml, None, S - 3600, E)
        key = (ds, self.dd)
        if key not in _P99:  # day-level "big excursion" size per metric: keeps z finite for flat-zero metrics
            _P99.clear()
            q = ml.groupby(["component", "metric"])["value"].quantile([0.5, 0.99]).unstack()
            q.columns = ["p50", "p99"]
            _P99[key] = (q["p99"] - q["p50"]).abs().rename("exc").reset_index()
        w = w.merge(base[["component", "metric", "iqr"]], on=["component", "metric"], how="left")
        w = w.merge(_P99[key], on=["component", "metric"], how="left")
        w = w.assign(etype=w.component.map(lambda c: entity_type(c, ds)))
        if ds.startswith("Market"):  # mesh: keep destination edges, attributed to the destination pod
            keep = w.etype.isin(["pod", "node"]) | ((w.etype == "mesh") & w.component.str.contains(r"\.destination\.", regex=True))
            w = w[keep]
        w = w.assign(owner=[owner_of(c, t) for c, t in zip(w.component, w.etype)]).sort_values("ts_s")
        rows, allz = [], []
        for (comp, met), g in w.groupby(["component", "metric"], sort=False):
            ts = g.ts_s.to_numpy(); v = g.value.to_numpy().astype(float)
            lb = (ts >= S - 3600) & (ts < S - 300)
            inw = (ts >= S) & (ts <= E)
            if lb.sum() < 3 or not inw.any():
                continue
            med = float(np.median(v[lb])); mad = float(np.median(np.abs(v[lb] - med)) * 1.4826)
            iqr = float(abs(g.iqr.iloc[0])) if pd.notna(g.iqr.iloc[0]) else 0.0
            exc = float(g.exc.iloc[0]) if pd.notna(g.exc.iloc[0]) else 0.0
            scale = max(mad, 0.5 * iqr, 0.25 * exc, 0.05 * abs(med), 1e-6)
            dev = v[inw] - med; k = int(np.argmax(np.abs(dev)))
            z = abs(dev[k]) / scale
            if z < 1:
                allz.append((g.etype.iloc[0], met, g.owner.iloc[0], float(min(z, 99))))
                continue
            idx = np.where(inw)[0]; zz = np.abs(v[idx] - med) / scale
            on = None
            if zz[0] < 3:
                for i in range(len(zz)):
                    if zz[i] >= 3 and (zz[i:i + 3] >= 3).sum() >= min(2, len(zz) - i):
                        j = idx[i]; on = (ts[j - 1] + ts[j]) / 2 if j > 0 else ts[j]; break
            allz.append((g.etype.iloc[0], met, g.owner.iloc[0], float(min(z, 99))))
            rows.append((g.owner.iloc[0], comp, met, med, float(v[inw][k]), float(min(z, 99)), on, bool(zz[0] >= 3), g.etype.iloc[0], mad))
        M = pd.DataFrame(rows, columns=["owner", "component", "metric", "before", "peak", "z", "onset", "at_start", "etype", "lb_mad"])
        # specificity: discount changes that peers of the same type show too (common-mode load shifts, shared infra)
        A = pd.DataFrame(allz, columns=["etype", "metric", "owner", "z"]).groupby(["etype", "metric", "owner"]).z.max().reset_index()
        pz = {}
        for (et, met), g in A.groupby(["etype", "metric"]):
            vals = g.z.to_numpy(); own = g.owner.to_numpy()
            for i, o in enumerate(own):  # median over the OTHER components of the same type (0 if none)
                pz[(et, met, o)] = float(np.median(np.delete(vals, i))) if len(vals) > 1 else 0.0
        M["peer_z"] = [pz.get((e, m_, o), 0.0) for e, m_, o in zip(M.etype, M.metric, M.owner)]
        M["spec_z"] = M.z / (1.0 + M.peer_z)
        # tail-probability surprise: how rare is the window's peak value within the metric's own full day
        # (scale-free, comparable across metric types, no saturation); specificity = rarity relative to peers
        srt = _day_sorted(ds, self.dd, ml)
        def p_tail(c, m_, peak, before):
            arr = srt.get((c, m_))
            if arr is None or not len(arr):
                return 1.0
            n = len(arr)
            k = n - np.searchsorted(arr, peak, side="left") if peak >= before else np.searchsorted(arr, peak, side="right")
            return max(k, 1) / n
        M["p"] = [p_tail(c, m_, pk, bf) for c, m_, pk, bf in zip(M.component, M.metric, M.peak, M.before)]
        M["sur"] = -np.log10(M.p)
        Ap = M.groupby(["etype", "metric"]).sur
        ps = {}
        for (et, met), g in M.groupby(["etype", "metric"]):
            vals = g.sur.to_numpy(); own = g.owner.to_numpy()
            for i, o in enumerate(own):
                ps[(et, met, o)] = float(np.median(np.delete(vals, i))) if len(vals) > 1 else 0.0
        M["peer_sur"] = [ps.get((e, m_, o), 0.0) for e, m_, o in zip(M.etype, M.metric, M.owner)]
        M["spec_sur"] = np.minimum(10 ** (M.sur - M.peer_sur).clip(lower=0), 999.0)   # x times rarer than peers
        # component level (ranking, "specific" counts, overview): rarity vs peers -- comparable across components;
        # within a component (reasons, fault KPI): magnitude-based specificity
        M["spec"] = M.spec_sur
        self.M = M[M.z >= 3].reset_index(drop=True)

    def _logs(self):
        lg, _tr = _raw_tables(self.ds, self.dd)
        self.logs = {}
        if lg is None or not len(lg):
            return
        S, E = self.S, self.E
        isb = ((lg.minute >= S - 3 * 3600) & (lg.minute < S - 1800)) | ((lg.minute > E + 1800) & (lg.minute <= E + 3 * 3600))
        W = lg[(lg.minute >= S - 60) & (lg.minute <= E)]; B = lg[isb]
        nw = max(1.0, (E - S + 60) / 60.0); nb = max(1.0, float(lg.minute[isb].nunique()))
        cw = W.groupby(["cmdb_id", "src", "template"])["count"].sum()
        cb = B.groupby(["cmdb_id", "src", "template"])["count"].sum().reindex(cw.index).fillna(0.0)
        ratio = (cw / nw + 0.05) / (cb / nb + 0.05)
        ok = (cw >= 3) & ((cb == 0) | (ratio >= 3))
        if not ok.any():
            return
        sc = (np.log1p(cw) * np.log1p(ratio))[ok].sort_values(ascending=False)
        samp = W.groupby(["cmdb_id", "src", "template"])["sample"].first()
        for (c, src, tpl), v in sc.items():
            lst = self.logs.setdefault(str(c), [])
            if len(lst) < 3:
                lst.append((int(cw[(c, src, tpl)]), int(cb[(c, src, tpl)]), str(samp.get((c, src, tpl), tpl))[:160]))

    # ---- naming ----
    def aliases(self, c):
        s = {c}
        if self.ds.startswith("Market"):
            s |= {re.sub(r"-\d+$", "", c), re.sub(r"2?-\d+$", "", c)}
        return s

    def owners_for(self, name):
        name = str(name).strip()
        owners = set(self.M.owner.astype(str)) | set(self.typed) | set(self.onsets) | set(self.logs)
        hit = [o for o in owners if o == name]
        if not hit:
            hit = sorted(o for o in owners if name in self.aliases(o) and o != name)
        if not hit:
            hit = sorted(o for o in owners if name.lower() in o.lower())[:6]
        return hit

    # ---- tool outputs ----
    def order(self):
        """Component order shown by overview(): strength of the most specific changes."""
        if getattr(self, "_order", None) is None:
            st = self.comp_strength()
            self._order = sorted(st, key=lambda c: -st[c])
        return self._order

    def comp_strength(self):
        st = {}
        if len(self.M):
            for o, g in self.M.groupby("owner"):
                st[str(o)] = float(np.mean(np.log1p(np.sort(g.spec.to_numpy())[::-1][:3])))
        for c, d in self.typed.items():  # bounded: trace/log symptoms add at most ~2 points
            st[c] = st.get(c, 0.0) + 0.5 * sum(min(float(v), 1.0) for v in d.values())
        return st

    def own_onset(self, o):
        """Consensus of the independent onset estimators: the earliest estimate confirmed by another one within 90 s;
        otherwise local change > trace > change point > raw."""
        d = {k: v[0] for k, v in (self.onsets.get(o) or {}).items()}
        if not d:
            return None
        ts = sorted(d.values())
        for t in ts:
            if sum(abs(u - t) <= 90 for u in ts) >= 2:
                return float(t)
        for k in ("local", "trace", "cp", "raw"):
            if k in d:
                return float(d[k])
        return None

    def cluster_onset(self, comp, gap=60):
        """Root-cause time from the component's own evidence: its changed metrics' onsets are grouped into co-onset
        clusters (consecutive onsets <= gap s apart); the time is the start of the cluster with the largest total
        log(1+spec_z) -- a fault moves many of the component's KPIs together, isolated late changes are effects."""
        c = str(comp or "").strip()
        if not c or not len(self.M):
            return None
        o = sorted(set(self.M.owner.astype(str)))
        own = ([x for x in o if x == c] or [x for x in o if re.sub(r"-\d+$", "", x) == c] or [x for x in o if c.lower() in x.lower()])[:3]
        mm = self.M[self.M.owner.isin(own) & self.M.onset.notna()].sort_values("onset")
        if not len(mm):
            return None
        best, cur, cl = None, [], []
        for t, z in zip(mm.onset, mm.spec_z):
            if cur and t - cur[-1][0] > gap:
                cl.append(cur); cur = []
            cur.append((float(t), float(z)))
        cl.append(cur)
        sc = [sum(np.log1p(z) for _, z in c_) for c_ in cl]
        t = cl[int(np.argmax(sc))][0][0]
        # label-free clock alignment: metric onsets live on the sampling grid; shift by the system's median lag
        # between high-resolution trace onsets and metric co-onset starts (configs/clock_offsets.json)
        return t + clock_offset(self.ds)

    def has_top_host(self, k=3):
        """True if a host entity (node that runs pods/containers, identified from the telemetry IDs) is among the top-k
        components of the overview -- the evidence the host-fault note is about."""
        if not len(self.M):
            return False
        hosts = set(self.M[self.M.etype == "node"].owner.astype(str))
        return any(o in hosts for o in self.order()[:k])

    def has_network_event(self):
        """True if some component shows an event-like network counter (connection states, drops, retransmissions, errors
        on a network KPI) jumping from an all-zero baseline -- the evidence the network-fault note is about."""
        if not len(self.M):
            return False
        J = self.M[(self.M.before.abs() < 1e-12) & (self.M.lb_mad < 1e-12) & (~self.M.at_start) & (self.M.spec_z >= 3) & (self.M.peak.abs() > 0)]
        J = J[J.metric.str.contains(_EVENT_RE, regex=True)]
        net = [R_ for R_ in self.mapping if re.search(r"(?i)network|packet|loss|delay|latency|retrans|corrupt", R_)]
        return any(eb._metric_matches_reason(m_, R_, self.ds) for m_ in J.metric for R_ in net)

    def onset_txt(self, o):
        d = self.onsets.get(o) or {}
        parts = [f"{k} {_fmt_t(v[0], self.tz)}" for k, v in sorted(d.items(), key=lambda kv: kv[1][0])]
        return ", ".join(parts) if parts else "-"

    def typed_txt(self, o):
        d = self.typed.get(o) or {}
        bits = []
        if d.get("call_latency", 0) > 0.2: bits.append(f"call latency x{np.exp(min(d['call_latency'], 6)):.1f}")
        if d.get("call_errors", 0) > 0.2: bits.append(f"call errors +{d['call_errors']:.1f}")
        if d.get("volume_drop_or_gap", 0) > 0.3: bits.append(f"volume x{np.exp(-d['volume_drop_or_gap']):.2f}")
        if d.get("log_errors", 0) > 0: bits.append("error logs")
        elif d.get("log_anomaly", 0) > 0: bits.append("unusual logs")
        return ", ".join(bits)

    def overview(self, need, n_roots, top=15):
        L = [f"Window: {self.win_txt}. Required: {', '.join(FIELD[x] for x in need)}; root causes: {n_roots}."]
        if self.prior:
            L.append("BASIL ranking (fast index-based screening, often wrong; a starting point only):")
            seen = []
            for x in self.prior:
                key = tuple(str(x.get(f) or "") for f, n in (("component", "c"), ("reason", "r")) if n in need)
                if "t" in need:
                    key = key + ((str(x.get("datetime") or x.get("first_anomaly_time") or ""))[11:16],)
                if not any(key) or key in seen:
                    continue
                seen.append(key)
                if len(seen) > 6:
                    break
                L.append(f"  {len(seen)}. " + " | ".join(k for k in key if k))
        st = self.comp_strength()
        L.append(f"Most specifically changed components ({min(top, len(st))} of {len(st)}; z = peak change vs. the hour before, spec = z discounted by the same metric's change on peer components):")
        for o in self.order()[:top]:
            mm = self.M[self.M.owner == o].sort_values("spec_z", ascending=False)
            s = f"- {o}"
            if len(mm):
                r = mm.iloc[0]
                # strongest change only: metric-rich hosts must not look stronger just because they have more KPIs
                rs_ = [R_ for R_ in self.mapping if eb._metric_matches_reason(r.metric, R_, self.ds)][:2]
                s += f": top {r.metric} {_num(r.before)}->{_num(r.peak)} (z {r.z:.0f}, spec {r.spec_z:.1f})" + (f" [{', '.join(rs_)}]" if rs_ else "")
            oo = self.own_onset(o)
            if oo:
                s += f"; est. onset {_fmt_t(oo, self.tz)}"
            t = self.typed_txt(o)
            if t:
                s += f"; {t}"
            s += f"; onsets: {self.onset_txt(o)}"
            L.append(s)
        if len(self.M):
            # KPIs that jump from an all-zero, flat baseline: event-like counters (connection states, errors, restarts,
            # drops) appear only when something breaks; a large burst on one component marks where the event started
            J = self.M[(self.M.before.abs() < 1e-12) & (self.M.lb_mad < 1e-12) & (~self.M.at_start) & (self.M.spec_z >= 3) & (self.M.peak.abs() > 0)]
            # only event-like counters (connection states, errors, drops, retransmissions, restarts ...); a rise of
            # traffic / throughput / utilisation from zero is load, not a fault event
            J = J[J.metric.str.contains(_EVENT_RE, regex=True)]
            if len(J):
                J = J.sort_values(["sur", "peak"], ascending=False).drop_duplicates("owner").head(6)
                parts = []
                for _, r in J.iterrows():
                    rs = [R_ for R_ in self.mapping if eb._metric_matches_reason(r.metric, R_, self.ds)][:2]
                    parts.append(f"{r.owner}: {r.metric} 0->{_num(r.peak)}" + (f" at {_fmt_t(r.onset, self.tz)}" if pd.notna(r.onset) else "") + (f" [{', '.join(rs)}]" if rs else ""))
                L.append("Jumps from an all-zero baseline (event-like KPIs; one large burst on a component usually marks the faulty "
                         "component itself, not a victim; compare burst sizes across components): " + "; ".join(parts))
        if self.ds.startswith("Market"):  # replicas of one service changing together -> service-level candidate
            shown = self.order()[:top]
            svc = {}
            for o in shown:
                b = re.sub(r"-\d+$", "", o)
                if b != o and not o.startswith("node-"):
                    svc.setdefault(b, []).append(o)
            multi = {b: v for b, v in svc.items() if len(v) >= 2}
            if multi:
                L.append("Services with several replicas among them (a fault on the whole service is named by the service, e.g. "
                         "'cartservice'): " + "; ".join(f"{b}: {', '.join(v)}" for b, v in multi.items()))
        return "\n".join(L)

    def component(self, name, k=10):
        hit = self.owners_for(name)
        if not hit:
            return f"No evidence for '{name}' in this window (no changed metrics, traces or logs)."
        L = []
        for o in hit[:4]:
            mm = self.M[self.M.owner == o].sort_values("spec_z", ascending=False)
            oo = self.own_onset(o)
            L.append(f"## {o}  (est. onset {_fmt_t(oo, self.tz) if oo else '-'}; onsets: {self.onset_txt(o)})")
            for _, r in mm.head(k).iterrows():
                when = f", from {_fmt_t(r.onset, self.tz)}" if pd.notna(r.onset) else (", already off at window start" if r.at_start else "")
                L.append(f"  {r.metric}: {_num(r.before)} -> {_num(r.peak)} (z {r.z:.0f}, spec {r.spec_z:.1f}{when})")
            t = self.typed_txt(o)
            if t:
                L.append(f"  traces/logs: {t}")
            for cw, cb, smp in self.logs.get(o, []):
                L.append(f"  log x{cw} (base {cb}): {smp}")
            # reasons whose mapped metrics changed on this component (LLM reason->metric mapping, label-free)
            if len(mm):
                rs = []
                for R in self.mapping:
                    zz = [z for m_, z in zip(mm.metric, mm.spec_z) if eb._metric_matches_reason(m_, R, self.ds)]
                    if zz:
                        rs.append((max(zz), len(zz), R))
                if rs:
                    rs.sort(reverse=True)
                    L.append("  reasons whose metrics changed here (by specificity): " + "; ".join(f"{R} (max spec {z:.1f}, {n} metrics)" for z, n, R in rs[:5]))
        if len(hit) > 4:
            L.append(f"(+{len(hit) - 4} more: {', '.join(hit[4:10])})")
        return "\n".join(L)

    def timeline(self, start=None, end=None, top=25):
        def parse(x, dflt):
            if not x:
                return dflt
            try:
                d = pd.Timestamp(self.win_txt[:10] + " " + str(x)[-8:] if len(str(x)) <= 8 else str(x)).tz_localize(self.tz)
                return int(d.tz_convert("UTC").timestamp())
            except Exception:
                return dflt
        a, b = parse(start, self.S - 600), parse(end, self.E)
        ev = []
        for o, d in self.onsets.items():
            for kind, (t, s) in d.items():
                if a <= t <= b:
                    ev.append((t, o, kind))
        ev.sort()
        L = [f"Onsets between {_fmt_t(a, self.tz)} and {_fmt_t(b, self.tz)} (local, cp = change point):"]
        last = None
        for t, o, kind in ev[: top * 3]:
            if (o, kind) == last:
                continue
            L.append(f"  {_fmt_t(t, self.tz)}  {o}  [{kind}]")
            last = (o, kind)
            if len(L) > top:
                break
        return "\n".join(L)

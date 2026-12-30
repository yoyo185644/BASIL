"""Build the raw log / trace part of the evidence index: compact per-component summaries of each day.

  python -m basil.index.build Telecom Bank Market/cloudbed-1 Market/cloudbed-2 [--days 2021_03_04,...] [--force]

Output per day (pickled DataFrames in cache/raw_evidence/<dataset>/):
  <day>_log.pkl    minute, cmdb_id, src, template, count, sample
  <day>_trace.pkl  minute, cmdb_id, kind, n, err, dur_sum, slow
  <day>_fine.pkl   b (10-s bucket), cmdb_id, kind, n, err, dur_sum

IMPORTANT: this is not an index of the full telemetry. Only the time ranges the queries need are processed: each query
window (read from the text of query.csv) plus about 3 h on both sides. A new query outside them needs a rebuild
(--force). No labels are used. Resumable: existing files are skipped. Metrics are read from the original CSV files.
"""
from __future__ import annotations

import argparse
import os
import re
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
OUT_ROOT = "cache/raw_evidence"
CHUNK = 500_000

_ANSI = re.compile(r"\x1b\[[0-9;]*m|\[\d+m")
_UUID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_HEX = re.compile(r"\b(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{8,}\b")
_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b")
_NUM = re.compile(r"(?<![A-Za-z_])[-+]?\d+(?:\.\d+)?")
_WS = re.compile(r"\s+")
_DT = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?")
_STATUS = re.compile(r'HTTP/[\d.]+"?\s+(\d{3})\s+(\S+)')
_OK_STATUS = re.compile(r'HTTP/[\d.]+"?\s+[23]\d\d\s+-\s')


def template_of(text: str) -> str:
    v = _ANSI.sub("", str(text))
    st = _STATUS.search(v)
    v = _DT.sub("<TS>", v)
    v = _UUID.sub("<ID>", v)
    v = _IP.sub("<IP>", v)
    v = _HEX.sub("<H>", v)
    v = _NUM.sub("<N>", v)
    v = _WS.sub(" ", v).strip()[:200]
    if st:
        fl = st.group(2)
        v += f" [status {st.group(1)}" + (f" flags {fl}]" if fl != "-" and not fl.isdigit() else "]")
    return v


def clean_sample(text: str) -> str:
    return _WS.sub(" ", _ANSI.sub("", str(text))).strip()[:240]


PAD = 3 * 3600 + 120  # window +- 3 h (local baseline used by the evidence cards)


def query_ranges(ds: str):
    """{day_dir: [(lo, hi), ...]} epoch-second ranges needed by the queries (window +- 3 h). Uses query text only."""
    import basil.index.metrics as eb
    q = pd.read_csv(os.path.join("dataset", ds, "query.csv"))
    col = "instruction" if "instruction" in q.columns else q.columns[-1]
    out = {}
    for ins in q[col].astype(str):
        try:
            dd, s_, e_ = eb.parse_time_window_generic(ins)
            dd = eb.resolve_date_dir(ds, dd)
            S = int(s_.tz_convert("UTC").timestamp()); E = int(e_.tz_convert("UTC").timestamp())
        except Exception:
            continue
        out.setdefault(dd, []).append((S - PAD, E + PAD))
    merged = {}
    for dd, rs in out.items():
        rs.sort(); m = []
        for lo, hi in rs:
            if m and lo <= m[-1][1]:
                m[-1] = (m[-1][0], max(m[-1][1], hi))
            else:
                m.append((lo, hi))
        merged[dd] = m
    return merged


def _in_ranges(sec: np.ndarray, ranges) -> np.ndarray:
    if ranges is None:
        return np.ones(len(sec), dtype=bool)
    keep = np.zeros(len(sec), dtype=bool)
    for lo, hi in ranges:
        keep |= (sec >= lo) & (sec <= hi)
    return keep


def build_logs(day_dir: str, ranges=None) -> pd.DataFrame:
    cols_out = ["minute", "cmdb_id", "src", "template", "count", "sample"]
    log_dir = os.path.join(day_dir, "log")
    if not os.path.isdir(log_dir):
        return pd.DataFrame(columns=cols_out)
    parts = []
    for fn in sorted(os.listdir(log_dir)):
        if not fn.endswith(".csv"):
            continue
        path = os.path.join(log_dir, fn)
        is_proxy = "proxy" in fn
        for ch in pd.read_csv(path, usecols=["timestamp", "cmdb_id", "value"], chunksize=CHUNK, dtype={"value": str}):
            ch = ch.dropna(subset=["value"])
            _ts = pd.to_numeric(ch["timestamp"], errors="coerce").to_numpy()
            ch = ch[_in_ranges(np.where(_ts > 1e11, _ts // 1000, _ts), ranges)]
            if ch.empty:
                continue
            if is_proxy:
                # keep only non-2xx/3xx or flagged access-log lines (errors, resets, upstream failures)
                ch = ch[~ch["value"].str.contains(_OK_STATUS, regex=True, na=False)]
                if ch.empty:
                    continue
            ts = pd.to_numeric(ch["timestamp"], errors="coerce").to_numpy()
            ts = np.where(ts > 1e11, ts // 1000, ts)
            ch = ch.assign(minute=(ts // 60 * 60).astype("int64"))
            uniq = pd.Series(ch["value"].unique())
            tmap = dict(zip(uniq, uniq.map(template_of)))
            ch = ch.assign(template=ch["value"].map(tmap), src=fn.replace(".csv", ""))
            g = ch.groupby(["minute", "cmdb_id", "src", "template"], sort=False).agg(count=("value", "size"), sample=("value", "first"))
            parts.append(g.reset_index())
    if not parts:
        return pd.DataFrame(columns=cols_out)
    df = pd.concat(parts, ignore_index=True)
    df = df.groupby(["minute", "cmdb_id", "src", "template"], sort=False).agg(count=("count", "sum"), sample=("sample", "first")).reset_index()
    df["sample"] = df["sample"].map(clean_sample)
    return df


def _sec(arr) -> np.ndarray:
    a = pd.to_numeric(arr, errors="coerce").to_numpy(dtype="float64")
    return np.where(a > 1e11, a // 1000, a)


def build_fine(day_dir: str, ranges=None, bucket: int = 10) -> pd.DataFrame:
    """Second-level trace activity: per (bucket of `bucket` seconds, cmdb_id, kind): n, err, dur_sum.
    Telecom database calls are also attributed to the called database (kind 'called_by:<callType>')."""
    cols_out = ["b", "cmdb_id", "kind", "n", "err", "dur_sum"]
    tdir = os.path.join(day_dir, "trace")
    if not os.path.isdir(tdir):
        return pd.DataFrame(columns=cols_out)
    outs = []
    for path in [os.path.join(tdir, f) for f in sorted(os.listdir(tdir)) if f.endswith(".csv")]:
        head = list(pd.read_csv(path, nrows=0).columns)
        telecom = "elapsedTime" in head
        tcol, dcol = ("startTime", "elapsedTime") if telecom else ("timestamp", "duration")
        cols = [c for c in ([tcol, dcol, "cmdb_id"] + (["callType", "success", "dsName"] if telecom else ["status_code", "type"])) if c in head]
        parts = []
        for ch in pd.read_csv(path, usecols=cols, chunksize=4 * CHUNK, dtype={c: str for c in ["cmdb_id", "callType", "success", "dsName", "status_code", "type"] if c in cols}):
            raw = pd.to_numeric(ch[tcol], errors="coerce").to_numpy(dtype="float64")
            sec = np.where(raw > 1e11, raw / 1000.0, raw)
            keep = _in_ranges(sec, ranges) & ~np.isnan(sec)
            if not keep.any():
                continue
            ch = ch[keep]; sec = sec[keep]
            d = pd.DataFrame({"b": (sec // bucket * bucket).astype("int64"), "cmdb_id": ch["cmdb_id"].astype("category"),
                              "dur": pd.to_numeric(ch[dcol], errors="coerce").to_numpy(dtype="float32")})
            if telecom:
                d["err"] = (~ch["success"].astype(str).str.lower().isin(["true", "1"])).to_numpy().astype("int8")
                d["kind"] = ch["callType"].astype("category")
                if "dsName" in ch:
                    ds_ = ch["dsName"].fillna("")
                    j = d[ds_.to_numpy() != ""].copy()
                    j["cmdb_id"] = pd.Categorical(ds_[ds_ != ""].to_numpy()); j["kind"] = pd.Categorical(("called_by:" + ch.loc[ds_ != "", "callType"].astype(str)).to_numpy())
                    parts.append(j.dropna(subset=["dur"]).groupby(["b", "cmdb_id", "kind"], observed=True, sort=False)
                                 .agg(n=("dur", "size"), err=("err", "sum"), dur_sum=("dur", "sum")).reset_index())
            else:
                d["err"] = (~ch["status_code"].astype(str).str.strip().isin(["0", "Ok", "OK", "200", "nan", ""])).to_numpy().astype("int8") if "status_code" in ch else np.int8(0)
                d["kind"] = ch["type"].astype("category") if "type" in ch else "span"
            parts.append(d.dropna(subset=["dur"]).groupby(["b", "cmdb_id", "kind"], observed=True, sort=False)
                         .agg(n=("dur", "size"), err=("err", "sum"), dur_sum=("dur", "sum")).reset_index())
            del ch, d
        if parts:
            df = pd.concat([p_.astype({"cmdb_id": str, "kind": str}) for p_ in parts], ignore_index=True)
            outs.append(df.groupby(["b", "cmdb_id", "kind"], sort=False).sum().reset_index())
    if not outs:
        return pd.DataFrame(columns=cols_out)
    E = pd.concat(outs, ignore_index=True).groupby(["b", "cmdb_id", "kind"], sort=False).sum().reset_index()
    E["dur_sum"] = E["dur_sum"].astype("float64")
    return E[cols_out]


def _agg_rows(df: pd.DataFrame, keys) -> pd.DataFrame:
    """df has minute, keys..., dur, err. Returns per (minute, keys) n, err, dur_sum, slow (slow = dur > 3x the
    per-(keys) daily median)."""
    med = df.groupby(keys, observed=True)["dur"].transform("median")
    df = df.assign(slow=(df["dur"].to_numpy() > 3 * np.maximum(med.to_numpy(), 1.0)).astype("int32"))
    return df.groupby(["minute"] + keys, observed=True, sort=False).agg(
        n=("dur", "size"), err=("err", "sum"), dur_sum=("dur", "sum"), slow=("slow", "sum")).reset_index()


def build_traces(day_dir: str, ranges=None) -> pd.DataFrame:
    cols_out = ["minute", "cmdb_id", "kind", "n", "err", "dur_sum", "slow"]
    tdir = os.path.join(day_dir, "trace")
    if not os.path.isdir(tdir):
        return pd.DataFrame(columns=cols_out)
    files = [os.path.join(tdir, f) for f in sorted(os.listdir(tdir)) if f.endswith(".csv")]
    outs = []
    for path in files:
        head = list(pd.read_csv(path, nrows=0).columns)
        telecom = "elapsedTime" in head
        if telecom:
            cols = [c for c in ["callType", "startTime", "elapsedTime", "success", "cmdb_id", "dsName", "serviceName"] if c in head]
            tcol, dcol = "startTime", "elapsedTime"
        else:
            cols = [c for c in ["timestamp", "cmdb_id", "duration", "status_code", "type"] if c in head]
            tcol, dcol = "timestamp", "duration"
        # read as plain strings (declaring "category" here breaks when pandas infers different category dtypes per block)
        dtypes = {c: str for c in ["callType", "cmdb_id", "dsName", "serviceName", "type", "status_code", "success"] if c in cols}
        parts = []
        for ch in pd.read_csv(path, usecols=cols, chunksize=4 * CHUNK, dtype=dtypes):
            sec = _sec(ch[tcol])
            keep = _in_ranges(sec, ranges) & ~np.isnan(sec)
            if not keep.any():
                continue
            ch = ch[keep]; sec = sec[keep]
            d = pd.DataFrame({"minute": (sec // 60 * 60).astype("int64"), "cmdb_id": ch["cmdb_id"].astype("category"),
                              "dur": pd.to_numeric(ch[dcol], errors="coerce").to_numpy()})
            if telecom:
                d["err"] = (~ch["success"].astype(str).str.lower().isin(["true", "1"])).to_numpy().astype("int32")
                d["ctype"] = ch["callType"].astype("category")
                tgt = ch["dsName"].astype(object) if "dsName" in ch else pd.Series(None, index=ch.index, dtype=object)
                if "serviceName" in ch:
                    tgt = tgt.where(tgt.notna() & (tgt.astype(str) != ""), ch["serviceName"].astype(object))
                d["tgt"] = pd.Categorical(tgt.fillna("").astype(str).to_numpy())
            else:
                if "status_code" in ch:
                    d["err"] = (~ch["status_code"].astype(str).str.strip().isin(["0", "Ok", "OK", "200", "nan", ""])).to_numpy().astype("int32")
                else:
                    d["err"] = 0
                d["kind"] = ch["type"].astype("category") if "type" in ch else "span"
            parts.append(d.dropna(subset=["dur"]))
        if not parts:
            continue
        df = pd.concat(parts, ignore_index=True)
        if telecom:
            for c in ("cmdb_id", "ctype", "tgt"):
                df[c] = df[c].astype("category")
            a = _agg_rows(df, ["cmdb_id", "ctype", "tgt"])
            a["kind"] = np.where(a["tgt"].astype(str) != "", a["ctype"].astype(str) + "->" + a["tgt"].astype(str), a["ctype"].astype(str))
            a["cmdb_id"] = a["cmdb_id"].astype(str)
            outs.append(a[cols_out])
            cal = df[df["tgt"].astype(str) != ""]
            if len(cal):
                b = _agg_rows(cal.assign(callee=cal["tgt"]), ["callee", "ctype"])
                b = b.rename(columns={"callee": "cmdb_id"})
                b["kind"] = "called_by:" + b["ctype"].astype(str)
                b["cmdb_id"] = b["cmdb_id"].astype(str)
                outs.append(b[cols_out])
        else:
            df["kind"] = df["kind"].astype("category"); df["cmdb_id"] = df["cmdb_id"].astype("category")
            a = _agg_rows(df, ["cmdb_id", "kind"])
            a["cmdb_id"] = a["cmdb_id"].astype(str); a["kind"] = a["kind"].astype(str)
            outs.append(a[cols_out])
    if not outs:
        return pd.DataFrame(columns=cols_out)
    return pd.concat(outs, ignore_index=True)


def _portable(df: pd.DataFrame) -> pd.DataFrame:
    """Plain object/int columns so the pickle loads with any pandas version (new StringDtype pickles do not)."""
    df = df.copy()
    for c in df.columns:
        if str(df[c].dtype) not in ("int64", "int32", "float64"):
            df[c] = df[c].astype(object)
    df.columns = pd.Index([str(c) for c in df.columns], dtype=object)
    df.index = pd.RangeIndex(len(df))
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+", help="e.g. Telecom Bank Market/cloudbed-1 Market/cloudbed-2")
    ap.add_argument("--days", default="", help="comma-separated day folders, e.g. 2021_03_04 (default: every day that has queries)")
    ap.add_argument("--force", action="store_true", help="rebuild existing files")
    a = ap.parse_args(argv)
    days_only = set(a.days.split(",")) if a.days else None
    for ds in a.datasets:
        tele = os.path.join("dataset", ds, "telemetry")
        out = os.path.join(OUT_ROOT, ds.replace("/", "_"))
        os.makedirs(out, exist_ok=True)
        ranges = query_ranges(ds)
        for day in sorted(os.listdir(tele)):
            if days_only and day not in days_only:
                continue
            if day not in ranges:
                print(f"[skip ] {ds} {day}: no queries on this day", flush=True)
                continue
            for kind, build in (("log", build_logs), ("trace", build_traces), ("fine", build_fine)):
                path = os.path.join(out, f"{day}_{kind}.pkl")
                if os.path.exists(path) and not a.force:
                    print(f"[skip ] {ds} {day} {kind}: exists", flush=True)
                    continue
                t0 = time.time()
                df = _portable(build(os.path.join(tele, day), ranges[day]))
                df.to_pickle(path + ".tmp")
                os.replace(path + ".tmp", path)
                print(f"[{kind:<5}] {ds} {day}: {len(df)} rows ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

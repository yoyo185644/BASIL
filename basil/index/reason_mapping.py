"""Ask the LLM, once per dataset, which metrics directly show each failure reason's mechanism.

Writes configs/reason_mapping/<dataset_slug>.json:
  {"dataset": ..., "model": ..., "mapping": {reason: {"entity_types": [...], "metrics": [...], "why": "..."}}}
Only metric names that actually exist in the dataset are kept. No labels / record.csv are used.

  python -m basil.index.reason_mapping Bank --out_dir=/tmp/reason_mapping     # calls the LLM API once per reason

The mappings used for the reported results are committed in configs/reason_mapping/. An LLM will not reproduce them
word for word, so write a new one to another directory unless you want to replace them.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import pandas as pd

import basil.index.metrics as eb
from basil.llm import chat
from basil.index.entities import entity_type

SYSTEM = """You are an expert site-reliability engineer.
You will receive (a) the list of failure-reason labels used by one system and (b) the exact metric
names available for each entity type of that system.
For every reason, select the metrics whose abnormal values DIRECTLY reflect that failure mechanism
on the entity where the fault is injected. Rules:
- Choose only exact metric names from the provided lists (copy them verbatim). Each metric comes
  with a profile. Event-like metrics (flat most of the day, rare deviations) are often the most
  diagnostic sign of a fault when their meaning matches the mechanism; continuous metrics that
  move with ordinary load are weaker evidence.
- Prefer mechanism-specific metrics over generic load/activity metrics. A metric that rises under
  almost any fault (generic CPU usage, request counts, bytes) is weak unless it IS the mechanism.
- Respect the entity level in the reason label: a "container"/"pod" reason should use container
  metrics, a "node"/"host" reason node metrics, a database reason database metrics, etc.
- If the mechanism is mainly visible on a related entity type (for example network faults of a
  container visible on its service-mesh endpoint metrics), you may include that entity type's metrics.
- Up to 15 metrics per reason, in two parts and in this order: first the metrics that directly
  measure the mechanism, then the typical SECONDARY symptoms that reliably accompany this fault on
  the same entity (e.g. connection-state counts, error/retry counters, queueing, GC activity).
  Secondary symptoms can be the clearest signal in practice, so do not omit them.
  Distinguish similar reasons (read vs write I/O, CPU load vs CPU spike, packet loss vs corruption
  vs retransmission vs latency) by the metrics that differ between them.
You are asked about ONE target reason at a time; the full reason list is given so that you can
choose metrics that separate the target from the other reasons.
Return ONE JSON object only:
{"entity_types": ["..."], "metrics": ["direct metric", "...", "secondary symptom", "..."], "why": "one short sentence"}"""


def collect(ds: str):
    """Metric names per entity type, with a label-free data profile.

    Constant metrics carry no information even when their NAME fits a reason perfectly (e.g. Telecom
    ICMP_ping / *_errors_packets never change), so they are not offered.  Every other metric is
    offered with a short profile: "continuous" or "event-like" (flat most of the time, rare spikes).
    """
    day = sorted(os.listdir(f"dataset/{ds}/telemetry"))[0]
    ml = eb._metric_long_cached(ds, day)
    ml = ml.assign(etype=ml.component.map(lambda c: entity_type(c, ds)))
    ml = ml[ml.etype != "other"]
    g = ml.groupby(["etype", "metric"]).value
    prof = pd.DataFrame({"n_distinct": g.nunique(), "frac_mode": g.agg(lambda v: v.value_counts(normalize=True).iloc[0])}).reset_index()
    # Only truly constant metrics are dropped.  "Mostly flat, rare spikes" metrics are kept and
    # labelled event-like: they are often the most diagnostic signal (e.g. Bank TCP-FIN-WAIT is at
    # one value 99.3% of the day and jumps during network faults).
    prof["informative"] = (prof.n_distinct > 1) & (prof.frac_mode < 0.9999)

    def describe(n, fm):
        if fm >= 0.95:
            return f"event-like: at one value {fm:.1%} of the time, deviates in {1 - fm:.1%} of samples ({int(n)} distinct values)"
        return f"continuous: {int(n)} distinct values, most common value {fm:.0%} of samples"

    by_type, dropped = {}, {}
    for t, gg in prof.groupby("etype"):
        keep = gg[gg.informative]
        by_type[t] = {m: describe(n, fm) for m, n, fm in zip(keep.metric, keep.n_distinct, keep.frac_mode)}
        dropped[t] = int((~gg.informative).sum())
    print(f"  {ds}: offered {sum(len(v) for v in by_type.values())} informative metrics, dropped near-constant: {dropped}")
    return day, by_type


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--out_dir=")]
    out_dir = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--out_dir=")), "configs/reason_mapping")
    os.makedirs(out_dir, exist_ok=True)
    for ds in args:
        t0 = time.time()
        day, by_type = collect(ds)
        reasons = list(eb._reason_vocab_for_dataset(ds))
        valid = {n for names in by_type.values() for n in names}
        mapping, dropped, failed = {}, 0, []
        for r in reasons:
            user = json.dumps({"system": ds, "target_reason": r, "all_reasons": reasons,
                               "metrics_by_entity_type": by_type}, ensure_ascii=False)
            text = ""
            try:
                text = str(chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                                               temperature=0.0, disable_thinking=True) or "")
            except Exception as exc:
                failed.append(r); print(f"  {r}: call failed: {exc}")
            m = re.search(r"\{.*\}", text, re.S)
            try:
                item = json.loads(m.group(0)) if m else {}
            except Exception:
                item = {}
            mets = [x for x in item.get("metrics", []) if x in valid]
            dropped += len(item.get("metrics", [])) - len(mets)
            mapping[r] = {"entity_types": [t for t in item.get("entity_types", []) if t in by_type],
                          "metrics": mets, "why": str(item.get("why", ""))[:300]}
            print(f"  {r}: {len(mets)} metrics", flush=True)
        text = ""
        slug = ds.replace("/", "_")
        out = {"dataset": ds, "day_used_for_metric_names": day, "model": os.getenv("BASIL_LLM_MODEL", ""), "mapping": mapping,
               "raw_response_preview": text[:2000]}
        path = os.path.join(out_dir, f"{slug}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        empty = [r for r, v in mapping.items() if not v["metrics"]]
        if failed:
            print(f"  WARNING failed reasons: {failed}")
        print(f"{ds}: {len(mapping)} reasons, {sum(len(v['metrics']) for v in mapping.values())} metrics kept, "
              f"{dropped} invented names dropped, empty: {empty} -> {path} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

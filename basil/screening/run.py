"""Stage 1: index-based screening. Ranks (component, reason, time) candidates for every query; no LLM, no labels.

  python -m basil.screening.run --dataset Bank [--rows 0,1,2]

Writes results/<dataset>/screening.csv (row_id, task_index, seconds, candidate_pool). The agent shows the first
candidates of the pool as a starting point.

The ranking also uses the incidents processed earlier in the same run, so the output of a query can differ between a
full run and a run with --rows.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import pandas as pd

from basil.screening.adapters.registry import get_dataset_adapter
from basil.screening.candidates import build_candidate_pool
from basil.screening.config import screening_query_config
from basil.screening.query import basil_query_config_from_mapping, query_basil_components
from basil.settings import SCREENING_FILE, parse_rows, result_path, use_experiment_timezone

POOL_SIZE = 60  # candidates kept per query


def screen(dataset: str, instruction: str, task_id: int) -> list:
    """Ranked candidate pool of one query."""
    adapter = get_dataset_adapter(dataset)
    if adapter is None:
        raise ValueError(f"No screening adapter for dataset {dataset!r}")
    cfg = screening_query_config(dataset, task_id=task_id, adapter=adapter)
    result = query_basil_components(
        dataset=dataset,
        instruction=instruction,
        top_k=cfg["top_k"],
        center_time_s=None,
        delta_s=1800,
        reasons=[str(x) for x in adapter.basil_reason_taxonomy() if str(x).strip()],
        config=basil_query_config_from_mapping(cfg, top_k=cfg["top_k"]),
    )
    return build_candidate_pool(result, instruction=instruction, task_id=task_id, size=POOL_SIZE)


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--rows", default="", help="comma-separated query rows (default: all)")
    a = ap.parse_args(argv)
    use_experiment_timezone()
    q = pd.read_csv(f"dataset/{a.dataset}/query.csv")
    out_f = result_path(a.dataset, SCREENING_FILE)
    os.makedirs(os.path.dirname(out_f), exist_ok=True)
    done = {}
    if a.rows and os.path.exists(out_f):  # partial run: keep the other rows
        done = {int(r["row_id"]): r for r in pd.read_csv(out_f).to_dict("records")}
    for rid in parse_rows(a.rows, len(q)):
        r = q.iloc[rid]
        t0 = time.time()
        pool = screen(a.dataset, str(r.instruction), int(str(r.task_index).split("_")[1]))
        done[rid] = dict(row_id=rid, task_index=r.task_index, seconds=round(time.time() - t0, 3),
                         candidate_pool=json.dumps(pool, ensure_ascii=False))
        pd.DataFrame([done[k] for k in sorted(done)]).to_csv(out_f + ".tmp", index=False)
        os.replace(out_f + ".tmp", out_f)
        print(f"{a.dataset} row {rid} {r.task_index}: {len(pool)} candidates ({done[rid]['seconds']}s)", flush=True)
    print(f"saved {out_f}")


if __name__ == "__main__":
    main()

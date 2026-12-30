"""Diagnose the incidents of one dataset with the agent and score the answers.

  python -m basil.agent.run --dataset Bank                 # every query of the dataset (calls the LLM API)
  python -m basil.agent.run --dataset Bank --rows 0,1,2    # some queries
  python -m basil.agent.run --dataset Bank --rows 0 --dry  # print the tool outputs, no LLM call

Reads the evidence index (basil.index.build) and the screening output (basil.screening.run). Resumable: queries that
are already in the output file are skipped, those that ended with an API error are tried again. Labels (`scoring_points`) are used only to score a finished answer.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import pandas as pd

from basil import llm as llm_client
from basil.agent.runner import NEED, diagnose
from basil.agent.view import IndexView
from basil.common.tasks import required_root_count_from_instruction
from basil.evaluation.openrca import evaluate
from basil.index.symptoms import load_mapping, require_index
from basil.settings import SCREENING_FILE, candidate_text, parse_rows, result_path, run_config


def load_screening(dataset: str) -> dict:
    path = result_path(dataset, SCREENING_FILE)
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found. Run first: python -m basil.screening.run --dataset {dataset}")
    d = pd.read_csv(path)
    return {int(r): json.loads(p) for r, p in zip(d.row_id, d.candidate_pool)}


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--rows", default="", help="comma-separated query rows (default: all)")
    ap.add_argument("--tag", default="basil", help="name of the output file (default: basil)")
    ap.add_argument("--host-hint", choices=["on", "off"], default=None, help="override host_hint of configs/runs.yaml")
    ap.add_argument("--dry", action="store_true", help="print the tool outputs without calling an LLM")
    a = ap.parse_args(argv)

    ds, cfg = a.dataset, run_config(a.dataset)
    if a.host_hint is not None:
        cfg["host_hint"] = a.host_hint == "on"
    if not a.dry:
        llm_client.check_settings()
    q = pd.read_csv(f"dataset/{ds}/query.csv")
    rows = parse_rows(a.rows, len(q))
    require_index(ds)
    screening, mapping, candidates = load_screening(ds), load_mapping(ds), candidate_text(ds)
    missing = [r for r in rows if r not in screening]
    if missing:
        raise SystemExit(f"No screening output for rows {missing[:10]}; run basil.screening.run for them first.")

    out_f = result_path(ds, f"{a.tag}.csv")
    trace_dir = result_path(ds, f"{a.tag}_traces")
    done = set()
    if os.path.exists(out_f) and not a.dry:
        old = pd.read_csv(out_f).drop_duplicates("row_id", keep="last")
        done = set(old.row_id[old.error.isna()])
    print(f"{ds}: {len(rows)} queries, {len(done & set(rows))} already done; max_steps={cfg['max_steps']} "
          f"temperature={cfg['temperature']} host_hint={cfg['host_hint']}", flush=True)
    seconds = {"llm": 0.0}

    def llm(msgs):
        t = time.time()
        reply = llm_client.chat(msgs, temperature=cfg["temperature"], disable_thinking=not cfg["thinking"])
        seconds["llm"] += time.time() - t
        return reply

    for rid in rows:
        if rid in done:
            continue
        r = q.iloc[rid]
        task = int(str(r.task_index).split("_")[1])
        t0 = time.time()
        view = IndexView(ds, r.instruction, mapping, screening[rid])
        if a.dry:
            print(f"== row {rid} {r.task_index} (index view {view.build_seconds:.1f}s)")
            print(view.overview(NEED[task], required_root_count_from_instruction(r.instruction) or 1))
            for top in view.order()[:1]:
                print(view.component(top))
            print(view.timeline())
            continue
        u0 = dict(llm_client.USAGE)
        seconds["llm"] = 0.0
        print(f"[{time.strftime('%H:%M:%S')}] {ds} row {rid} {r.task_index} (index view {view.build_seconds:.1f}s)", flush=True)
        pred, steps, msgs, err = "{}", 0, [], ""
        try:
            pred, steps, msgs = diagnose(view, r.instruction, task, candidates, llm,
                                         max_steps=cfg["max_steps"], host_hint=cfg["host_hint"])
        except Exception as ex:  # an API failure is recorded in the `error` column and scores 0
            err = f"{type(ex).__name__}: {ex}"
        _passed, _failed, score = evaluate(pred, r.scoring_points)
        used = {k: llm_client.USAGE[k] - u0[k] for k in u0}
        rec = dict(row_id=rid, task_index=r.task_index, prediction=pred, score=score, steps=steps,
                   seconds=round(time.time() - t0, 2), view_seconds=round(view.build_seconds, 2), llm_seconds=round(seconds["llm"], 2),
                   input_tokens=used["input_tokens"], output_tokens=used["output_tokens"],
                   cached_input_tokens=used["cached_input_tokens"], llm_calls=used["calls"], host_hint=cfg["host_hint"], error=err)
        print(f"   score {score} | {rec['seconds']}s ({rec['llm_seconds']}s LLM) | in {rec['input_tokens']} out {rec['output_tokens']} | {steps} steps {err}", flush=True)
        os.makedirs(trace_dir, exist_ok=True)
        with open(f"{trace_dir}/row{rid}.json", "w", encoding="utf-8") as fh:
            json.dump(msgs, fh, ensure_ascii=False, indent=1)
        pd.DataFrame([rec]).to_csv(out_f, mode="a", header=not os.path.exists(out_f), index=False)


if __name__ == "__main__":
    main()

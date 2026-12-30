"""Accuracy of finished agent runs, overall and by task difficulty (OpenRCA protocol).

  python -m basil.evaluation.report [--tag basil] [--dataset Bank ...]

strict  = share of queries whose required fields are all correct (score 1.0)
partial = mean score, i.e. the average share of correct fields
Queries that are in query.csv but not in the output file count as unfinished and are reported, not scored.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

from basil.settings import DATASETS, result_path

DIFFICULTY = {1: "easy", 2: "easy", 3: "easy", 4: "medium", 5: "medium", 6: "medium", 7: "hard"}


def summarize(d: pd.DataFrame) -> dict:
    return {"n": len(d), "strict %": round(100 * float((d.score == 1.0).mean()), 1), "partial %": round(100 * float(d.score.mean()), 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="basil")
    ap.add_argument("--dataset", nargs="*", default=list(DATASETS))
    a = ap.parse_args(argv)
    rows = []
    for ds in a.dataset:
        path = result_path(ds, f"{a.tag}.csv")
        if not os.path.exists(path):
            print(f"{ds}: no run named {a.tag!r} ({path})")
            continue
        d = pd.read_csv(path).drop_duplicates("row_id", keep="last")
        total = len(pd.read_csv(f"dataset/{ds}/query.csv"))
        if len(d) < total:
            print(f"{ds}: only {len(d)} of {total} queries finished")
        failed = int(d.error.notna().sum())
        if failed:
            print(f"{ds}: {failed} queries ended with an error and score 0; see the error column of {path}")
        level = d.task_index.map(lambda t: DIFFICULTY[int(str(t).split("_")[1])])
        rows.append({"dataset": ds, "tasks": "all", **summarize(d)})
        rows += [{"dataset": ds, "tasks": k, **summarize(d[level == k])} for k in ("easy", "medium", "hard") if (level == k).any()]
    if rows:
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()

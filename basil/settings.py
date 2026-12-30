"""Shared paths and the run configuration (configs/runs.yaml).

All paths are relative to the working directory: run every command from the repository root.
"""
from __future__ import annotations

import os
import time

import yaml

DATASETS = ("Telecom", "Bank", "Market/cloudbed-1", "Market/cloudbed-2")
RESULT_DIR = "results"
SCREENING_FILE = "screening.csv"


def use_experiment_timezone():
    """One screening step formats candidate times in the process's local time zone, so its ranking depends on the
    machine. The experiments ran in the Europe/Copenhagen zone; use the same zone everywhere. The queries themselves
    are in UTC+8 and are parsed as such."""
    os.environ["TZ"] = "CET-1CEST,M3.5.0,M10.5.0/3"  # Europe/Copenhagen, without needing the zone database
    if hasattr(time, "tzset"):
        time.tzset()


def slug(dataset: str) -> str:
    return dataset.replace("/", "_")


def result_path(dataset: str, name: str) -> str:
    return os.path.join(RESULT_DIR, slug(dataset), name)


def run_config(dataset: str) -> dict:
    with open("configs/runs.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if dataset not in cfg["datasets"]:
        raise SystemExit(f"Unknown dataset {dataset!r}; configs/runs.yaml knows: {', '.join(cfg['datasets'])}")
    return {**cfg["defaults"], **(cfg["datasets"][dataset] or {})}


def candidate_text(dataset: str) -> str:
    """The candidate components and reasons OpenRCA gives to every method, in OpenRCA's own wording."""
    name = "Market" if dataset.startswith("Market") else dataset
    with open(f"configs/candidates/{name}.txt", encoding="utf-8") as fh:
        return fh.read()


def parse_rows(text: str, n: int) -> list:
    return [int(x) for x in text.split(",") if x.strip()] if text else list(range(n))

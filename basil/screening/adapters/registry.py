"""Dataset name -> adapter."""
from __future__ import annotations

from functools import lru_cache
from typing import Optional

from basil.common.config import load_dataset_config
from basil.screening.adapters.bank import BankAdapter
from basil.screening.adapters.base import DatasetAdapter
from basil.screening.adapters.market import MarketAdapter
from basil.screening.adapters.telecom import TelecomAdapter

_ADAPTERS = {"telecom": TelecomAdapter, "market": MarketAdapter, "bank": BankAdapter}


@lru_cache(maxsize=64)
def get_dataset_adapter(dataset: str) -> Optional[DatasetAdapter]:
    cfg = load_dataset_config(dataset)
    cls = _ADAPTERS.get(str(cfg.get("adapter", "") or "").strip().lower())
    return cls(dataset=dataset, config=cfg) if cls is not None else None

"""Method registry. Modules import lazily so one broken method cannot block the others."""
from __future__ import annotations

import importlib
from typing import Any

REGISTRY = {
    "prior": ("prior", "PriorOnly"),
    "ilc": ("ilc", "SpatialILC"),
    "dflf": ("dflf", "DFLFResidualSAC"),
    "dflf_e2e": ("dflf", "DFLFEndToEndSAC"),
    "cheq": ("cheq", "CHEQ"),
    "relaxed_td3bc": ("relaxed_td3bc", "RelaxedTD3BC"),
    "jsrl": ("jsrl", "JSRL"),
    "ours": ("ours", "CoupledAlphaHandover"),
    "ibrl": ("ibrl", "IBRL"),
    "wsrl": ("wsrl", "WSRL"),
}


def make_method(key: str, **kwargs: Any):
    module, cls = REGISTRY[key]
    return getattr(importlib.import_module(f"rl_sim2real.online.methods.{module}"), cls)(**kwargs)

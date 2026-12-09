"""Specification flags of the revision R1 scripts.

The main specification is AR + network (own_lag=True), with the ex-ante graph and top-k
(fit-window flows only) and the aggregate retail node. The submitted configuration is
reachable through the environment, for example

    VEIN_OWN_LAG=0 VEIN_GRAPH_WINDOW=full VEIN_TOPK_WINDOW=full python run_best.py

Every script reads the three flags in its flag block and writes them into its output JSON.
"""
from __future__ import annotations

import os

MAIN = {"own_lag": True, "graph_window": "fit", "topk_window": "fit", "retail_mode": "aggregate"}
LEGACY = {"own_lag": False, "graph_window": "full", "topk_window": "full", "retail_mode": "aggregate"}
GRAPH_WINDOWS = ("fit", "full")
TOPK_WINDOWS = ("fit", "full")
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _own_lag(raw: str) -> bool:
    v = raw.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise ValueError(f"VEIN_OWN_LAG must be 0/1, got {raw!r}")


def _window(name: str, raw: str, allowed) -> str:
    v = raw.strip().lower()
    if v not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {raw!r}")
    return v


def flags(env=None) -> dict:
    """The specification flags from the environment (main specification by default)."""
    env = os.environ if env is None else env
    own = env.get("VEIN_OWN_LAG")
    gw = env.get("VEIN_GRAPH_WINDOW")
    tw = env.get("VEIN_TOPK_WINDOW")
    return {"own_lag": MAIN["own_lag"] if own is None else _own_lag(own),
            "graph_window": MAIN["graph_window"] if gw is None
            else _window("VEIN_GRAPH_WINDOW", gw, GRAPH_WINDOWS),
            "topk_window": MAIN["topk_window"] if tw is None
            else _window("VEIN_TOPK_WINDOW", tw, TOPK_WINDOWS),
            "retail_mode": MAIN["retail_mode"]}


def record(spec: dict) -> dict:
    """The spec fields as they are written to an output JSON (plus the specification name)."""
    name = "main" if spec == MAIN else ("legacy" if spec == LEGACY else "custom")
    return {"specification": name, "own_lag": bool(spec["own_lag"]),
            "graph_window": spec["graph_window"], "topk_window": spec["topk_window"],
            "retail_mode": spec.get("retail_mode", "aggregate")}

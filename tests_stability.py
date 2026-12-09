"""Stability: adding or removing keys must not move any other key's scores (peers come from the DLD area, not the keys)."""
import sys; sys.path.insert(0, ".")
import pandas as pd, numpy as np, pickle
from atlas_engine import run, registry
from atlas_engine import engine as _engine, run as _run
_cfg, _ = _run.load_cfg(".")
ctx = _engine.dubai_context(".", _cfg, pd.Timestamp(_cfg["data"]["complete_to"]))     # built for the current data date
for area in ["bb", "jvc"]:
    K = registry.load(".", area)
    drop = K[(K.kind == "pin")].sample(10, random_state=3).engine_key
    a = run.score(".", area, publish=False, record=False, run_date="2026-12-05", ctx=ctx, quiet=True)["table"]
    b = run.score(".", area, publish=False, record=False, run_date="2026-12-05", ctx=ctx, quiet=True, keys=K[~K.engine_key.isin(drop)].reset_index(drop=True))["table"]
    m = a.merge(b, on="engine_building_key", suffixes=("_a", "_b"))
    cols = ["market_atlas", "asset", "pulse", "alpha", "gravity", "timing", "risk"]
    diff = {c: int((m[f"{c}_a"].astype(object).fillna("-").astype(str) != m[f"{c}_b"].astype(object).fillna("-").astype(str)).sum()) for c in cols}
    print(area, "keys removed:", len(drop), "| rows compared:", len(m), "| rows that changed:", diff)

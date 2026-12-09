"""Regression: the new engine in legacy mode must reproduce scores v0.4 (Creek Island, Business Bay)."""
import sys; sys.path.insert(0, ".")
import pandas as pd, numpy as np
from atlas_engine import store, run, engine, registry
store.STORE = "data/store_legacy"
cfg, areas = run.load_cfg(".")
import copy; areas_v04 = copy.deepcopy(areas)
for a in areas_v04:
    areas_v04[a]["peers"] = "keyed"                                                          # v0.4 ranked keyed projects
ctx = engine.dubai_context(".", cfg, pd.Timestamp("2026-05-20"), legacy=True)
for area, f in [("creek", "out/v04/creek-island-scores.csv"), ("bb", "out/v04/business-bay-scores.csv")]:
    K = pd.read_csv("tests/keys_v04.csv", dtype=str).fillna("")                                  # the v0.4 key set, frozen
    K = K[(K.area_id == area) & (K.status == "active")].reset_index(drop=True); K["pn"] = pd.to_numeric(K.dld_project_no, errors="coerce")
    r = run.score(".", area, legacy=True, as_of="2026-05-20", publish=False, run_date="2026-12-05", version="2.0.0-draft v0.4", quiet=True,
                  ctx=ctx, keys=K, areas_override=areas_v04)          # v0.4's own data date, frozen with its store
    new, old = r["table"], pd.read_csv(f, dtype=str).fillna("")
    new.to_csv("/tmp/_reg.csv", index=False); new = pd.read_csv("/tmp/_reg.csv", dtype=str).fillna("")
    assert list(new.engine_building_key) == list(old.engine_building_key), "key order"
    cols = [c for c in old.columns if c in new.columns]
    bad = {c: int((new[c] != old[c]).sum()) for c in cols if (new[c] != old[c]).sum()}
    print(area, "columns compared:", len(cols), "rows:", len(old), "| differing cells:", bad or "none")
    for c in list(bad)[:4]:
        d = new[c] != old[c]
        print("   ", c, list(zip(old.model_id[d], old[c][d], new[c][d]))[:3])

"""Bad-data test: the checks must stop a run fed broken inputs or producing broken outputs."""
import sys; sys.path.insert(0, ".")
import pandas as pd, numpy as np, pickle
from atlas_engine import run, checks, engine
cfg, areas = run.load_cfg(".")
ctx = pickle.load(open("/tmp/ctx.pkl", "rb"))
R = engine.score_area(".", "bb", cfg, areas, pd.Timestamp("2026-12-05"), ctx=ctx)
hist = run.pack_hist(".", areas["bb"]["pack"])
def lv(res, cid):
    return [c["level"] for c in res if c["id"].startswith(cid)][0]
ok = lv(checks.check_area_inputs(R["S_raw"], R["tx"], R["as_of"], cfg, hist), "A3")
half = R["tx"].sample(frac=0.5, random_state=1)                                   # a half-size export, like the 8 July file
t1 = lv(checks.check_area_inputs(R["S_raw"], half, R["as_of"], cfg, hist), "A3")
S2 = R["S_raw"].copy(); i = S2.sample(frac=0.08, random_state=2).index; S2.loc[i, "price"] = 1000.0   # 8% impossible prices
t2 = lv(checks.check_area_inputs(S2, R["tx"], R["as_of"], cfg, hist), "A1")
S3 = R["S_raw"][~R["S_raw"].date.dt.to_period("M").isin([pd.Period("2026-02", "M")])]            # a missing month
t3 = lv(checks.check_area_inputs(S3, R["tx"], R["as_of"], cfg, hist), "A2")
o = R["out"].copy(); o.loc[o.market_atlas.notna().idxmax(), "market_atlas"] = 12.0               # a score off the scale
t4 = lv(checks.check_outputs(o, cfg, R["keys"]), "O1")
o = R["out"].copy(); j = o.index[o.timing == "Hold"][0]; o.loc[j, "timing"] = "Buy"              # a Buy that breaks its rule
t5 = lv(checks.check_outputs(o, cfg, R["keys"]), "O3")
o = pd.concat([R["out"], R["out"].iloc[[0]]])                                                   # a duplicated key
t6 = lv(checks.check_outputs(o, cfg, R["keys"]), "O4")
print({"clean data A3": ok, "half export -> A3": t1, "8% impossible prices -> A1": t2, "missing month -> A2": t3,
       "score 12/10 -> O1": t4, "Buy against its rule -> O3": t5, "duplicate key -> O4": t6})

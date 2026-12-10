"""Money v2 (10 Dec 2026). Fixed before the run, area-year panel (as the gravity layers test), signals known by the end
of each year, signs set in advance:
  land_growth        (+) land purchases, value, last 2 years against the 2 before (already passing)
  value_growth       (+) home sales value, last 2 years against the 2 before
  big_ticket         (+) change in the share of home sales of AED 5 million or more, against 2 years earlier
  mortgage_share     (+) mortgage registrations per ready home sale (buyers who live in or hold, financed)
  ready_shift        (+) change in the ready share of home sales, against 2 years earlier
  offplan_value      (-) off-plan share of home sales value
MONEY2 = the mean of their ranks (signs applied). Outcome: the area's same-building price change over 1 and 3 years,
raw and net of price level and momentum. Base: outcomes ending by 2020; test: 2021 onward.
Adopt if MONEY2, net, over 3 years, is positive in base and test, right in at least two thirds of years in each, and
above land purchases alone in the test years.
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
B = "/home/claude/atlas-gps"
f = pd.read_parquet("/home/claude/study/gravity_layers_panel.parquet")
t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "proc", "ptype", "usage", "reg", "date", "price", "area"])
t = t[(t.date >= "2006-01-01") & (t.date <= "2026-11-30") & (t.usage == "Residential")].copy()
t["year"] = t.date.dt.year; t["area"] = t.area.str.strip().str.lower()
H = t[(t.grp == "Sales") & t.ptype.isin(["Unit", "Villa"])]
idx = f.index
gs = lambda s: s.reindex(idx)
val = H.groupby(["area", "year"]).price.sum() / 1e6
def two_year_growth(s):
    s = s.reindex(idx).fillna(0)
    a = s + s.groupby(level=0).shift(1).fillna(0)
    b = s.groupby(level=0).shift(2).fillna(0) + s.groupby(level=0).shift(3).fillna(0)
    return np.log((a + 1) / (b + 1))
f["value_growth"] = two_year_growth(val)
n = H.groupby(["area", "year"]).size()
big = (H.price >= 5e6).groupby([H.area, H.year]).mean()
f["big_ticket"] = gs(big) - gs(big).groupby(level=0).shift(2)
ready_sales = H[H.proc.isin(["Sell", "Delayed Sell"])].groupby(["area", "year"]).size()
mort = t[(t.grp == "Mortgages") & (t.proc == "Mortgage Registration")].groupby(["area", "year"]).size()
f["mortgage_share"] = (gs(mort).fillna(0) / gs(ready_sales)).where(gs(ready_sales) >= 20).clip(upper=3)
rs = (H.reg == "Existing Properties").groupby([H.area, H.year]).mean()
f["ready_shift"] = gs(rs) - gs(rs).groupby(level=0).shift(2)
ov = H.assign(o=(H.reg == "Off-Plan Properties") * H.price).groupby(["area", "year"]).o.sum() / 1e6
f["offplan_value"] = (gs(ov) / gs(val)).where(gs(n) >= 30)
SIG = {"land_growth": 1, "value_growth": 1, "big_ticket": 1, "mortgage_share": 1, "ready_shift": 1, "offplan_value": -1}
for s, sign in SIG.items():
    f["r_" + s] = f.groupby(level=1)[s].rank(pct=True) if sign > 0 else 1 - f.groupby(level=1)[s].rank(pct=True)
f["MONEY2"] = f[["r_" + s for s in SIG]].mean(axis=1, skipna=True)
yr = f.index.get_level_values(1)
for k in (1, 3):
    o = f"price_{k}"
    f[o + "_r"] = f.groupby(level=1)[o].rank(pct=True)
    f[o + "_net"] = np.nan
    for y, g in f.groupby(level=1):
        q = g[[o + "_r", "PRICE", "MOM"]].dropna()
        if len(q) >= 15:
            X = np.column_stack([np.ones(len(q)), q.PRICE, q.MOM.fillna(.5)])
            b, *_ = np.linalg.lstsq(X, q[o + "_r"].values, rcond=None)
            f.loc[q.index, o + "_net"] = q[o + "_r"] - X @ b
out = {}
def yearly(s, o, mask):
    r = {}
    for y, g in f[mask].groupby(level=1):
        g = g[[s, o]].dropna()
        if len(g) >= 15:
            r[int(y)] = round(spearmanr(g[s], g[o]).statistic, 3)
    return r
summ = lambda r: (round(float(np.mean(list(r.values()))), 3) if r else None, f"{sum(v > 0 for v in r.values())}/{len(r)}")
for k in (1, 3):
    for col in (f"price_{k}", f"price_{k}_net"):
        for s in ["MONEY2"] + ["r_" + x for x in SIG]:
            base = yearly(s, col, (yr <= 2020 - k) & f[col].notna()); test = yearly(s, col, (yr >= 2021) & f[col].notna())
            up = yearly(s, col, f.up & (yr <= 2020 - k)); dn = yearly(s, col, ~f.up & (yr <= 2020 - k))
            out[f"{s} -> {col}"] = dict(base=summ(base), test=summ(test), base_rising=summ(up), base_falling=summ(dn), test_years=test)
json.dump(out, open("/home/claude/study/money_v2.json", "w"), indent=1)
for key, v in out.items():
    if "_net" in key or key.startswith("MONEY2"):
        print(f"{key:34s} base {v['base']} test {v['test']}  base rising {v['base_rising']} falling {v['base_falling']}")

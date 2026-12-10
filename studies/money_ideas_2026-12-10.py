"""Money Gravity: where the money goes (10 Dec 2026). Five new ideas, fixed before the run, on the area-year panel of the
gravity layers test (studies/gravity_layers_2026-12-10.py). Signals known by the end of each year; signs set in advance.

1 Smart vs crowd money
  smart_share   (+) smart money's share of smart + crowd money, value, last 2 years. Smart: land, whole buildings, homes of
                    AED 10 million or more. Crowd: off-plan studios and 1-bedrooms.
  smart_shift   (+) the change in that share against 2 years earlier
2 Share of Dubai's money
  share_shift   (+) the area's share of Dubai's home sales value, last 2 years against the 2 before. Ranked within a year this
                    equals value growth (Money v2, failed): kept to show it, not counted as new.
  money_per_home(+) home sales value per finished home, against Dubai's (money coming in for the area's size)
  intensity_shift(+) the change in money per home against 2 years earlier
3 Spillover: money spreads to neighbours (weights 1 / (distance² + 1 km²), within 15 km, the area itself left out)
  near_money    (+) neighbours' value growth (2 years against the 2 before)
  near_momentum (+) neighbours' same-building price change last year
  near_premium  (+) neighbours' price level against its own (cheap next to dear)
4 Money that stays
  mortgage_shift(+) mortgage registrations per ready home sale, change against 2 years earlier
  gifts_per_home(+) gifts (family transfers) per finished home
  firstsale_share(+) first sales (developer sales: off-plan registrations) in home sales value, last 2 years
5 Money that made money
  realised_3y   (+) same-building price change over the last 3 years (money that bought 3 years ago made this)
  The same unit cannot be followed: DLD's records carry no unit number, and units of one size repeat on every floor.

Outcome: the area's same-building price change over 1 and 3 years, raw and net of price level and momentum (as before).
Base: outcomes ending by 2020; test: start years 2021 onward. Rising and falling years read apart (the phase switch).
A signal passes if, net, over 3 years, it is positive in base and in test and right in at least two thirds of years in each.
MONEY3 = the mean of the ranks of the signals that pass (if any); it is then compared with land purchases alone.
"""
import json, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
B = "/home/claude/atlas-gps"
sys.path.insert(0, B)
f = pd.read_parquet("/home/claude/study/gravity_layers_panel.parquet")
idx = f.index
t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "proc", "ptype", "usage", "reg", "date", "price", "area", "rooms", "size", "pn", "bname"])
t = t[(t.date >= "2004-01-01") & (t.date <= "2026-11-30")].copy()
t["year"] = t.date.dt.year; t["area"] = t.area.str.strip().str.lower()
S = t[t.grp == "Sales"]
H = S[(S.usage == "Residential") & S.ptype.isin(["Unit", "Villa"])]
gs = lambda s: s.reindex(idx)
two = lambda s: gs(s).fillna(0) + gs(s).fillna(0).groupby(level=0).shift(1).fillna(0)
def growth(s):
    s = gs(s).fillna(0)
    a = s + s.groupby(level=0).shift(1).fillna(0)
    b = s.groupby(level=0).shift(2).fillna(0) + s.groupby(level=0).shift(3).fillna(0)
    return np.log((a + 1) / (b + 1))

# 1 smart vs crowd
smart = S[(S.ptype == "Land") | (S.ptype == "Building") | ((S.ptype.isin(["Unit", "Villa"])) & (S.price >= 10e6))]
crowd = H[(H.reg == "Off-Plan Properties") & (H.rooms.isin(["Studio", "1 B/R"]) | ((H.rooms.astype(str).str.strip() == "") & (H["size"] <= 75)))]
sv, cv = smart.groupby(["area", "year"]).price.sum() / 1e6, crowd.groupby(["area", "year"]).price.sum() / 1e6
s2, c2 = two(sv), two(cv)
f["smart_share"] = (s2 / (s2 + c2)).where((s2 + c2) > 20)
f["smart_shift"] = f.smart_share - f.smart_share.groupby(level=0).shift(2)
# 2 share of Dubai's money
val = H.groupby(["area", "year"]).price.sum() / 1e6
f["share_shift"] = growth(val)
homes = f["completed_homes"] if "completed_homes" in f else None
if homes is None:                       # finished homes from the register, as the phase panel does
    from atlas_engine import phase
    P, _, _ = phase.panel(B, pd.Timestamp("2026-11-30"))
    homes = P.completed_homes.reindex(idx)
v2 = two(val)
mph = (v2 / homes).where(homes >= 200)
f["money_per_home"] = mph / mph.groupby(level=1).transform("median")
f["intensity_shift"] = np.log(f.money_per_home / f.money_per_home.groupby(level=0).shift(2))
# 3 spillover
from atlas_engine import life
pts = life.area_points(B)
pts["area"] = pts.area.str.strip().str.lower()
C = pts.groupby("area").apply(lambda g: pd.Series({"lat": np.average(g.lat, weights=g.w), "lon": np.average(g.lon, weights=g.w)}), include_groups=False)
areas = sorted(set(idx.get_level_values(0)) & set(C.index))
la, lo = C.loc[areas, "lat"].values, C.loc[areas, "lon"].values
D = np.hypot((la[:, None] - la[None, :]) * 111.2, (lo[:, None] - lo[None, :]) * 101.0)
W = np.where((D > 0) & (D <= 15), 1 / (D ** 2 + 1), 0.0)
f["vg"] = growth(val)
def near(col):
    out = pd.Series(np.nan, index=idx)
    for y in sorted(set(idx.get_level_values(1))):
        v = pd.Series([f[col].get((a, y), np.nan) for a in areas], index=areas)
        ok = v.notna().values
        num, den = W[:, ok] @ v.values[ok], W[:, ok].sum(axis=1)
        for i, a in enumerate(areas):
            if (a, y) in out.index and den[i] > 0:
                out[(a, y)] = num[i] / den[i]
    return out
f["near_money"] = near("vg")
f["near_momentum"] = near("momentum")
f["lp"] = np.log(f["price"])
f["near_premium"] = near("lp") - f.lp
f["located"] = [a in C.index for a in idx.get_level_values(0)]
# 4 money that stays
ready_sales = H[H.proc.isin(["Sell", "Delayed Sell"])].groupby(["area", "year"]).size()
mort = t[(t.grp == "Mortgages") & (t.proc == "Mortgage Registration") & (t.usage == "Residential")].groupby(["area", "year"]).size()
ms = (gs(mort).fillna(0) / gs(ready_sales)).where(gs(ready_sales) >= 20).clip(upper=3)
f["mortgage_shift"] = ms - ms.groupby(level=0).shift(2)
gifts = t[(t.grp == "Gifts") & (t.usage == "Residential")].groupby(["area", "year"]).size()
f["gifts_per_home"] = (two(gifts) / homes).where(homes >= 200)
fs = H[H.proc.astype(str).str.contains("Pre registration|Pre-Registration", case=False)].groupby(["area", "year"]).price.sum() / 1e6
f["firstsale_share"] = (two(fs) / v2).where(v2 > 20)
# 5 money that made money: same-building price change over 3 years
Hs = H[H.pn.notna() & H.bname.fillna("").ne("")].copy()
Hs["ppsm"] = Hs.price / Hs["size"]
Hs = Hs[Hs.ppsm.between(1500, 150000)]
Hs["bkey"] = Hs.pn.astype("Int64").astype(str) + "|" + Hs.bname.str.upper().str.strip()
bm = Hs.groupby(["area", "bkey", "year"]).ppsm.agg(["median", "size"]).reset_index()
bm = bm[bm["size"] >= 5]
a3 = bm.merge(bm, on=["area", "bkey"], suffixes=("", "_p"))
a3 = a3[a3.year_p == a3.year - 3]
a3["lc"] = np.log(a3["median"] / a3["median_p"]); a3["w"] = np.minimum(a3["size"], a3["size_p"])
r3 = a3.groupby(["area", "year"]).apply(lambda d: pd.Series({"c": np.average(d.lc, weights=d.w), "nb": len(d)}), include_groups=False)
f["realised_3y"] = r3.c.where(r3.nb >= 3).reindex(idx)

SIG = {"smart_share": 1, "smart_shift": 1, "share_shift": 1, "money_per_home": 1, "intensity_shift": 1, "near_money": 1,
       "near_momentum": 1, "near_premium": 1, "mortgage_shift": 1, "gifts_per_home": 1, "firstsale_share": 1, "realised_3y": 1}
for s, sign in SIG.items():
    r = f.groupby(level=1)[s].rank(pct=True)
    f["r_" + s] = r if sign > 0 else 1 - r
f["r_land_growth"] = f.groupby(level=1)["land_growth"].rank(pct=True)
yr = f.index.get_level_values(1)
for k in (1, 3):
    o = f"price_{k}"
    f[o + "_net"] = np.nan
    for y, g in f.groupby(level=1):
        q = g[[o + "_r", "PRICE", "MOM"]].dropna()
        if len(q) >= 15:
            X = np.column_stack([np.ones(len(q)), q.PRICE, q.MOM.fillna(.5)])
            b, *_ = np.linalg.lstsq(X, q[o + "_r"].values, rcond=None)
            f.loc[q.index, o + "_net"] = q[o + "_r"] - X @ b

def yearly(s, o, mask):
    r = {}
    for y, g in f[mask].groupby(level=1):
        g = g[[s, o]].dropna()
        if len(g) >= 15:
            r[int(y)] = round(spearmanr(g[s], g[o]).statistic, 3)
    return r
summ = lambda r: dict(mean=round(float(np.mean(list(r.values()))), 3) if r else None, right=f"{sum(v > 0 for v in r.values())}/{len(r)}")
def judge(s, k=3, col=None):
    col = col or f"price_{k}_net"
    base = yearly(s, col, (yr <= 2020 - k) & f[col].notna()); test = yearly(s, col, (yr >= 2021) & f[col].notna())
    up = yearly(s, col, f.up & (yr <= 2020 - k)); dn = yearly(s, col, ~f.up & (yr <= 2020 - k))
    ok = lambda r: bool(r) and np.mean(list(r.values())) > 0 and sum(v > 0 for v in r.values()) >= 2 / 3 * len(r)
    return dict(base=summ(base), test=summ(test), rising=summ(up), falling=summ(dn), test_years=test, base_years=base, passes=ok(base) and ok(test))

out = {"signals": {}, "coverage": {}}
for s in list(SIG) + ["land_growth"]:
    rs = "r_" + s
    out["signals"][s] = {"3y_net": judge(rs, 3), "1y_net": judge(rs, 1), "3y_raw": judge(rs, 3, "price_3_r")}
    out["coverage"][s] = int(f[s].notna().sum())
passed = [s for s in SIG if out["signals"][s]["3y_net"]["passes"]]
out["passed"] = passed
if passed:
    f["MONEY3"] = f[["r_" + s for s in passed]].mean(axis=1, skipna=True)
    f["MONEY3L"] = f[["r_" + s for s in passed] + ["r_land_growth"]].mean(axis=1, skipna=True)
    for m in ("MONEY3", "MONEY3L"):
        out["signals"][m] = {"3y_net": judge(m, 3), "1y_net": judge(m, 1), "3y_raw": judge(m, 3, "price_3_r")}
# how the ideas relate to each other and to price and momentum (are they new information?)
cols = list(SIG) + ["land_growth", "PRICE", "MOM", "PEOPLE", "LIFE"]
out["overlap_spearman"] = f[[c for c in cols if c in f]].corr("spearman").round(2).to_dict()
f.drop(columns=["lp", "vg"]).to_parquet("/home/claude/study/money_ideas_panel.parquet")
json.dump(out, open(f"{B}/studies/money_ideas_2026-12-10.json", "w"), indent=1, default=str)
print("located areas", len(areas), "of", len(set(idx.get_level_values(0))))
for s, v in out["signals"].items():
    a = v["3y_net"]
    print(f"{s:16s} 3y net base {a['base']} test {a['test']} | rising {a['rising']} falling {a['falling']} | pass {a['passes']} | 1y net test {v['1y_net']['test']}")
print("passed:", passed)

"""Money Gravity: where the money goes by home type (10 Dec 2026). Four ideas, fixed before the run, on the same area-year
panel and outcome as studies/money_ideas_2026-12-10 (3-year same-building price change, net of price level and momentum;
base: outcomes ending by 2020; test: start years 2021 on). Signals known by the end of each year; signs set in advance.

Family homes: flats of 2 bedrooms or more (penthouses too) and villas. Investor units: studios and 1-bedroom flats.
1 family_share    (+) family homes' share of the area's home sales value, last 2 years
  family_shift    (+) the change in that share against 2 years earlier
2 family_pull     (+) the area's growth in Dubai's family-home money minus its growth in Dubai's investor-unit money
                      (each: its share of Dubai's, last 2 years against the 2 before)
3 studio_premium  (-) studios and 1-bedrooms' median AED/m² against 2-bedroom-plus flats' (flats only), last 2 years
  premium_shift   (-) the change in that premium against 2 years earlier
4 bigger_buys     (+) median size (m²) of flats bought, last 2 years against the 2 before
Pass rule as before: net, 3 years, positive in base and test, right in two thirds of years in each.
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
B = "/home/claude/atlas-gps"
f = pd.read_parquet("/home/claude/study/money_ideas_panel.parquet")
idx = f.index
t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "ptype", "usage", "date", "price", "area", "rooms", "size"])
t = t[(t.grp == "Sales") & (t.usage == "Residential") & t.ptype.isin(["Unit", "Villa"]) & (t.date <= "2026-11-30")].copy()
t["year"] = t.date.dt.year; t["area"] = t.area.str.strip().str.lower()
rm = t.rooms.astype(str).str.strip()
fam_flat = (t.ptype == "Unit") & (rm.str.match(r"^[2-9] B/R$") | (rm == "PENTHOUSE"))
inv = (t.ptype == "Unit") & rm.isin(["Studio", "1 B/R"])
t["fam"] = fam_flat | (t.ptype == "Villa")
t["inv"] = inv
gs = lambda s: s.reindex(idx).fillna(0)
two = lambda s: gs(s) + gs(s).groupby(level=0).shift(1).fillna(0)
prev = lambda s: s.groupby(level=0).shift(2).fillna(0) + s.groupby(level=0).shift(3).fillna(0)
fv = t[t.fam].groupby(["area", "year"]).price.sum() / 1e6
iv = t[t.inv].groupby(["area", "year"]).price.sum() / 1e6
F2, I2 = two(fv), two(iv)
f["family_share"] = (F2 / (F2 + I2)).where((F2 + I2) > 20)
f["family_shift"] = f.family_share - f.family_share.groupby(level=0).shift(2)
def share_growth(v):
    s = gs(v)
    a, b = s + s.groupby(level=0).shift(1).fillna(0), prev(s)
    ta, tb = a.groupby(level=1).transform("sum"), b.groupby(level=1).transform("sum")
    return np.log((a / ta + 1e-5) / (b / tb + 1e-5)).where((a + b) > 10)
f["family_pull"] = share_growth(fv) - share_growth(iv)
fl = t[t.ptype == "Unit"].copy()
fl["ppsm"] = fl.price / fl["size"]
fl = fl[fl.ppsm.between(1500, 150000)]
def med2(mask):
    g = fl[mask].groupby(["area", "year"]).ppsm
    out = {}
    for (a, y), _ in g:
        pass
    m = fl[mask]
    rows = []
    for y in sorted(set(idx.get_level_values(1))):
        w = m[m.year.isin([y, y - 1])]
        s = w.groupby("area").ppsm.agg(["median", "size"])
        s = s[s["size"] >= 30]
        rows.append(s["median"].rename(lambda a: (a, y)))
    r = pd.concat(rows)
    r.index = pd.MultiIndex.from_tuples(r.index, names=["area", "year"])
    return r.reindex(idx)
pi, pf = med2(fl.inv), med2(fam_flat.reindex(fl.index, fill_value=False))
f["studio_premium"] = np.log(pi / pf)
f["premium_shift"] = f.studio_premium - f.studio_premium.groupby(level=0).shift(2)
def size2():
    rows = []
    for y in sorted(set(idx.get_level_values(1))):
        a = fl[fl.year.isin([y, y - 1])].groupby("area")["size"].agg(["median", "size"])
        b = fl[fl.year.isin([y - 2, y - 3])].groupby("area")["size"].agg(["median", "size"])
        j = a.join(b, rsuffix="_b")
        j = j[(j["size"] >= 30) & (j["size_b"] >= 30)]
        rows.append(np.log(j["median"] / j["median_b"]).rename(lambda a: (a, y)))
    r = pd.concat(rows); r.index = pd.MultiIndex.from_tuples(r.index, names=["area", "year"])
    return r.reindex(idx)
f["bigger_buys"] = size2()

SIG = {"family_share": 1, "family_shift": 1, "family_pull": 1, "studio_premium": -1, "premium_shift": -1, "bigger_buys": 1}
for s, sign in SIG.items():
    r = f.groupby(level=1)[s].rank(pct=True)
    f["r_" + s] = r if sign > 0 else 1 - r
yr = f.index.get_level_values(1)
o2 = "price_3_r"; f["net2"] = np.nan
for y, g in f.groupby(level=1):
    q = g[[o2, "PRICE", "MOM", "PEOPLE", "LIFE"]].dropna()
    if len(q) >= 15:
        X = np.column_stack([np.ones(len(q)), q.PRICE, q.MOM.fillna(.5), q.PEOPLE, q.LIFE])
        b, *_ = np.linalg.lstsq(X, q[o2].values, rcond=None)
        f.loc[q.index, "net2"] = q[o2] - X @ b
def yearly(s, o, mask):
    r = {}
    for y, g in f[mask].groupby(level=1):
        g = g[[s, o]].dropna()
        if len(g) >= 15:
            r[int(y)] = round(spearmanr(g[s], g[o]).statistic, 3)
    return r
summ = lambda r: dict(mean=round(float(np.mean(list(r.values()))), 3) if r else None, right=f"{sum(v > 0 for v in r.values())}/{len(r)}")
ok = lambda r: bool(r) and np.mean(list(r.values())) > 0 and sum(v > 0 for v in r.values()) >= 2 / 3 * len(r)
def judge(s, k=3, col=None):
    col = col or f"price_{k}_net"
    base = yearly(s, col, (yr <= 2020 - k) & f[col].notna()); test = yearly(s, col, (yr >= 2021) & f[col].notna())
    up = yearly(s, col, f.up & (yr <= 2020 - k)); dn = yearly(s, col, ~f.up & (yr <= 2020 - k))
    return dict(base=summ(base), test=summ(test), rising=summ(up), falling=summ(dn), base_years=base, test_years=test, passes=ok(base) and ok(test))
out = {"signals": {}, "coverage": {s: int(f[s].notna().sum()) for s in SIG}}
for s in SIG:
    rs = "r_" + s
    out["signals"][s] = {"3y_net": judge(rs, 3), "1y_net": judge(rs, 1), "3y_raw": judge(rs, 3, "price_3_r"),
                         "3y_beyond_people_life": judge(rs, 3, "net2")}
passed = [s for s in SIG if out["signals"][s]["3y_net"]["passes"]]
out["passed"] = passed
f["MONEYT"] = f[["r_gifts_per_home"] + ["r_" + s for s in passed]].mean(axis=1, skipna=True)
out["signals"]["gifts + passed"] = {"3y_net": judge("MONEYT", 3), "1y_net": judge("MONEYT", 1), "3y_beyond_people_life": judge("MONEYT", 3, "net2")}
out["overlap_spearman"] = f[list(SIG) + ["gifts_per_home", "PRICE", "MOM", "PEOPLE", "LIFE"]].corr("spearman").round(2).to_dict()
json.dump(out, open(f"{B}/studies/money_types_2026-12-10.json", "w"), indent=1, default=str)
f.to_parquet("/home/claude/study/money_types_panel.parquet")
for s, v in out["signals"].items():
    a = v["3y_net"]
    print(f"{s:15s} 3y net base {a['base']} test {a['test']} | rising {a['rising']} falling {a['falling']} | pass {a['passes']} | beyond P+L test {v['3y_beyond_people_life']['test']}")
print("passed:", passed, "coverage", out["coverage"])

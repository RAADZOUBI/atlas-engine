"""Gravity Clock test: learn on 2008-2020, test on 2021-2025, frozen in between.

Area-year panel, every DLD area with 30+ home sales a year. Signals were fixed before this run:
  Money (early)  land purchases (value, last 2 years vs the 2 before), launches by experienced developers (units launched
                 in the last 2 years by developers with 5+ completed projects, per completed home), formation
  Life (proxy)   offices and shops bought (count, last 2 years vs the 2 before). Brand and shop-rent data are not in hand.
  People (late)  holding, occupancy, renewal share
  Supply (brake) homes under construction per completed home (the register's filed dates as known then are not kept,
                 so the year-weighted version cannot be back-tested; this is its closest stand-in)
  Reading        price level, last year's price change
Outcome: the area's price change over 1, 3 and 5 years, measured building by building.
Strict split: a base year counts only if its outcome ends by 2020 (k=1: up to 2019, k=3: 2017, k=5: 2015).
Models are linear on within-year ranks, fitted on base years, then scored on 2021+ test years.
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
B = "/home/claude/atlas-gps"
t = pd.read_parquet(f"{B}/data/store/tx.parquet")
t = t[(t.date >= "2006-01-01") & (t.date <= "2026-11-30")].copy()
t["year"] = t.date.dt.year
t["area"] = t.area.str.strip().str.lower()
res_ = t[(t.usage == "Residential")]
S = res_[(res_.grp == "Sales") & res_.ptype.isin(["Unit", "Villa"])].copy()
S["ppsm"] = S.price / S["size"]
S = S[S.ppsm.between(1500, 150000) & S.pn.notna() & (S.bname.fillna("") != "")]
S["bkey"] = S.pn.astype("Int64").astype(str) + "|" + S.bname.str.upper().str.strip()
bm = S.groupby(["area", "bkey", "year"]).ppsm.agg(["median", "size"]).reset_index()
bm = bm[bm["size"] >= 5]
def area_change(k):
    a = bm.merge(bm, on=["area", "bkey"], suffixes=("", "_k"))
    a = a[a.year_k == a.year + k]
    a["lc"] = np.log(a["median_k"] / a["median"]); a["w"] = np.minimum(a["size"], a["size_k"])
    g = a.groupby(["area", "year"]).apply(lambda d: pd.Series({"chg": np.average(d.lc, weights=d.w), "nb": len(d)}), include_groups=False)
    return g[g.nb >= 3].chg
chg = {k: area_change(k) for k in (1, 3, 5)}

years = range(2008, 2027)
f = pd.DataFrame(index=pd.MultiIndex.from_product([sorted(S.area.unique()), years], names=["area", "year"]))
ns = S.groupby(["area", "year"]).size()
f["n_sales"] = ns
f["price"] = S.groupby(["area", "year"]).ppsm.median()
m1 = chg[1].copy(); m1.index = pd.MultiIndex.from_arrays([m1.index.get_level_values(0), m1.index.get_level_values(1) + 1])
f["momentum"] = m1.reindex(f.index)
def two_year_growth(s):
    s = s.reindex(f.index).fillna(0)
    a = s + s.groupby(level=0).shift(1).fillna(0)
    b = s.groupby(level=0).shift(2).fillna(0) + s.groupby(level=0).shift(3).fillna(0)
    return np.log((a + 1) / (b + 1))
f["formation"] = np.log((ns + 1) / (ns.groupby(level=0).shift(1) + 1)).reindex(f.index) - f.momentum
L = t[(t.grp == "Sales") & (t.ptype == "Land")]
f["land_growth"] = two_year_growth(L.groupby(["area", "year"]).price.sum() / 1e6)
C = t[(t.grp == "Sales") & (t.usage == "Commercial") & (t.ptype == "Unit")]
f["commercial_growth"] = two_year_growth(C.groupby(["area", "year"]).size())

p = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False)
p["units"] = pd.to_numeric(p.no_of_units, errors="coerce")
p["start"] = pd.to_datetime(p.project_start_date, errors="coerce")
p["done"] = pd.to_datetime(p.completion_date.where(p.completion_date.notna(), p.project_end_date), errors="coerce")
p["done"] = p.done.where(p.project_status.str.upper().isin(["FINISHED", "COMPLETED"]) | (p.done <= "2026-07-06"))
p["area"] = p.area_name_en.str.strip().str.lower()
p = p[p.units > 0]
cu, uc, dl = {}, {}, {}
for y in years:
    end = pd.Timestamp(f"{y}-12-31")
    cu[y] = p[p.done <= end].groupby("area").units.sum()
    uc[y] = p[(p.start <= end) & ~(p.done <= end)].groupby("area").units.sum()
    exp = p[p.done <= end].groupby("developer_number").size()
    expd = set(exp[exp >= 5].index)
    dl[y] = p[(p.start > end - pd.DateOffset(years=2)) & (p.start <= end) & p.developer_number.isin(expd)].groupby("area").units.sum()
stack = lambda d: pd.concat(d, names=["year", "area"]).swaplevel().reindex(f.index)
cu, uc, dl = stack(cu), stack(uc).fillna(0), stack(dl).fillna(0)
f["dev_launches"] = (dl / cu).where(cu >= 200)
f["supply"] = (uc / cu).where(cu >= 200)

r = pd.read_csv(f"{B}/data/dubai/rent_area_year.csv"); r["area"] = r.area.str.strip().str.lower()
r = r.groupby(["area", "year"]).sum(numeric_only=True).reindex(f.index)
f["renewal_share"] = r.renew / (r.new + r.renew)
f["occupancy"] = (r.active_dec31 / cu).where(cu >= 200).clip(upper=1.5)
ready = S[S.reg == "Existing Properties"].groupby(["area", "year"]).size().reindex(f.index).fillna(0)
f["holding"] = -(ready / cu).where(cu >= 200)
for k in (1, 3, 5):
    f[f"out_{k}"] = chg[k].reindex(f.index)
f = f[f.n_sales >= 30].copy()

yr = f.index.get_level_values(1)
pct = lambda c: f.groupby(level=1)[c].rank(pct=True)
gear = lambda cols: pd.concat([pct(c) for c in cols], axis=1).mean(axis=1, skipna=True)
f["MONEY"] = gear(["land_growth", "dev_launches", "formation"])
f["LIFE"] = gear(["commercial_growth"])
f["PEOPLE"] = gear(["holding", "occupancy", "renewal_share"])
f["SUPPLY"] = pct("supply")
f["PRICE"] = pct("price")
f["MOM"] = pct("momentum")
f["PULL"] = f[["MONEY", "LIFE", "PEOPLE"]].mean(axis=1)
f["PULL_VS_SUPPLY"] = f.PULL - f.SUPPLY
f["PEOPLE_GAP"] = f.PEOPLE - f.PRICE
f["dPEOPLE"] = f.PEOPLE - f.PEOPLE.groupby(level=0).shift(1)

MODELS = {"A price only": ["PRICE", "MOM"], "B + supply": ["PRICE", "MOM", "SUPPLY"],
          "C + gears": ["PRICE", "MOM", "SUPPLY", "MONEY", "LIFE", "PEOPLE"]}
out = {"areas": int(f.index.get_level_values(0).nunique()), "area_years": len(f), "models": {}, "signals": {}, "stages": {}}
def yearly(sig, o, mask):
    rs = {}
    for y, g in f[mask].groupby(level=1):
        g = g[[sig, o]].dropna()
        if len(g) >= 15:
            rs[int(y)] = round(spearmanr(g[sig], g[o]).statistic, 3)
    return rs
for k in (1, 3, 5):
    o = f"out_{k}"
    f[f"{o}_pct"] = f.groupby(level=1)[o].rank(pct=True)
    base = (yr <= 2020 - k) & f[o].notna()
    test = (yr >= 2021) & f[o].notna()
    for name, cols in MODELS.items():
        d = f[base][cols + [f"{o}_pct"]].dropna()
        X = np.column_stack([np.ones(len(d))] + [d[c] for c in cols])
        beta, *_ = np.linalg.lstsq(X, d[f"{o}_pct"].values, rcond=None)
        f["_pred"] = np.column_stack([np.ones(len(f))] + [f[c].fillna(0.5) for c in cols]) @ beta
        rb, rt = yearly("_pred", o, base), yearly("_pred", o, test)
        out["models"][f"{name} | {k}y"] = dict(weights=dict(zip(["const"] + cols, np.round(beta, 3))), base_mean=round(np.mean(list(rb.values())), 3),
                                              base_right=f"{sum(v > 0 for v in rb.values())}/{len(rb)}", test=rt,
                                              test_mean=round(np.mean(list(rt.values())), 3) if rt else None)
    for s in ["MONEY", "LIFE", "PEOPLE", "SUPPLY", "PULL", "PULL_VS_SUPPLY", "PEOPLE_GAP", "land_growth", "dev_launches",
              "formation", "commercial_growth", "holding", "occupancy", "renewal_share", "supply", "PRICE", "MOM"]:
        rb, rt = yearly(s, o, (yr <= 2020) & f[o].notna()), yearly(s, o, test)
        out["signals"][f"{s} | {k}y"] = dict(base_mean=round(np.mean(list(rb.values())), 3) if rb else None,
                                            base_right=f"{sum(v > 0 for v in rb.values())}/{len(rb)}",
                                            test=rt, test_mean=round(np.mean(list(rt.values())), 3) if rt else None)

# Clock stages (rules fixed before the run)
def stage(r):
    M, Li, P, dP = r.MONEY, r.LIFE, r.PEOPLE, r.dPEOPLE
    if pd.isna(M) or pd.isna(P):
        return None
    if M >= 0.6 and P < 0.4:
        return "Frontier"
    if M >= 0.5 and (Li if pd.notna(Li) else 0.5) >= 0.5 and P >= 0.4:
        return "Rising"
    if P >= 0.6 and M < 0.5:
        return "Mature"
    if P < 0.4 and M < 0.4 and pd.notna(dP) and dP < 0:
        return "Fading"
    if M >= 0.4:
        return "Forming"
    return "Steady"
f["stage"] = f.apply(stage, axis=1)
for k in (1, 3):
    o = f"out_{k}"
    f["rel"] = f[o] - f.groupby(level=1)[o].transform("median")
    for per, mask in (("base", yr <= 2020), ("test", yr >= 2021)):
        g = f[mask & f.rel.notna()].groupby("stage").rel.agg(["median", "size"])
        out["stages"][f"{per} | {k}y"] = {s: dict(median_vs_year_pts=round(100 * v["median"], 1), area_years=int(v["size"])) for s, v in g.iterrows()}
        hi = f[mask & f.rel.notna() & (f.SUPPLY >= 0.67)].rel.median(); lo = f[mask & f.rel.notna() & (f.SUPPLY <= 0.33)].rel.median()
        out["stages"][f"{per} | {k}y"]["supply high third vs low third, pts"] = round(100 * (hi - lo), 1)
json.dump(out, open("/home/claude/study/gravity_clock.json", "w"), indent=1, default=str)
f.drop(columns=["_pred"]).to_parquet("/home/claude/study/gravity_clock_panel.parquet")
print("areas", out["areas"], "area-years", out["area_years"])
for m, v in out["models"].items():
    tm = v["test_mean"]
    print(f"{m:22s} base {v['base_mean']:+.3f} [{v['base_right']}]  test {('%+.3f' % tm) if tm is not None else ' na'}  {v['test']}")
print()
for s, v in out["signals"].items():
    if s.endswith("3y") or s.endswith("1y"):
        tm = v["test_mean"]
        print(f"{s:28s} base {v['base_mean']:+.3f} [{v['base_right']}]  test {('%+.3f' % tm) if tm is not None else ' na'}  {v['test']}")
print()
for k, v in out["stages"].items():
    print(k, v)

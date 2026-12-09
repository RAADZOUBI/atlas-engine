"""Gravity v2, area test: the Gravity Window and the Gravity Gap.

Each DLD area at each year-end 2010-2025 gets its Pull from data known then:
  People  renewal share, individual (not company) tenants, lease growth (net arrivals), occupancy (active leases per
          completed unit), holding (fewer ready resales per completed unit)
  Money   sales growth, formation (sales growth minus price change)
Window = Pull rising faster than price over the last year:  rank(change in Pull) - rank(price change)
Gap    = Pull ahead of price level:                        rank(Pull) - rank(price level)
Outcomes over the next 1, 2, 3 years: price change measured building by building (so the mix of what sold does not
count as a price change), total return (price + rent yield), and rent growth.
Every signal is judged on its own and beyond cheapness and momentum (outcome first cleared of what price level and
last year's change predict), by year, and by market phase: 2010-13 boom, 2014-19 slide, 2020-25 boom and slowdown.
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
B = "/home/claude/atlas-gps"
t = pd.read_parquet(f"{B}/data/store/tx.parquet")
t = t[(t.usage == "Residential") & (t.date <= "2026-11-30")].copy()
t["year"] = t.date.dt.year
t["area"] = t.area.str.strip().str.lower()
S = t[(t.grp == "Sales") & t.ptype.isin(["Unit", "Villa"])].copy()
S["ppsm"] = S.price / S["size"]
S = S[S.ppsm.between(1500, 150000)]
S["bkey"] = S.pn.astype("Int64").astype(str) + "|" + S.bname.fillna("").str.upper().str.strip()
S = S[S.pn.notna() & (S.bname.fillna("") != "")]

bm = S.groupby(["area", "bkey", "year"]).ppsm.agg(["median", "size"]).reset_index()
bm = bm[bm["size"] >= 5]
def area_change(k):
    a = bm.merge(bm, on=["area", "bkey"], suffixes=("", "_k"))
    a = a[a.year_k == a.year + k]
    a["lc"] = np.log(a["median_k"] / a["median"]); a["w"] = np.minimum(a["size"], a["size_k"])
    g = a.groupby(["area", "year"]).apply(lambda d: pd.Series({"chg": np.average(d.lc, weights=d.w), "nb": len(d)}), include_groups=False)
    return g[g.nb >= 3].chg
chg = {k: area_change(k) for k in (1, 2, 3)}

years = range(2009, 2027)
f = pd.DataFrame(index=pd.MultiIndex.from_product([sorted(S.area.unique()), years], names=["area", "year"]))
ns = S.groupby(["area", "year"]).size()
f["n_sales"] = ns
f["price"] = S.groupby(["area", "year"]).ppsm.median()
m1 = chg[1].copy(); m1.index = pd.MultiIndex.from_arrays([m1.index.get_level_values(0), m1.index.get_level_values(1) + 1])
f["momentum"] = m1.reindex(f.index)
f["sales_growth"] = np.log((ns + 1) / (ns.groupby(level=0).shift(1) + 1)).reindex(f.index)
f["formation"] = f.sales_growth - f.momentum

r = pd.read_csv(f"{B}/data/dubai/rent_area_year.csv"); r["area"] = r.area.str.strip().str.lower()
r = r.groupby(["area", "year"]).sum(numeric_only=True).reindex(f.index)
f["renewal_share"] = r.renew / (r.new + r.renew)
f["person_share"] = r.person / (r.person + r.company)
f["lease_growth"] = np.log((r.active_dec31 + 1) / (r.active_dec31.groupby(level=0).shift(1) + 1))
f["rent_psm"] = (r.rent_sum / r.area_sum).where(r.n_rent >= 30)
f["yield"] = f.rent_psm / f.price

# completed units per area-year (register: units and completion date; area from the register name)
p = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False)
p["units"] = pd.to_numeric(p.no_of_units, errors="coerce")
p["done"] = pd.to_datetime(p.completion_date.where(p.completion_date.notna(), p.project_end_date), errors="coerce")
p["area"] = p.area_name_en.str.strip().str.lower()
p = p[p.units > 0]
cu = {}
for y in years:
    d = p[p.done <= f"{y}-12-31"]
    cu[y] = d.groupby("area").units.sum()
cu = pd.concat(cu, names=["year", "area"]).swaplevel().reindex(f.index)
f["occupancy"] = (r.active_dec31 / cu).where(cu >= 200).clip(upper=1.5)
ready = S[S.reg == "Existing Properties"].groupby(["area", "year"]).size().reindex(f.index).fillna(0)
f["holding"] = -(ready / cu).where(cu >= 200)

for k in (1, 2, 3):
    f[f"price_{k}y"] = chg[k].reindex(f.index)
    f[f"total_{k}y"] = f[f"price_{k}y"] + k * f["yield"].clip(upper=0.15)
    rp = f.rent_psm.groupby(level=0).shift(-k)
    f[f"rent_{k}y"] = np.log(rp / f.rent_psm)
f = f[f.n_sales >= 30].copy()

def pct(col):
    return f.groupby(level=1)[col].rank(pct=True)
PEOPLE = ["renewal_share", "person_share", "lease_growth", "occupancy", "holding"]
MONEY = ["sales_growth", "formation"]
f["people"] = pd.concat([pct(c) for c in PEOPLE], axis=1).mean(axis=1, skipna=True)
f["money"] = pd.concat([pct(c) for c in MONEY], axis=1).mean(axis=1)
f["pull"] = pd.concat([f.people, f.money], axis=1).mean(axis=1)
for c in ["people", "money", "pull"]:
    f[f"d_{c}"] = f[c] - f[c].groupby(level=0).shift(1)
f["price_level"] = pct("price")
f["mom_pct"] = pct("momentum")
for c in ["people", "pull"]:
    f[f"window_{c}"] = f.groupby(level=1)[f"d_{c}"].rank(pct=True) - f.mom_pct
    f[f"gap_{c}"] = pct(c) - f.price_level

def residualize(out):
    res = pd.Series(np.nan, index=f.index)
    for y, g in f.groupby(level=1):
        g = g[[out, "price_level", "momentum"]].dropna()
        if len(g) < 15:
            continue
        X = np.column_stack([np.ones(len(g)), g.price_level, g.momentum])
        beta, *_ = np.linalg.lstsq(X, g[out].values, rcond=None)
        res.loc[g.index] = g[out].values - X @ beta
    return res
OUT = [f"{m}_{k}y" for m in ("price", "total", "rent") for k in (1, 2, 3)]
for o in OUT:
    f[f"res_{o}"] = residualize(o)

PHASES = {"2010-13 boom": (2010, 2013), "2014-19 slide": (2014, 2019), "2020-25": (2020, 2025)}
def yearly(sig, out):
    rs = {}
    for y, g in f.groupby(level=1):
        g = g[[sig, out]].dropna()
        if len(g) >= 15:
            rs[y] = spearmanr(g[sig], g[out]).statistic
    return pd.Series(rs, dtype=float)

SIGS = ["window_people", "window_pull", "gap_people", "gap_pull", "people", "money", "pull", "d_people", "d_money"] + PEOPLE + MONEY + ["yield", "price_level", "momentum"]
res = {}
for s in SIGS:
    res[s] = {}
    for o in OUT:
        for kind, col in (("raw", o), ("beyond", f"res_{o}")):
            ys = yearly(s, col)
            res[s][f"{kind}_{o}"] = dict(mean=round(ys.mean(), 3) if len(ys) else None, right=f"{int((ys > 0).sum())}/{len(ys)}",
                                         phases={ph: round(ys[(ys.index >= a) & (ys.index <= b)].mean(), 3) if ((ys.index >= a) & (ys.index <= b)).any() else None
                                                 for ph, (a, b) in PHASES.items()})
json.dump(dict(areas=int(f.index.get_level_values(0).nunique()), area_years=len(f), results=res),
          open("/home/claude/study/gravity_window_gap.json", "w"), indent=1, default=str)
f.to_parquet("/home/claude/study/gravity_area_panel.parquet")
print("areas", f.index.get_level_values(0).nunique(), "area-years", len(f))
def show(out_list, kind):
    print(f"\n{kind}: mean rank by year [years right]  | phases 2010-13 / 2014-19 / 2020-25")
    for s in SIGS:
        line = f"{s:15s}"
        for o in out_list:
            v = res[s][f"{kind}_{o}"]
            ph = "/".join(f"{x:+.2f}" if x is not None else "  na " for x in v["phases"].values())
            line += f" | {o}: {v['mean']:+.3f} [{v['right']}] {ph}" if v["mean"] is not None else f" | {o}: na"
        print(line)
show(["price_2y", "total_2y", "rent_2y"], "raw")
show(["price_2y", "total_2y", "rent_2y"], "beyond")

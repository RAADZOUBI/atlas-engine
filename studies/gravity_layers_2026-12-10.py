"""Gravity layers test (10 Dec 2026): each layer against its own outcome, with a market-phase switch.

Fixed before the run.
Market phase, Dubai-wide, at year y (known at the end of y):
  dP = same-building price change from y-1 to y (all areas pooled); dV = change in home sales count (2026: Jan-Nov vs Jan-Nov).
  Rising dP>0 and dV>0 | Peak dP>0 and dV<=0 | Falling dP<=0 and dV<=0 | Bottom dP<=0 and dV>0.  Up = dP>0, Down = dP<=0.
Layers (each the mean of within-year ranks):
  MONEY  land purchases (value, last 2 years vs the 2 before), formation (sales growth beyond price), offices and shops bought.
         Launches by experienced developers are dropped (failed on 10 Dec).
  PEOPLE holding, occupancy, renewal share.
  LIFE   rent per m2 beyond what the age of the area's homes explains, and rent change last year beyond Dubai's.
  YIELD  rent per m2 / sale price per m2: what living there costs against what owning costs (Life against price).
  Each layer's direction: its rank change from last year.
Own outcomes:
  Money  -> future sales count (next k years vs last k years) and price change.
  People -> price change and rent change in Down years (resilience). No weights are learned, so every Down year is a test.
  Life   -> rent change over k years.
  Yield  -> price change, by phase (catch-up).
Phase models: linear on ranks, fitted separately on base Up years and base Down years (outcome ends by 2020),
then each 2021+ year is scored with the model of its own phase. Compared with one pooled model.
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
B = "/home/claude/atlas-gps"
t = pd.read_parquet(f"{B}/data/store/tx.parquet")
t = t[(t.date >= "2006-01-01") & (t.date <= "2026-11-30")].copy()
t["year"] = t.date.dt.year
t["area"] = t.area.str.strip().str.lower()
res_ = t[t.usage == "Residential"]
H = res_[(res_.grp == "Sales") & res_.ptype.isin(["Unit", "Villa"])].copy()
S = H.copy()
S["ppsm"] = S.price / S["size"]
S = S[S.ppsm.between(1500, 150000) & S.pn.notna() & (S.bname.fillna("") != "")]
S["bkey"] = S.pn.astype("Int64").astype(str) + "|" + S.bname.str.upper().str.strip()
bm = S.groupby(["area", "bkey", "year"]).ppsm.agg(["median", "size"]).reset_index()
bm = bm[bm["size"] >= 5]
pairs = {}
def matched(k):
    a = bm.merge(bm, on=["area", "bkey"], suffixes=("", "_k"))
    a = a[a.year_k == a.year + k]
    a["lc"] = np.log(a["median_k"] / a["median"]); a["w"] = np.minimum(a["size"], a["size_k"])
    return a
def area_change(k):
    a = matched(k)
    g = a.groupby(["area", "year"]).apply(lambda d: pd.Series({"chg": np.average(d.lc, weights=d.w), "nb": len(d)}), include_groups=False)
    return g[g.nb >= 3].chg
chg = {k: area_change(k) for k in (1, 3, 5)}

# Dubai phase
a1 = matched(1)
dP = a1.groupby("year_k").apply(lambda d: np.average(d.lc, weights=d.w), include_groups=False)
cnt = H.groupby("year").size().astype(float)
cnt_jn = H[H.date.dt.month <= 11].groupby("year").size().astype(float)
dV = np.log(cnt / cnt.shift(1))
dV[2026] = np.log(cnt_jn[2026] / cnt_jn[2025])
offplan = H.groupby("year").reg.apply(lambda s: (s == "Off-Plan Properties").mean())
ph = pd.DataFrame({"dP": dP, "dV": dV, "offplan_share": offplan}).loc[2008:2026]
ph["phase"] = np.select([(ph.dP > 0) & (ph.dV > 0), (ph.dP > 0), (ph.dV <= 0)], ["Rising", "Peak", "Falling"], "Bottom")
ph["up"] = ph.dP > 0

years = range(2008, 2027)
f = pd.DataFrame(index=pd.MultiIndex.from_product([sorted(S.area.unique()), years], names=["area", "year"]))
ns_all = H.groupby(["area", "year"]).size().reindex(f.index).fillna(0)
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
cu, uc, age = {}, {}, {}
for y in years:
    end = pd.Timestamp(f"{y}-12-31")
    d = p[p.done <= end]
    cu[y] = d.groupby("area").units.sum()
    uc[y] = p[(p.start <= end) & ~(p.done <= end)].groupby("area").units.sum()
    age[y] = d.assign(a=(end - d.done).dt.days / 365.25 * d.units).groupby("area").a.sum() / cu[y]
stack = lambda d: pd.concat(d, names=["year", "area"]).swaplevel().reindex(f.index)
cu, uc, age = stack(cu), stack(uc).fillna(0), stack(age)
f["supply"] = (uc / cu).where(cu >= 200)
f["stock_age"] = age.where(cu >= 200)

r = pd.read_csv(f"{B}/data/dubai/rent_area_year.csv"); r["area"] = r.area.str.strip().str.lower()
r = r.groupby(["area", "year"]).sum(numeric_only=True).reindex(f.index)
f["renewal_share"] = r.renew / (r.new + r.renew)
f["occupancy"] = (r.active_dec31 / cu).where(cu >= 200).clip(upper=1.5)
ready = S[S.reg == "Existing Properties"].groupby(["area", "year"]).size().reindex(f.index).fillna(0)
f["holding"] = -(ready / cu).where(cu >= 200)
rp = (r.rent_sum / r.area_sum).where((r.n_rent >= 100) & (r.area_sum > 0))
f["rent_ppsm"] = rp
lr = np.log(rp)
f["rent_mom"] = lr - lr.groupby(level=0).shift(1)
f["rent_mom"] = f.rent_mom - f.groupby(level=1).rent_mom.transform("median")
def age_resid(g):
    d = g[["lr", "stock_age"]].dropna()
    out = pd.Series(np.nan, index=g.index)
    if len(d) >= 15:
        X = np.column_stack([np.ones(len(d)), d.stock_age])
        b, *_ = np.linalg.lstsq(X, d.lr.values, rcond=None)
        out[d.index] = d.lr - X @ b
    return out
f["lr"] = lr
f["rent_adj"] = f.groupby(level=1, group_keys=False).apply(age_resid)
f["yield"] = rp / f.price

# outcomes
for k in (1, 3, 5):
    f[f"price_{k}"] = chg[k].reindex(f.index)
    fut = sum(ns_all.groupby(level=0).shift(-j) for j in range(1, k + 1)) / k
    past = sum(ns_all.groupby(level=0).shift(j) for j in range(0, k)) / k
    ok = (f.index.get_level_values(1) + k) <= 2025
    f[f"sales_{k}"] = np.log((fut + 1) / (past + 1)).where(ok)
    f[f"rent_{k}"] = (lr.groupby(level=0).shift(-k) - lr).where((f.index.get_level_values(1) + k) <= 2026)
f = f[f.n_sales >= 30].copy()
f = f.join(ph[["phase", "up"]], on="year")

pct = lambda c: f.groupby(level=1)[c].rank(pct=True)
gear = lambda cols: pd.concat([pct(c) for c in cols], axis=1).mean(axis=1, skipna=True)
f["MONEY"] = gear(["land_growth", "formation", "commercial_growth"])
f["PEOPLE"] = gear(["holding", "occupancy", "renewal_share"])
f["LIFE"] = gear(["rent_adj", "rent_mom"])
f["YIELD"] = pct("yield")
f["SUPPLY"], f["PRICE"], f["MOM"] = pct("supply"), pct("price"), pct("momentum")
for g in ("MONEY", "PEOPLE", "LIFE"):
    f["d" + g] = f[g] - f[g].groupby(level=0).shift(1)
yr = f.index.get_level_values(1)

def yearly(sig, o, mask):
    rs = {}
    for y, g in f[mask].groupby(level=1):
        g = g[[sig, o]].dropna()
        if len(g) >= 15:
            rs[int(y)] = round(spearmanr(g[sig], g[o]).statistic, 3)
    return rs
def summ(rs):
    if not rs:
        return dict(mean=None, right="0/0", years={})
    return dict(mean=round(float(np.mean(list(rs.values()))), 3), right=f"{sum(v > 0 for v in rs.values())}/{len(rs)}", years=rs)

out = {"phases": {int(y): dict(dP=round(v.dP, 3), dV=round(v.dV, 3), offplan=round(v.offplan_share, 2), phase=v.phase) for y, v in ph.iterrows()},
       "areas": int(f.index.get_level_values(0).nunique()), "area_years": len(f), "own": {}, "by_phase": {}, "models": {}}

# 1. each layer against its own outcome (base = outcome ends by 2020; test = 2021+)
OWN = [("MONEY", "sales"), ("dMONEY", "sales"), ("MONEY", "price"), ("land_growth", "sales"), ("land_growth", "price"),
       ("LIFE", "rent"), ("dLIFE", "rent"), ("rent_adj", "rent"), ("rent_mom", "rent"), ("LIFE", "price"),
       ("PEOPLE", "price"), ("dPEOPLE", "price"), ("PEOPLE", "rent"), ("holding", "price")]
for k in (1, 3):
    for s, o in OWN:
        oc = f"{o}_{k}"
        out["own"][f"{s} -> {o} {k}y"] = dict(base=summ(yearly(s, oc, (yr <= 2020 - k) & f[oc].notna())), test=summ(yearly(s, oc, (yr >= 2021) & f[oc].notna())))
# People resilience: Down years only, two separate falls
for k in (1, 3):
    for s in ("PEOPLE", "holding", "occupancy", "renewal_share", "YIELD", "LIFE", "PRICE", "SUPPLY"):
        for o in ("price", "rent"):
            oc = f"{o}_{k}"
            for nm, m in (("2008-11 fall", (yr <= 2011)), ("2015-20 fall", (yr >= 2014) & (yr <= 2020))):
                out["own"][f"DOWN {s} -> {o} {k}y | {nm}"] = summ(yearly(s, oc, m & ~f.up & f[oc].notna()))
# 2. every signal against price, by phase
SIG = ["MONEY", "PEOPLE", "LIFE", "YIELD", "SUPPLY", "PRICE", "MOM", "dMONEY", "dPEOPLE", "dLIFE", "land_growth", "holding", "rent_mom", "rent_adj"]
for k in (1, 3):
    oc = f"price_{k}"
    for s in SIG:
        out["by_phase"][f"{s} | {k}y"] = {
            "base Up": summ(yearly(s, oc, (yr <= 2020 - k) & f.up & f[oc].notna())),
            "base Down": summ(yearly(s, oc, (yr <= 2020 - k) & ~f.up & f[oc].notna())),
            "test": summ(yearly(s, oc, (yr >= 2021) & f[oc].notna()))}
# 3. phase models vs pooled
MODELS = {"A price": ["PRICE", "MOM"], "B +supply": ["PRICE", "MOM", "SUPPLY"],
          "C +layers": ["PRICE", "MOM", "SUPPLY", "MONEY", "PEOPLE", "LIFE", "YIELD"]}
def fit(d, cols, o):
    d = d[cols + [o]].dropna()
    X = np.column_stack([np.ones(len(d))] + [d[c] for c in cols])
    return np.linalg.lstsq(X, d[o].values, rcond=None)[0], len(d)
for k in (1, 3, 5):
    o = f"price_{k}"; f[o + "_r"] = f.groupby(level=1)[o].rank(pct=True)
    base = (yr <= 2020 - k) & f[o].notna()
    for name, cols in MODELS.items():
        Xall = np.column_stack([np.ones(len(f))] + [f[c].fillna(0.5) for c in cols])
        bp, n_all = fit(f[base], cols, o + "_r")
        bu, nu = fit(f[base & f.up], cols, o + "_r")
        bd, nd = fit(f[base & ~f.up], cols, o + "_r")
        f["_pool"] = Xall @ bp
        f["_phase"] = np.where(f.up, Xall @ bu, Xall @ bd)
        test = (yr >= 2021) & f[o].notna()
        out["models"][f"{name} | {k}y"] = dict(
            pooled=summ(yearly("_pool", o, test)), phase=summ(yearly("_phase", o, test)),
            weights_up=dict(zip(["const"] + cols, np.round(bu, 3))), weights_down=dict(zip(["const"] + cols, np.round(bd, 3))),
            fit_rows=dict(all=n_all, up=nu, down=nd))
json.dump(out, open("/home/claude/study/gravity_layers.json", "w"), indent=1, default=str)
f.drop(columns=["_pool", "_phase"]).to_parquet("/home/claude/study/gravity_layers_panel.parquet")

print("areas", out["areas"], "area-years", out["area_years"])
print(ph.round(3).to_string())
def line(lbl, s):
    m = s["mean"]
    return f"{lbl} {('%+.3f' % m) if m is not None else '  na '} [{s['right']}]"
print("\nOWN OUTCOMES")
for key, v in out["own"].items():
    if key.startswith("DOWN"):
        print(f"{key:52s} {line('', v)} {v['years']}")
    else:
        print(f"{key:30s} {line('base', v['base'])}  {line('test', v['test'])}  {v['test']['years']}")
print("\nBY PHASE (price)")
for key, v in out["by_phase"].items():
    print(f"{key:16s} {line('baseUp', v['base Up'])} {v['base Up']['years']}  {line('baseDown', v['base Down'])}  {line('test', v['test'])}")
print("\nMODELS")
for key, v in out["models"].items():
    print(f"{key:16s} {line('pooled', v['pooled'])}  {line('phase', v['phase'])}  {v['phase']['years']}  rows {v['fit_rows']}")

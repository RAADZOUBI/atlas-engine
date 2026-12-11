"""Engine v4 (11 Dec 2026): Return for off-plan buyers. Fixed before the run.

Unit: a DLD project in a year t with 5+ off-plan home sales (a buyer buying off-plan in t).
Realised Return over 3 years from t:
  price part  log(median price per m2 of all the project's home sales in t+3 / median off-plan price per m2 in t), 5+ sales in t+3
  rent part   the rent the project's homes let for in t+1..t+3 (median new-lease rent per m2, years with 5+ new leases;
              nothing before handover), divided by the price paid
  R3 = exp(price part) - 1 + rent part
Predictors at t (only what was known then; sign expected before the run; ranked within the year):
  DEV_TRACK  the developer's earlier projects, handed over before t: price 12 months after handover (ready sales) against
             the launch year's off-plan price; mean log uplift, pulled towards Dubai's mean with 3 projects' weight   +
  DISCOUNT   the project's off-plan price per m2 against its area's ready (existing) price in t, flipped (cheaper = higher)  +
  AREA_YIELD its area's ready-home yield in t (the rent the homes will let for, against price)                         +
  READING    its area's phase reading (price level and momentum, as the engine reads it)                                +
  PIPELINE   homes under construction in its area (started, not finished) per completed home, flipped (less = higher)   +
  LATE       months since the project's first off-plan sale, flipped (earlier buyers = higher)                             +
Model: linear on the ranks, fitted on base years 2010-2017 (outcomes end by 2020), frozen, scored on 2021-2023.
Judged on R3 and on the price part alone, raw and net of the area's price level (off-plan has no own momentum).
Pass: right sign in base and test on R3 net, right in 2 of 3 test years, and the top fifth earns more than the rest every test year.
"""
import json, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr

B = "/home/claude/atlas-gps"
sys.path.insert(0, B)
import yaml
cfg = yaml.safe_load(open(f"{B}/atlas_engine/config/engine.yaml"))
t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "ptype", "usage", "date", "price", "size", "pn", "area", "reg"])
t = t[(t.date >= "2003-01-01") & (t.date <= "2026-11-30")]
S = t[(t.usage == "Residential") & (t.grp == "Sales") & t.ptype.isin(["Unit", "Villa"]) & t.pn.notna()].copy()
S["ppsm"] = S.price / S["size"]
S = S[S.ppsm.between(1500, 150000)]
S["year"] = S.date.dt.year
S["area"] = S.area.astype(str).str.strip().str.lower()
S["pn"] = S.pn.astype("int64")
S["off"] = S.reg.astype(str) == "Off-Plan Properties"
reg = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False)
reg["pn"] = pd.to_numeric(reg.project_number, errors="coerce")
reg = reg.dropna(subset=["pn"]).drop_duplicates("pn")
reg["pn"] = reg.pn.astype("int64")
reg = reg.set_index("pn")
dev = reg.developer_number
units = pd.to_numeric(reg.no_of_units, errors="coerce")
started = pd.to_datetime(reg.project_start_date, errors="coerce")
first_off = S[S.off].groupby("pn").date.min()
handover = S[~S.off].groupby("pn").date.min()          # first ready sale = handed over (as the engine's Risk v1.1)
handover = handover[handover > first_off.reindex(handover.index).fillna(pd.Timestamp("1900-01-01"))]

# developer track record: uplift of each project handed over, from launch-year off-plan price to ready price in the 12 months after
up = []
for pn, h in handover.items():
    l = first_off.get(pn)
    if pd.isna(l):
        continue
    a = S[(S.pn == pn) & S.off & (S.date < l + pd.DateOffset(years=1))].ppsm
    b = S[(S.pn == pn) & ~S.off & (S.date >= h) & (S.date < h + pd.DateOffset(years=1))].ppsm
    if len(a) >= 5 and len(b) >= 5:
        up.append((pn, dev.get(pn), h, float(np.log(b.median() / a.median()))))
U = pd.DataFrame(up, columns=["pn", "dev", "handover", "uplift"]).dropna(subset=["dev"])
g_mean = float(U.uplift.median())


def track(d, when):
    x = U[(U.dev == d) & (U.handover < when)]
    n = len(x)
    return (n * x.uplift.mean() + 3 * g_mean) / (n + 3) if n else np.nan, n


# rents
R = pd.read_parquet(f"{B}/data/v4/store/rent_all.parquet", columns=["area", "year", "reg", "psm", "ok_rent", "project_no"])
R = R[R.ok_rent & (R.reg == 1)].copy()
R["area"] = R.area.astype(str).str.strip().str.lower()
pr = R.dropna(subset=["project_no"]).assign(pn=lambda d: d.project_no.astype("int64")).groupby(["pn", "year"]).psm.agg(["median", "size"])
pr = pr[pr["size"] >= 5]["median"]
ar_rent = R.groupby(["area", "year"]).psm.median()
ready = S[~S.off]
ar_ready = ready.groupby(["area", "year"]).ppsm.agg(["median", "size"])
ar_ready = ar_ready[ar_ready["size"] >= 20]["median"]
area_yield = (ar_rent / ar_ready).dropna()
area_yield = area_yield[area_yield.between(0.02, 0.2)]

# panel: off-plan purchases by project-year
O = S[S.off].groupby(["pn", "year"]).agg(area=("area", "first"), p0=("ppsm", "median"), n0=("ppsm", "size"))
O = O[O.n0 >= 5]
allp = S.groupby(["pn", "year"]).ppsm.agg(["median", "size"])
allp = allp[allp["size"] >= 5]["median"]
rows = []
for (pn, y), r in O.iterrows():
    p3 = allp.get((pn, y + 3))
    rent = sum((pr.get((pn, y + k), 0.0) or 0.0) for k in (1, 2, 3))
    dt_, dn = track(dev.get(pn), pd.Timestamp(f"{y}-01-01"))
    rows.append(dict(pn=pn, year=y, area=r.area, p0=r.p0, n0=r.n0, P3=np.log(p3 / r.p0) if p3 else np.nan, rent_part=rent / r.p0,
                     dev_track_v=dt_, dev_n=dn, discount_v=r.p0 / ar_ready.get((r.area, y), np.nan),
                     area_yield_v=area_yield.get((r.area, y), np.nan),
                     late_v=(pd.Timestamp(f"{y}-07-01") - first_off.get(pn)).days / 30.44 if pn in first_off.index else np.nan))
P = pd.DataFrame(rows).set_index(["pn", "year"])
P["R3"] = np.exp(P.P3) - 1 + P.rent_part
# pipeline: homes in projects started and not handed over by year end, per completed home (by handover), in the area
area_of = S.groupby("pn").area.first()
pipe = {}
for y in range(2008, 2027):
    e = pd.Timestamp(f"{y}-12-31")
    done = handover[handover <= e].index
    uc = units[(started <= e) & ~units.index.isin(done)].groupby(area_of.reindex(units.index)).sum()
    cu = units[units.index.isin(done)].groupby(area_of.reindex(units.index)).sum()
    pipe[y] = (uc / cu.where(cu >= 200)).dropna()
P["pipeline_v"] = [pipe.get(y, pd.Series(dtype=float)).get(a, np.nan) for (pn, y), a in zip(P.index, P.area)]
# area reading
from atlas_engine import phase as PH
fa, ph, _ = PH.panel(B, pd.Timestamp(cfg["data"]["complete_to"]))
fa = fa.reset_index(); fa["area"] = fa.area.astype(str).str.strip().str.lower(); fa = fa.set_index(["area", "year"])
fa = fa[fa.n_sales >= cfg["phase"]["min_sales"]]
W = cfg["phase"]
side = {int(y): (str(r.phase) in PH.RISING) for y, r in ph.iterrows()}
rkA = lambda c: fa.groupby(level=1)[c].rank(pct=True)
PRA, MOA = rkA("price"), rkA("momentum").fillna(0.5)
upA = pd.Series([side.get(int(y), True) for y in fa.index.get_level_values(1)], index=fa.index)
wu, wd = W["weights_up"], W["weights_down"]
fa["reading_v"] = np.where(upA, wu["const"] + wu["price"] * PRA + wu["momentum"] * MOA, wd["const"] + wd["price"] * PRA + wd["momentum"] * MOA)
fa["area_price"] = fa.price
P = P.join(fa[["reading_v", "area_price"]], on=["area", "year"])

yr = P.index.get_level_values(1)
rk = lambda c: P.groupby(level=1)[c].rank(pct=True)
P["DEV_TRACK"], P["AREA_YIELD"], P["READING"] = rk("dev_track_v"), rk("area_yield_v"), rk("reading_v")
P["DISCOUNT"], P["PIPELINE"], P["LATE"] = 1 - rk("discount_v"), 1 - rk("pipeline_v"), 1 - rk("late_v")
P["AREA_PRICE"] = rk("area_price")
for o in ("R3", "P3"):
    P[o + "_r"] = rk(o)
    net = pd.Series(np.nan, index=P.index)
    for y, d in P.groupby(level=1):
        d = d.dropna(subset=[o + "_r"])
        if len(d) < 15:
            continue
        X = np.c_[np.ones(len(d)), d.AREA_PRICE.fillna(0.5)]
        b, *_ = np.linalg.lstsq(X, d[o + "_r"].values, rcond=None)
        net.loc[d.index] = d[o + "_r"].values - X @ b
    P[o + "_n"] = net
BASE, TEST = list(range(2010, 2018)), [2021, 2022, 2023]
feats = ["DEV_TRACK", "DISCOUNT", "AREA_YIELD", "READING", "PIPELINE", "LATE"]
tr = P[yr.isin(BASE)].dropna(subset=["R3_r"])
X = np.c_[np.ones(len(tr)), tr[feats].fillna(0.5).values]
wts, *_ = np.linalg.lstsq(X, tr.R3_r.values, rcond=None)
P["MODEL"] = np.c_[np.ones(len(P)), P[feats].fillna(0.5).values] @ wts


def per_year(s, o, ys):
    out = {}
    for y in ys:
        d = P[yr == y][[s, o]].dropna()
        if len(d) >= 15:
            out[int(y)] = round(float(spearmanr(d[s], d[o])[0]), 3)
    return out


def judge(s, o):
    b, te = per_year(s, o, BASE), per_year(s, o, TEST)
    mb = float(np.mean(list(b.values()))) if b else None
    mt = float(np.mean(list(te.values()))) if te else None
    return dict(base=None if mb is None else round(mb, 3), test=None if mt is None else round(mt, 3), base_years=len(b),
                test_right=f"{sum(1 for v in te.values() if v > 0)}/{len(te)}", test_by_year=te)


out = dict(made="2026-12-11", rows=int(len(P)), projects=int(P.index.get_level_values(0).nunique()),
           rows_R3=int(P.R3.notna().sum()), by_year_R3=P[P.R3.notna()].groupby(level=1).size().to_dict(),
           handed_over_projects_with_uplift=int(len(U)), dubai_median_uplift=round(g_mean, 3),
           weights=dict(zip(["const"] + feats, [round(float(w), 3) for w in wts])),
           return_split=dict(median_price_part=round(float((np.exp(P.P3) - 1).median()), 3), median_rent_part=round(float(P.rent_part[P.P3.notna()].median()), 3)),
           results={s: {o: judge(s, o) for o in ("R3_n", "R3_r", "P3_n", "P3_r")} for s in ["MODEL"] + feats})
gap = {}
for y in TEST:
    d = P[yr == y].dropna(subset=["MODEL", "R3"])
    if len(d) >= 15:
        top = d.MODEL >= d.MODEL.quantile(0.8)
        gap[int(y)] = dict(top_fifth=round(float(d[top].R3.median()), 3), rest=round(float(d[~top].R3.median()), 3), n=int(len(d)))
out["top_fifth_vs_rest_R3"] = gap
P.to_parquet("/home/claude/study/offplan_return_panel.parquet")
U.to_parquet("/home/claude/study/offplan_dev_uplift.parquet")
json.dump(out, open(f"{B}/studies/offplan_return_2026-12-11.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))

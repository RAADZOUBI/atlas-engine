"""Engine v4 (11 Dec 2026): Return for every building (DLD project). Fixed before the run.

Unit: the DLD project number, the key both sales and Ejari leases carry. Year t = calendar year.
Realised Return over 3 years from t: R3 = exp(price change) - 1 + yield at t x rent years, where
  rent years   = the years t+1..t+3 in or after the project's first lease year (no rent before handover);
  price change = log of the project's median sale price per m2 in t+3 against t (5+ home sales in both years);
  yield at t   = the project's median new-lease rent per m2 / median sale price per m2 in t (5+ sales, 10+ new leases),
                 pulled towards its area's yield when thin: (n x own + 10 x area) / (n + 10), n = min(sales, leases).
Predictors at t (sign expected before the run, all ranked within the year):
  YIELD_P   the project's yield (shrunk)                       +
  YIELD_A   its area's yield                                   +
  READING   its area's phase reading (price level, momentum)   + (as the engine reads it)
  PREMIUM   project price per m2 / its area's median           - (pricier projects grow less)
Model: Return edge = linear on these ranks, weights fitted on base years 2010-2017 (outcomes end by 2020), frozen,
then scored on test years 2021-2023. Compared with: yield alone, area Return alone (YIELD_A + READING), and price only.
Judged on: R3 rank and price-only P3 rank, raw and net of the project's price level and last-year change.
Pass: model beats the area-only version on R3 net in the test years, right sign in every test year.
Correction after the first run (said plainly): the first run credited off-plan projects with rent before handover
(3 x yield for every project). Rent now counts only from the project's first lease year; the run below is the corrected one.
"""
import json, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr

B = "/home/claude/atlas-gps"
sys.path.insert(0, B)
import yaml
cfg = yaml.safe_load(open(f"{B}/atlas_engine/config/engine.yaml"))
t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "ptype", "usage", "date", "price", "size", "pn", "area", "bname"])
t = t[(t.date >= "2008-01-01") & (t.date <= "2026-11-30")]
S = t[(t.usage == "Residential") & (t.grp == "Sales") & t.ptype.isin(["Unit", "Villa"]) & t.pn.notna()].copy()
S["ppsm"] = S.price / S["size"]
S = S[S.ppsm.between(1500, 150000)]
S["year"] = S.date.dt.year
S["area"] = S.area.astype(str).str.strip().str.lower()
S["pn"] = S.pn.astype("int64")
R = pd.read_parquet(f"{B}/data/v4/store/rent_all.parquet", columns=["area", "year", "reg", "psm", "ok_rent", "project_no"])
R = R[R.ok_rent & (R.reg == 1) & R.project_no.notna()].copy()
R["area"] = R.area.astype(str).str.strip().str.lower()
R["pn"] = R.project_no.astype("int64")

sp = S.groupby(["pn", "year"]).agg(area=("area", "first"), sp=("ppsm", "median"), ns=("ppsm", "size"))
rp = R.groupby(["pn", "year"]).agg(rp=("psm", "median"), nr=("psm", "size"))
p = sp.join(rp, how="left")
# area references (all projects)
ap = S.groupby(["area", "year"]).ppsm.median().rename("area_sp")
p = p.join(ap, on=["area", "year"])
own = (p.rp / p.sp).where((p.ns >= 5) & (p.nr >= 10) & (p.rp / p.sp).between(0.01, 0.2))
p["y_own"] = own
ay = p.dropna(subset=["y_own"]).groupby(["area", "year"]).apply(lambda d: np.average(d.y_own, weights=d.nr), include_groups=False).rename("YA_v")
p = p.join(ay, on=["area", "year"])
n = np.minimum(p.ns, p.nr.fillna(0))
p["YP_v"] = np.where(p.y_own.notna(), (n * p.y_own + 10 * p.YA_v) / (n + 10), p.YA_v)
p["premium_v"] = p.sp / p.area_sp
# outcomes
q = p[p.ns >= 5][["sp"]].reset_index()
q3 = q.merge(q, on="pn", suffixes=("", "_k"))
q3 = q3[q3.year_k == q3.year + 3]
p["P3"] = pd.Series(np.log(q3.sp_k.values / q3.sp.values), index=pd.MultiIndex.from_frame(q3[["pn", "year"]])).reindex(p.index)
q1 = q.merge(q, on="pn", suffixes=("", "_k"))
q1 = q1[q1.year_k == q1.year + 1]
m1 = pd.Series(np.log(q1.sp_k.values / q1.sp.values), index=pd.MultiIndex.from_arrays([q1.pn, q1.year + 1]))
p["mom_v"] = m1.reindex(p.index)
RA = pd.read_parquet(f"{B}/data/v4/store/rent_all.parquet", columns=["year", "project_no", "home"])
first_lease = RA[RA.home & RA.project_no.notna()].groupby("project_no").year.min()
first_lease.index = first_lease.index.astype("int64")
fl = pd.Series(p.index.get_level_values(0).map(first_lease), index=p.index)
y0 = pd.Series(p.index.get_level_values(1), index=p.index)
p["rent_years"] = sum(((y0 + k) >= fl).astype(float) for k in (1, 2, 3)).where(fl.notna(), 0.0)
p["R3"] = np.exp(p.P3) - 1 + p.rent_years * p.YP_v

# area phase reading as the engine makes it (price level and momentum by market side)
from atlas_engine import phase as PH
end = pd.Timestamp(cfg["data"]["complete_to"])
fa, ph, _ = PH.panel(B, end)
fa = fa.reset_index()
fa["area"] = fa.area.astype(str).str.strip().str.lower()
fa = fa.set_index(["area", "year"])
fa = fa[fa.n_sales >= cfg["phase"]["min_sales"]]
W = cfg["phase"]
RISING = set(PH.RISING)
side = {int(y): (str(r.phase) in RISING) for y, r in ph.iterrows()}
rkA = lambda c: fa.groupby(level=1)[c].rank(pct=True)
PR, MO = rkA("price"), rkA("momentum").fillna(0.5)
up = pd.Series([side.get(int(y), True) for y in fa.index.get_level_values(1)], index=fa.index)
wu, wd = W["weights_up"], W["weights_down"]
raw = np.where(up, wu["const"] + wu["price"] * PR + wu["momentum"] * MO, wd["const"] + wd["price"] * PR + wd["momentum"] * MO)
fa["reading_v"] = raw
p = p.join(fa[["reading_v"]], on=["area", "year"])

P = p[(p.ns >= 5) & p.YP_v.notna()].copy()
yr = P.index.get_level_values(1)
rk = lambda c: P.groupby(level=1)[c].rank(pct=True)
P["YIELD_P"], P["YIELD_A"], P["READING"] = rk("YP_v"), rk("YA_v"), rk("reading_v")
P["PREMIUM"] = 1 - rk("premium_v")          # flipped so that higher = expected better
P["PRICE"], P["MOM"] = rk("sp"), rk("mom_v")
for o in ("R3", "P3"):
    P[o + "_r"] = rk(o)
    net = pd.Series(np.nan, index=P.index)
    for y, d in P.groupby(level=1):
        d = d.dropna(subset=[o + "_r"])
        if len(d) < 20:
            continue
        X = np.c_[np.ones(len(d)), d.PRICE, d.MOM.fillna(0.5)]
        b, *_ = np.linalg.lstsq(X, d[o + "_r"].values, rcond=None)
        net.loc[d.index] = d[o + "_r"].values - X @ b
    P[o + "_n"] = net
BASE, TEST = list(range(2010, 2018)), [2021, 2022, 2023]
feats = ["YIELD_P", "YIELD_A", "READING", "PREMIUM"]
tr = P[yr.isin(BASE)].dropna(subset=feats + ["R3_r"])
X = np.c_[np.ones(len(tr)), tr[feats].values]
wts, *_ = np.linalg.lstsq(X, tr.R3_r.values, rcond=None)
P["MODEL"] = (np.c_[np.ones(len(P)), P[feats].fillna(0.5).values] @ wts)
Xa = np.c_[np.ones(len(tr)), tr[["YIELD_A", "READING"]].values]
wa, *_ = np.linalg.lstsq(Xa, tr.R3_r.values, rcond=None)
P["AREA_ONLY"] = np.c_[np.ones(len(P)), P[["YIELD_A", "READING"]].fillna(0.5).values] @ wa


def per_year(s, o, ys):
    out = {}
    for y in ys:
        d = P[yr == y][[s, o]].dropna()
        if len(d) >= 20:
            out[int(y)] = round(float(spearmanr(d[s], d[o])[0]), 3)
    return out


def judge(s, o, sign=1):
    b, te = per_year(s, o, BASE), per_year(s, o, TEST)
    mb = float(np.mean(list(b.values()))) if b else None
    mt = float(np.mean(list(te.values()))) if te else None
    return dict(base=None if mb is None else round(mb, 3), test=None if mt is None else round(mt, 3),
                test_right=f"{sum(1 for v in te.values() if np.sign(v) == sign)}/{len(te)}", test_by_year=te)


out = dict(made="2026-12-11", projects=int(P.index.get_level_values(0).nunique()), rows=int(len(P)),
           rows_R3=int(P.R3.notna().sum()), rows_test_R3=int(P[yr.isin(TEST)].R3.notna().sum()),
           rows_with_own_yield=int(P.y_own.notna().sum()),
           weights=dict(zip(["const"] + feats, [round(float(w), 3) for w in wts])),
           area_only_weights=dict(zip(["const", "YIELD_A", "READING"], [round(float(w), 3) for w in wa])),
           return_split=dict(median_price_part=round(float((np.exp(P.P3) - 1).median()), 3), median_rent_part=round(float((P.rent_years * P.YP_v)[P.P3.notna()].median()), 3),
                             share_with_full_rent=round(float((P.rent_years[P.P3.notna()] == 3).mean()), 3)),
           results={})
for s in ["MODEL", "AREA_ONLY"] + feats:
    out["results"][s] = {o: judge(s, o) for o in ("R3_n", "R3_r", "P3_n", "P3_r")}
# top fifth against the rest: realised Return gap (the way a buyer would feel it)
gap = {}
for y in TEST:
    d = P[(yr == y)].dropna(subset=["MODEL", "R3"])
    if len(d) >= 20:
        top = d.MODEL >= d.MODEL.quantile(0.8)
        gap[int(y)] = dict(top_fifth=round(float(d[top].R3.median()), 3), rest=round(float(d[~top].R3.median()), 3), n=int(len(d)))
out["top_fifth_vs_rest_R3"] = gap
P.to_parquet("/home/claude/study/return_buildings_panel.parquet")
json.dump(out, open(f"{B}/studies/return_buildings_2026-12-11.json", "w"), indent=1)
print(json.dumps(out, indent=1))

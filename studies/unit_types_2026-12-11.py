"""Engine v4 (11 Dec 2026): unit types inside a building. Fixed before the run.

Question: inside the same building, does one unit type (studio, 1-bed, 2-bed, 3-bed and larger) grow in price more than
another in a way that can be known in advance? (Rent differences by type are measured facts and need no test.)
Flats only; villas stay at building level.
Unit: building x type x year t, with 5+ sales of that type and 5+ sales of the building's flats in each year used.
Outcome, clean (starts after the score date, so noise in year t cannot flow into both score and outcome):
  EXC  the type's 2-year price change (median of year t+1 to year t+3) minus the building's flats over the same years
  EXR  the same over 3 years from year t (t to t+3), shown for reference only
Predictors at t (signs fixed before the run; ranked within the building and year):
  TYPE_PRIOR  the average excess of this type inside buildings across Dubai in the base years 2010-2017       +
  TYPE_CHEAP  the type is cheaper per m2 against the building than it usually is there (its type/building price
              ratio in t below its average in earlier years; needs 2+ earlier years)                          +
  TYPE_YIELD  the type's rent yield against the building's (type rent per m2 from leases naming the building,
              pulled towards the area's type pattern with 10 leases' weight)                                  +
Base 2010-2017 (outcomes end by 2020), test 2021-2023.
Pass, per predictor: pooled within-building rank correlation with EXC right-signed in every test year and 0.05 or more
on average. Passing predictors are combined with weights fitted on the base years; the combination must also be right
in every test year. Size: the 2-year excess of the best-ranked type in each building against the worst.
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr

B = "/home/claude/atlas-gps"
END = pd.Timestamp("2026-11-30")
TYPES = {"Studio": "Studio", "1 B/R": "1BR", "2 B/R": "2BR", "3 B/R": "3BR+", "4 B/R": "3BR+", "5 B/R": "3BR+", "6 B/R": "3BR+",
         "7 B/R": "3BR+", "PENTHOUSE": "3BR+"}
t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "ptype", "usage", "date", "price", "size", "pn", "area", "rooms"])
S = t[(t.grp == "Sales") & (t.usage == "Residential") & (t.ptype == "Unit") & t.pn.notna() & (t.date >= "2008-01-01") & (t.date <= END)].copy()
S["ppsm"] = S.price / S["size"]
S = S[S.ppsm.between(1500, 150000)]
S["type"] = S.rooms.astype(str).map(TYPES)
S = S[S.type.notna()]
S["year"] = S.date.dt.year
S["pn"] = S.pn.astype("int64")
S["area"] = S.area.astype(str).str.strip().str.lower()

bt = S.groupby(["pn", "type", "year"]).ppsm.agg(["median", "size"])
bt = bt[bt["size"] >= 5]["median"].rename("tp")
bb = S.groupby(["pn", "year"]).ppsm.agg(["median", "size"])
bb = bb[bb["size"] >= 5]["median"].rename("bp")
P = bt.reset_index().join(bb, on=["pn", "year"]).dropna(subset=["bp"])
P["ratio"] = np.log(P.tp / P.bp)
key = lambda d, k: pd.MultiIndex.from_arrays([d.pn, d.type, d.year + k])
keyb = lambda d, k: pd.MultiIndex.from_arrays([d.pn, d.year + k])
P["EXC"] = (np.log(bt.reindex(key(P, 3)).values / bt.reindex(key(P, 1)).values)
            - np.log(bb.reindex(keyb(P, 3)).values / bb.reindex(keyb(P, 1)).values))
P["EXR"] = (np.log(bt.reindex(key(P, 3)).values / P.tp.values) - np.log(bb.reindex(keyb(P, 3)).values / P.bp.values))

# TYPE_CHEAP: ratio now against its average in earlier years in the same building
P = P.sort_values(["pn", "type", "year"])
P["ratio_hist"] = P.groupby(["pn", "type"]).ratio.transform(lambda s: s.shift(1).expanding(min_periods=2).mean())
P["cheap_v"] = -(P.ratio - P.ratio_hist)

# TYPE_YIELD: type rent per m2 (new leases naming the building), pulled to the area's type pattern
R = pd.read_parquet(f"{B}/data/v4/store/rent_all.parquet", columns=["year", "reg", "ok_rent", "psm", "project_no", "rooms", "area"])
R = R[R.ok_rent & (R.reg == 1) & R.rooms.between(0, 7)].copy()
R["type"] = R.rooms.map({0: "Studio", 1: "1BR", 2: "2BR"}).fillna("3BR+")
R["area"] = R.area.astype(str).str.strip().str.lower()
ar = R.groupby(["area", "type", "year"]).psm.median().rename("a_tr")
aall = R.groupby(["area", "year"]).psm.median().rename("a_r")
asale_t = S.groupby(["area", "type", "year"]).ppsm.median().rename("a_ts")
asale = S.groupby(["area", "year"]).ppsm.median().rename("a_s")
Rp = R[R.project_no.notna()].assign(pn=lambda d: d.project_no.astype("int64"))
own = Rp.groupby(["pn", "type", "year"]).psm.agg(["median", "size"]).rename(columns={"median": "o_tr", "size": "o_n"})
ownb = Rp.groupby(["pn", "year"]).psm.median().rename("o_br")
area_of = S.groupby("pn").area.agg(lambda s: s.mode().iat[0])
P["area"] = P.pn.map(area_of)
P = P.join(ar, on=["area", "type", "year"]).join(aall, on=["area", "year"]).join(asale_t, on=["area", "type", "year"]).join(asale, on=["area", "year"])
P = P.join(own, on=["pn", "type", "year"]).join(ownb, on=["pn", "year"])
P["area_factor"] = (P.a_tr / P.a_ts) / (P.a_r / P.a_s)                     # area: type yield against all-type yield
P["o_n"] = P.o_n.fillna(0)
own_factor = (P.o_tr / P.tp) / (P.o_br / P.bp)
P["yield_v"] = np.where(P.o_n > 0, (P.o_n * own_factor.fillna(0) + 10 * P.area_factor) / (P.o_n + 10), P.area_factor)

BASE, TEST = list(range(2010, 2018)), [2021, 2022, 2023]
base = P[P.year.isin(BASE)].dropna(subset=["EXC"])
prior = base.groupby("type").EXC.mean()
P["prior_v"] = P.type.map(prior)
P["n_types"] = P.groupby(["pn", "year"]).type.transform("size")
P = P[P.n_types >= 2].copy()
VAR = dict(TYPE_PRIOR="prior_v", TYPE_CHEAP="cheap_v", TYPE_YIELD="yield_v")
for k, v in VAR.items():
    P[k] = P.groupby(["pn", "year"])[v].rank(pct=True)
P["EXC_r"] = P.groupby(["pn", "year"]).EXC.rank(pct=True)


def by_year(col, out="EXC"):
    r = {}
    for y, g in P.groupby("year"):
        g = g.dropna(subset=[col, out])
        if len(g) >= 30:
            r[int(y)] = (round(float(spearmanr(g[col], g[out]).correlation), 3), int(len(g)))
    return r


res = {"prior_by_type_2010_17": prior.round(4).to_dict(), "signals": {}}
passed = []
for k in VAR:
    st = by_year(k)
    tv = [st[y][0] for y in TEST if y in st]
    ok = len(tv) == 3 and all(v > 0 for v in tv) and np.mean(tv) >= 0.05
    res["signals"][k] = dict(by_year=st, test_mean=round(float(np.mean(tv)), 3) if tv else None, passed=bool(ok),
                             coverage=round(float(P[VAR[k]].notna().mean()), 3))
    if ok:
        passed.append(k)
res["passed"] = passed
if passed:
    b = P[P.year.isin(BASE)].dropna(subset=passed + ["EXC"])
    X = np.column_stack([b[k] - 0.5 for k in passed])
    w = np.linalg.lstsq(X, b.EXC.values - b.groupby(["pn", "year"]).EXC.transform("mean").values, rcond=None)[0]
    res["weights"] = dict(zip(passed, np.round(w, 4).tolist()))
    P["MODEL"] = sum(wi * (P[k] - 0.5) for wi, k in zip(w, passed))
    res["model"] = by_year("MODEL")
    tv = [res["model"][y][0] for y in TEST if y in res["model"]]
    res["model_pass"] = bool(len(tv) == 3 and all(v > 0 for v in tv))
    sz = {}
    for y in TEST:
        g = P[P.year == y].dropna(subset=["MODEL", "EXC"])
        top = g.loc[g.groupby(["pn"]).MODEL.idxmax()]
        bot = g.loc[g.groupby(["pn"]).MODEL.idxmin()]
        m = top.set_index("pn").EXC - bot.set_index("pn").EXC
        sz[y] = dict(buildings=int(m.notna().sum()), median_best_minus_worst_2y=round(float(m.median()), 4),
                     best_beat_worst_share=round(float((m > 0).mean()), 3))
    res["size"] = sz
# reference: how big type differences are at all (spread of EXC inside buildings), and the type pattern in test years
res["test_type_means"] = P[P.year.isin(TEST)].groupby("type").EXC.mean().round(4).to_dict()
res["spread_inside_buildings_2y"] = round(float(P[P.year.isin(TEST)].groupby(["pn", "year"]).EXC.agg(lambda s: s.max() - s.min()).median()), 4)
res["rows"] = int(P.EXC.notna().sum())
P.to_parquet("/home/claude/study/unit_types_panel.parquet")
json.dump(res, open(f"{B}/studies/unit_types_2026-12-11.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items()}, indent=1)[:3000])

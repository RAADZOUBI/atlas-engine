"""Atlas Engine v2 — Gravity backtest.

Test 1 (spec): did projects with high Gravity hold up better in the 2020 correction?
  Gravity as of 31 Dec 2019 from data known then; outcome = median AED/sq m in 2020 and 2022 vs 2019.
Test 2 (walk-forward): at each year-end 2012–2023, does Gravity rank projects by their price change over the
  next 24 months? Also the Gravity Gap (Gravity percentile − price percentile), which feeds Alpha.
Gravity = Mass 35 (gift rate, lease renewal rate; holding > 3 years pending) / Velocity 40 (formation, mortgage
share) / Resistance 25 (price behaviour in the last down year before the as-of date, relative to the area).
Peers: projects in the same area (Business Bay, Al Khairan First).
Usage: python3 -I backtest_gravity.py <atlas_gps_dir>
"""
import sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

B = sys.argv[1]
sys.path.insert(0, f"{B}/scripts"); from dld_tx import load_tx, COMPLETE_TO
tx = load_tx(B)
tx["date"] = pd.to_datetime(tx.instance_date, errors="coerce")
tx["pn"] = pd.to_numeric(tx.project_number, errors="coerce")
tx = tx[(tx.date <= COMPLETE_TO)].dropna(subset=["pn", "date"])
KEEP = {"Sell", "Sell - Pre registration", "Delayed Sell", "Sale On Payment Plan"}
S = tx[(tx.trans_group_en == "Sales") & tx.procedure_name_en.isin(KEEP) & (tx.property_type_en == "Unit")].copy()
S["ppsm"] = pd.to_numeric(S.actual_worth, errors="coerce") / pd.to_numeric(S.procedure_area, errors="coerce")
S = S[S.ppsm.between(2_000, 150_000)]
G = tx[tx.trans_group_en == "Gifts"]
M = tx[tx.trans_group_en == "Mortgages"]
SA = tx[tx.trans_group_en == "Sales"]
area = S.groupby("pn").area_name_en.agg(lambda x: x.mode()[0])

R = pd.read_csv(f"{B}/data/rent/rent_bb_akf.csv", dtype=str, low_memory=False).fillna("").drop_duplicates("contract_id")
R["pn"] = pd.to_numeric(R.project_number, errors="coerce")
R["date"] = pd.to_datetime(R.contract_start_date, errors="coerce")
R = R[(R.property_usage_en == "Residential") & (R.date <= COMPLETE_TO)].dropna(subset=["pn", "date"])

S["year"] = S.date.dt.year
yp = S.groupby(["pn", "year"]).ppsm.agg(["median", "size"])
ya = S.groupby(["area_name_en", "year"]).ppsm.median()

def yprice(pn, y, nmin=10):
    try:
        r = yp.loc[(pn, y)]
    except KeyError:
        return np.nan
    return r["median"] if r["size"] >= nmin else np.nan

def win(df, T, a, b):
    d = (T - df.date).dt.days
    return df[(d >= a) & (d < b)]

def pct(v, ar):
    return v.groupby(ar).rank(pct=True, method="average")

def gravity(T):
    y12, prev12 = win(S, T, 0, 365), win(S, T, 365, 730)
    n12 = y12.groupby("pn").size()
    keep = n12[n12 >= 10].index
    f = pd.DataFrame(index=keep); f["area"] = area.reindex(keep)
    sa_all = SA[SA.date <= T].groupby("pn").size()
    f["gift_rate"] = (G[G.date <= T].groupby("pn").size() / sa_all).reindex(keep).fillna(0)
    r24 = win(R, T, 0, 730).groupby("pn").contract_reg_type_en
    f["renewal"] = r24.agg(lambda x: (x == "Renew").mean() if len(x) >= 20 else np.nan).reindex(keep)
    np12 = prev12.groupby("pn").size().reindex(keep).fillna(0)
    p12, pp12 = y12.groupby("pn").ppsm.median().reindex(keep), prev12.groupby("pn").ppsm.median().reindex(keep)
    f["formation"] = (np.log((n12.reindex(keep) + 1) / (np12 + 1)) - np.log(p12 / pp12)).where(np12 >= 10)
    s24 = win(SA, T, 0, 730).groupby("pn").size()
    f["mortgage_share"] = (win(M, T, 0, 730).groupby("pn").size() / s24).reindex(keep).fillna(0).where(s24.reindex(keep) >= 10)
    # resistance: relative price change in the area's most recent down year that ended by T
    yT = T.year if T.month == 12 else T.year - 1
    res = []
    for pn, ar in f.area.items():
        val = np.nan
        for y in range(yT, 2007, -1):
            a0, a1 = ya.get((ar, y - 1), np.nan), ya.get((ar, y), np.nan)
            if a1 < a0:                                   # area fell in year y
                p0, p1 = yprice(pn, y - 1), yprice(pn, y)
                if not (np.isnan(p0) or np.isnan(p1)):
                    val = (p1 / p0) - (a1 / a0)
                break
        res.append(val)
    f["resistance"] = res
    for c in ["gift_rate", "renewal", "formation", "mortgage_share", "resistance"]:
        f["p_" + c] = pct(f[c], f.area)
    f["mass"] = f[["p_gift_rate", "p_renewal"]].mean(axis=1)
    f["velocity"] = f[["p_formation", "p_mortgage_share"]].mean(axis=1)
    f["resist"] = f["p_resistance"]
    w = pd.DataFrame({"mass": 0.35, "velocity": 0.40, "resist": 0.25}, index=f.index)
    have = f[["mass", "velocity", "resist"]].notna()
    f["gravity"] = 10 * (f[["mass", "velocity", "resist"]].fillna(0) * w).sum(1) / (w * have).sum(1)
    f["price_pct"] = pct(p12, f.area)
    f["gap"] = pct(f.gravity, f.area) - f.price_pct
    f["p12"] = p12
    return f

# ---------- Test 1: the 2020 correction ----------
f = gravity(pd.Timestamp("2019-12-31"))
f["p2019"] = [yprice(p, 2019) for p in f.index]
f["chg_2020"] = [yprice(p, 2020) for p in f.index] / f.p2019 - 1
f["chg_2022"] = [yprice(p, 2022) for p in f.index] / f.p2019 - 1
t1 = f.dropna(subset=["chg_2020"]).copy()
t1["third"] = t1.groupby("area").gravity.transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=["bottom", "middle", "top"]))
test1 = {"projects": len(t1), "by_area": t1.area.value_counts().to_dict(),
         "median_change_2019_to_2020_pct": (100 * t1.groupby("third", observed=False).chg_2020.median()).round(1).to_dict(),
         "median_change_2019_to_2022_pct": (100 * t1.groupby("third", observed=False).chg_2022.median()).round(1).to_dict(),
         "rank_corr_gravity_vs_2020": round(spearmanr(t1.gravity, t1.chg_2020).statistic, 3),
         "rank_corr_gravity_vs_2022": round(spearmanr(t1.dropna(subset=["chg_2022"]).gravity, t1.dropna(subset=["chg_2022"]).chg_2022).statistic, 3),
         "rank_corr_parts_vs_2020": {c: round(spearmanr(t1[c], t1.chg_2020, nan_policy="omit").statistic, 3)
                                     for c in ["mass", "velocity", "resist", "p_gift_rate", "p_renewal", "p_formation", "p_mortgage_share"]}}

# ---------- Test 2: walk-forward, next 24 months ----------
rows = []
for y in range(2012, 2024):
    T = pd.Timestamp(f"{y}-12-31")
    g = gravity(T)
    nxt = S[(S.date > T + pd.Timedelta(days=365)) & (S.date <= T + pd.Timedelta(days=730))]      # year 2 after T
    pn_next = nxt.groupby("pn").ppsm.agg(["median", "size"])
    g["fwd24"] = (pn_next["median"].reindex(g.index) / g.p12 - 1).where(pn_next["size"].reindex(g.index) >= 10)
    g["T"] = y
    rows.append(g.reset_index().rename(columns={"index": "pn"}))
D = pd.concat(rows, ignore_index=True)

def cq(col, d, out="fwd24"):
    rs = []
    for (T, ar), gg in d.groupby(["T", "area"]):
        gg = gg[[col, out]].dropna()
        if len(gg) >= 8:
            rs.append(spearmanr(gg[col], gg[out]).statistic)
    rs = pd.Series(rs)
    return {"years_x_areas": len(rs), "mean_rank_corr": round(rs.mean(), 3), "share_positive": round((rs > 0).mean(), 2)}

test2 = {"project_years": int(D.fwd24.notna().sum())}
for per, d in [("all", D), ("2012–2019", D[D["T"] <= 2019]), ("2020–2023", D[D["T"] >= 2020])]:
    test2[per] = {c: cq(c, d) for c in ["gravity", "mass", "velocity", "resist", "gap", "price_pct"]}
D["third"] = D.groupby(["T", "area"]).gravity.transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=["bottom", "middle", "top"]) if len(x) >= 6 else np.nan)
test2["median_24m_price_change_by_third_pct"] = (100 * D.groupby("third", observed=False).fwd24.median()).round(1).to_dict()
out = {"test1_2020": test1, "test2_walk_forward": test2}
D.to_csv(f"{B}/out/backtest_gravity_rows.csv", index=False)
json.dump(out, open(f"{B}/out/backtest_gravity.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))

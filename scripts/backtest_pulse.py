"""Atlas Engine v2 — Pulse backtest.

Question (spec): does a high Pulse come before more sales?
At every quarter-end from 2011 to Q1 2025, Pulse is computed for each project in Business Bay and Al Khairan First
from data known on that date only, ranked against the other projects in its area. The outcome is what happened next:
the change in the project's sales over the next 12 months against the previous 12 (and, as a side check, its price).
Signals (spec): P1 activity, P2 price momentum, P3 rent momentum, P4 off-plan absorption; P5 resale share is pending.
Usage: python3 -I backtest_pulse.py <atlas_gps_dir>
"""
import sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

B = sys.argv[1]
sys.path.insert(0, f"{B}/scripts"); from dld_tx import load_tx, COMPLETE_TO
tx = load_tx(B)
tx["date"] = pd.to_datetime(tx.instance_date, errors="coerce")
tx = tx[tx.date <= COMPLETE_TO]
KEEP = {"Sell", "Sell - Pre registration", "Delayed Sell", "Sale On Payment Plan"}
S = tx[(tx.trans_group_en == "Sales") & tx.procedure_name_en.isin(KEEP) & (tx.property_type_en == "Unit")].copy()
S["pn"] = pd.to_numeric(S.project_number, errors="coerce")
S = S.dropna(subset=["pn", "date"])
S["size"] = pd.to_numeric(S.procedure_area, errors="coerce"); S["price"] = pd.to_numeric(S.actual_worth, errors="coerce")
S["ppsm"] = S.price / S["size"]
S.loc[~(S["size"].between(15, 2000) & (S.price >= 100_000) & S.ppsm.between(2_000, 150_000)), "ppsm"] = np.nan
area = S.groupby("pn").area_name_en.agg(lambda x: x.mode()[0])

R = pd.read_csv(f"{B}/data/rent/rent_bb_akf.csv", dtype=str, low_memory=False).fillna("").drop_duplicates("contract_id")
R["pn"] = pd.to_numeric(R.project_number, errors="coerce")
R = R[(R.contract_reg_type_en == "New") & (R.property_usage_en == "Residential")].dropna(subset=["pn"])
R["date"] = pd.to_datetime(R.contract_start_date, errors="coerce")
R["psm"] = pd.to_numeric(R.annual_amount, errors="coerce") / pd.to_numeric(R.actual_area, errors="coerce")
R = R[R.psm.between(100, 10_000) & (R.date <= COMPLETE_TO)]

proj = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False).fillna("")
proj["pn"] = pd.to_numeric(proj.project_number, errors="coerce")
units = pd.to_numeric(proj.drop_duplicates("pn").set_index("pn").no_of_units, errors="coerce")

def win(df, T, a, b):                       # rows with a <= days before T < b
    d = (T - df.date).dt.days
    return df[(d >= a) & (d < b)]

def pct_in_area(v, ar):
    return v.groupby(ar).rank(pct=True, method="average")

rows = []
quarters = pd.period_range("2011Q1", "2025Q1", freq="Q")
for q in quarters:
    T = q.end_time.normalize()
    y12, d90, prev = win(S, T, 0, 365), win(S, T, 0, 90), win(S, T, 90, 365)
    n12 = y12.groupby("pn").size()
    keep = n12[n12 >= 10].index
    if len(keep) < 8:
        continue
    f = pd.DataFrame(index=keep)
    f["area"] = area.reindex(keep)
    f["n12"] = n12.reindex(keep)
    f["n90"] = d90.groupby("pn").size().reindex(keep).fillna(0)
    ar_ratio = f.groupby("area").apply(lambda g: g.n90.sum() / (g.n12.sum() / 4), include_groups=False)
    f["act"] = (f.n90 + 5 * f.area.map(ar_ratio)) / (f.n12 / 4 + 5)
    p90, pprev = d90.groupby("pn").ppsm.median(), prev.groupby("pn").ppsm.median()
    mom = (p90 / pprev - 1).reindex(keep)
    a_mom = (d90.groupby("area_name_en").ppsm.median() / prev.groupby("area_name_en").ppsm.median() - 1)
    nm = d90.groupby("pn").ppsm.count().reindex(keep).fillna(0)
    f["mom"] = np.where(mom.isna(), f.area.map(a_mom), (nm * mom.fillna(0) + 20 * f.area.map(a_mom)) / (nm + 20))
    r90, rprev = win(R, T, 0, 90), win(R, T, 90, 365)
    rc90, rcp = r90.groupby("pn").size(), rprev.groupby("pn").size()
    rm = (r90.groupby("pn").psm.median() / rprev.groupby("pn").psm.median() - 1)
    f["rent_mom"] = rm.where((rc90 >= 5) & (rcp >= 5)).reindex(keep)
    off90 = d90[d90.reg_type_en == "Off-Plan Properties"].groupby("pn").size()
    f["absorb"] = (off90 / units).reindex(keep)
    f.loc[f.absorb <= 0, "absorb"] = np.nan
    for c in ["act", "mom", "rent_mom", "absorb"]:
        f["p_" + c] = pct_in_area(f[c], f.area)
    f["pulse"] = 10 * f[["p_act", "p_mom", "p_rent_mom", "p_absorb"]].mean(axis=1)
    # outcomes: next 12 months vs last 12 months
    nxt = S[(S.date > T) & (S.date <= T + pd.Timedelta(days=365))]
    f["n_next"] = nxt.groupby("pn").size().reindex(keep).fillna(0)
    f["vol_change"] = np.log((f.n_next + 1) / (f.n12 + 1))
    pn_next = nxt.groupby("pn").ppsm.median().reindex(keep)
    f["price_change"] = (pn_next / y12.groupby("pn").ppsm.median().reindex(keep) - 1).where(nxt.groupby("pn").ppsm.count().reindex(keep).fillna(0) >= 5)
    f["T"] = T.date(); f["period"] = "2011–2019" if T.year <= 2019 else "2020–2025"
    rows.append(f.reset_index().rename(columns={"index": "pn"}))

D = pd.concat(rows, ignore_index=True)

def corr_by_quarter(score, outcome, d):
    rs = []
    for (T, ar), g in d.groupby(["T", "area"]):
        g = g[[score, outcome]].dropna()
        if len(g) >= 8:
            rs.append(spearmanr(g[score], g[outcome]).statistic)
    rs = pd.Series(rs)
    return {"quarters": len(rs), "mean_rank_corr": round(rs.mean(), 3), "share_positive": round((rs > 0).mean(), 2)}

out = {"project_quarters": len(D), "projects": int(D.pn.nunique())}
for per, d in [("all", D)] + list(D.groupby("period")):
    out[per] = {s: corr_by_quarter(s, "vol_change", d) for s in ["pulse", "p_act", "p_mom", "p_rent_mom", "p_absorb"]}
    out[per]["pulse_vs_price"] = corr_by_quarter("pulse", "price_change", d)
# zones: average outcome by Pulse zone (2020–2025 test years)
D["zone"] = pd.cut(D.pulse, [-0.01, 2, 4, 6, 8, 10.01], labels=["Dead", "Cold", "Warm", "Hot", "On Fire"])
zt = D[D.period == "2020–2025"].groupby("zone", observed=False).agg(n=("pn", "size"), sales_change_pct=("vol_change", lambda x: round(100 * (np.exp(x.median()) - 1), 1)),
                                                     price_change_pct=("price_change", lambda x: round(100 * x.median(), 1)))
out["zones_2020_2025"] = zt.to_dict("index")
D.to_csv(f"{B}/out/backtest_pulse_rows.csv", index=False)
json.dump(out, open(f"{B}/out/backtest_pulse.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))

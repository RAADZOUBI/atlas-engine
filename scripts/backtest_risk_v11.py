"""Atlas Engine v2 — Risk backtest v1.1 (Dubai-wide). Same as v1 with two fixes:
  - handover = first ready sale of a unit or villa (v1 counted any ready sale, and a plot or whole-building sale
    marked most launches "handed over" at or before launch)
  - data = the engine's store (all four Dubai snapshots plus the area exports), not the first snapshot only

DLD's project records overwrite planned end dates with actual ones, so delays are read from sales instead:
  launch   = the project's first off-plan sale
  handover = its first ready-property sale
  late     = no handover within 4 years of launch (the usual Dubai off-plan build is 2–4 years)
Risk is judged one year after launch, from data known then:
  developer late share (its earlier projects), developer experience (projects handed over), first-year sales as a
  share of units, the area's pipeline (projects launched but not handed over vs projects handed over), and the
  Dubai price trend over the past year.
Launches 2010–2016 are the fit years; launches 2017–2021 are the test years (all have 4 years of follow-up).
Usage: python3 -I backtest_risk.py <atlas_gps_dir>
"""
import sys, json
import numpy as np
import pandas as pd

B = sys.argv[1]
t = pd.read_parquet(f"{B}/data/store/tx.parquet")
t = t[t.grp == "Sales"].copy()
for c_ in ("reg", "area", "usage", "ptype"):
    t[c_] = t[c_].astype(str)
t = t.rename(columns={"reg": "reg_type_en", "area": "area_name_en", "usage": "property_usage_en", "price": "actual_worth", "size": "procedure_area"})
t = t.dropna(subset=["pn", "date"])
t = t[t.date <= "2026-05-20"]
t["area"] = t.area_name_en.str.strip().str.lower()
off = t[t.reg_type_en == "Off-Plan Properties"]
rdy = t[(t.reg_type_en == "Existing Properties") & t.ptype.isin(["Unit", "Villa"])]
d = pd.DataFrame({"first": t.groupby("pn").date.min(), "launch": off.groupby("pn").date.min(), "handover": rdy.groupby("pn").date.min(),
                  "area": t.groupby("pn").area.agg(lambda x: x.mode()[0])})
d = d[d.launch.notna() & (d.launch <= d["first"] + pd.Timedelta(days=1))]          # launched off-plan
d["yrs"] = (d.handover - d.launch).dt.days / 365.25
END = pd.Timestamp("2026-05-20")
d["late4"] = np.where(d.handover.notna(), d.yrs > 4, (END - d.launch).dt.days / 365.25 > 4).astype(float)
d.loc[d.handover.isna() & ((END - d.launch).dt.days / 365.25 <= 4), "late4"] = np.nan  # too early to tell

p = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False).fillna("")
p["pn"] = pd.to_numeric(p.project_number, errors="coerce")
p = p.dropna(subset=["pn"]).drop_duplicates("pn").set_index("pn")
d["dev"] = p.developer_number.reindex(d.index).replace("", np.nan)
d["units"] = pd.to_numeric(p.no_of_units.reindex(d.index), errors="coerce")

res = t[t.property_usage_en == "Residential"].copy()
res["ppsm"] = res.actual_worth / res.procedure_area
res = res[res.ppsm.between(1_500, 150_000)]
mon = res.groupby(res.date.dt.to_period("M")).ppsm.median().rolling(3, min_periods=1).median()

rows = []
for pn, r in d[(d.launch.dt.year >= 2010) & (d.launch.dt.year <= 2021)].iterrows():
    T = r.launch + pd.Timedelta(days=365)
    known = d[d.launch < T]
    dev_hist = known[(known.dev == r.dev) & (known.index != pn)] if pd.notna(r.dev) else known.iloc[0:0]
    old = dev_hist[dev_hist.launch <= T - pd.Timedelta(days=4 * 365)]                 # outcome knowable by T
    old_late = ((old.handover.isna()) | (old.handover > old.launch + pd.Timedelta(days=4 * 365))).mean() if len(old) else np.nan
    dev_done = int((dev_hist.handover < T).sum())
    y1 = off[(off.pn == pn) & (off.date < T)].shape[0]
    absorb = y1 / r.units if r.units and r.units > 0 else np.nan
    a = known[known.area == r.area]
    pipeline = ((a.launch >= T - pd.Timedelta(days=3 * 365)) & (a.handover.isna() | (a.handover > T))).sum()
    stock = (a.handover < T).sum()
    m0, m1 = mon.get((T - pd.Timedelta(days=365)).to_period("M"), np.nan), mon.get(T.to_period("M") - 1, np.nan)
    rows.append(dict(pn=pn, launch=r.launch.date(), late4=r.late4, yrs=r.yrs, dev_late_share=old_late,
                     dev_new=float(dev_done == 0), dev_done=dev_done, absorb=absorb,
                     pipeline_ratio=pipeline / (stock + 1), market_trend=m1 / m0 - 1 if m0 else np.nan,
                     period="fit 2010–2016" if r.launch.year <= 2016 else "test 2017–2021"))
X = pd.DataFrame(rows).dropna(subset=["late4"])

def auc(score, y):
    """probability that a late project scores higher than an on-time one (0.5 = no skill)"""
    m = score.notna() & y.notna()
    s, y = score[m], y[m]
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) < 5 or len(neg) < 5:
        return None
    r = pd.concat([pos, neg]).rank()
    return round((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)), 3)

FEAT = {"dev_late_share": 1, "dev_new": 1, "absorb": -1, "pipeline_ratio": 1, "market_trend": -1}   # sign: higher = riskier
V1 = ["dev_new", "absorb", "pipeline_ratio", "market_trend"]          # Risk v1: the developer's own past delays dropped
out = {"projects": len(X), "by_period": X.groupby("period").agg(n=("pn", "size"), late_rate=("late4", "mean")).round(3).to_dict("index"), "auc": {}}
for f_, sgn in FEAT.items():
    out["auc"][f_] = {per: auc(sgn * g[f_], g.late4) for per, g in X.groupby("period")}
# combined score: logistic regression fitted on fit years only, judged on test years
fit, tst = X[X.period.str.startswith("fit")], X[X.period.str.startswith("test")]
cols = V1
med = fit[cols].median()
def mat(g):
    return g[cols].fillna(med).copy()
Zf = mat(fit); mu, sd = Zf.mean(), Zf.std().replace(0, 1)
A = np.column_stack([np.ones(len(Zf)), ((Zf - mu) / sd).values]); yv = fit.late4.values
w = np.zeros(A.shape[1])
for _ in range(3000):                                                  # plain gradient descent, light ridge
    pr = 1 / (1 + np.exp(-A @ w)); w -= 0.05 * (A.T @ (pr - yv) / len(yv) + 0.01 * np.r_[0, w[1:]])
def score(g):
    Z = (mat(g) - mu) / sd
    return pd.Series(1 / (1 + np.exp(-np.column_stack([np.ones(len(Z)), Z.values]) @ w)), index=g.index)
X["risk_p"] = pd.concat([score(fit), score(tst)])
out["auc"]["combined"] = {per: auc(g.risk_p, g.late4) for per, g in X.groupby("period")}
out["weights"] = dict(zip(["intercept"] + list(Zf.columns), np.round(w, 3)))
cuts = X.loc[fit.index, "risk_p"].quantile([0.25, 0.5]).values                       # levels set on fit years
X["level"] = pd.cut(X.risk_p, [-1, *cuts, 2], labels=["Low", "Medium", "High"])       # Severe only on direct evidence
out["model"] = {"features": V1, "median_fill": med.round(6).to_dict(), "mean": mu.round(6).to_dict(), "sd": sd.round(6).to_dict(),
                "weights": [float(x) for x in w], "level_cuts": [float(c) for c in cuts]}
out["late_rate_by_level_test"] = X[X.period.str.startswith("test")].groupby("level", observed=False).late4.agg(["size", "mean"]).round(3).to_dict("index")
out["late_rate_by_level_fit"] = X[X.period.str.startswith("fit")].groupby("level", observed=False).late4.agg(["size", "mean"]).round(3).to_dict("index")
X.to_csv(f"{B}/out/backtest_risk_v11_rows.csv", index=False)
json.dump(out, open(f"{B}/out/backtest_risk_v11.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))

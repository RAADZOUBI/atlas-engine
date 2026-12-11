"""Engine v4 (11 Dec 2026): Liquidity, how easily a building's homes sell. Fixed before the run.

What can be measured: DLD registers every ready resale ("Sell", existing homes) with its project number, and the DLD project
register gives each project's homes (units + villas). Resale rate = ready resales in a year per home.
What cannot: days to sell or to let (no listings data), and letting counts per building (only about 28% of Ejari home
leases since 2021 name their building; the rest carry only the area). Letting is shown as facts, not tested here.
Off-plan resales cannot be told apart from developer sales (same procedure), so off-plan projects take their area's figure.

Unit: a project with 20+ homes in the register, handed over (first ready sale) by the end of t-2, so the developer's own
leftover stock is mostly sold; years t with a resale rate above 1 (register count wrong) are dropped.
Outcome: the mean resale rate over t+1..t+3 (2026 has 11 months of data: scaled by 12/11), ranked within the year.
Predictors at t (ranked within the year; sign fixed before the run):
  OWN3   the building's mean resale rate over t-2..t            +
  OWN1   the building's resale rate in t alone (reference)      +
  AREA   its area's resales per registered home in t             +
Correction after the first run (said plainly): about 9% of resales fall on days when one building registered 10+ resales
(portfolio or developer-stock transfers, up to 171 in a day). Those days are now left out of every count, in this test and
in the live figures; the first run, with them in, also passed (OWN3 0.55 / 0.49 / 0.53, AREA 0.40 / 0.36 / 0.30).
Pass: OWN3 ranks future resale rate at 0.3 or better in every test year (2021-2023) and beats AREA in every test year.
Also shown: the falling market (t = 2014-2016, outcomes 2015-2019): did liquid buildings stay liquid; how far resales fell
by liquidity third; and whether liquidity went with Return (the Return panel's R3 net of price level and momentum).
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr

B = "/home/claude/atlas-gps"
END = pd.Timestamp("2026-11-30")
t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "proc", "date", "ptype", "usage", "reg", "pn", "area"])
t = t[(t.date <= END) & (t.usage == "Residential") & (t.grp == "Sales") & t.ptype.isin(["Unit", "Villa"])]
t["year"] = t.date.dt.year
t["area"] = t.area.astype(str).str.strip().str.lower()
sell = t[(t.proc == "Sell") & (t.reg == "Existing Properties")]
bulk = sell.groupby([sell.pn.fillna(-1), sell.date]).date.transform("size") >= 10   # 10+ resales in one building on one day
sell = sell[~(bulk & sell.pn.notna())]
reg = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False)
reg["pn"] = pd.to_numeric(reg.project_number, errors="coerce")
reg = reg.dropna(subset=["pn"]).drop_duplicates("pn")
reg["pn"] = reg.pn.astype("int64")
reg = reg.set_index("pn")
units = (pd.to_numeric(reg.no_of_units, errors="coerce").fillna(0) + pd.to_numeric(reg.no_of_villas, errors="coerce").fillna(0))
units = units[units >= 20]
reg_area = reg.area_name_en.astype(str).str.strip().str.lower()

tp = t[t.pn.notna()].copy()
tp["pn"] = tp.pn.astype("int64")
first_off = tp[tp.reg == "Off-Plan Properties"].groupby("pn").date.min()
first_ready = tp[tp.reg == "Existing Properties"].groupby("pn").date.min()
hand_y = first_ready.dt.year
YEARS = list(range(2008, 2027))
sp = sell[sell.pn.notna()].assign(pn=lambda d: d.pn.astype("int64")).groupby(["pn", "year"]).size().unstack(fill_value=0)
sp = sp.reindex(index=units.index, columns=YEARS, fill_value=0)
sp[2026] = sp[2026] * 12 / 11
rate = sp.div(units, axis=0)
ok = pd.DataFrame({y: hand_y.reindex(rate.index) <= y - 2 for y in YEARS})
rate = rate.where(ok & (rate <= 1))
# area: all ready resales in the area (with or without a project number) per registered home in projects handed over by t-2
area_sell = sell.groupby(["area", "year"]).size().unstack(fill_value=0).reindex(columns=YEARS, fill_value=0)
area_sell[2026] = area_sell[2026] * 12 / 11
area_rate = {}
for y in YEARS:
    h = units[(hand_y.reindex(units.index) <= y - 2).values]
    au = h.groupby(reg_area.reindex(h.index)).sum()
    au = au[au >= 500]
    area_rate[y] = (area_sell[y].reindex(au.index) / au).where(lambda s: s <= 1)
area_of = reg_area.reindex(rate.index)

rows = []
for y in range(2010, 2024):
    own1 = rate[y]
    own3 = rate[[y - 2, y - 1, y]].mean(axis=1, skipna=False)
    fut = rate[[y + 1, y + 2, y + 3]].mean(axis=1, skipna=False)
    ar = area_of.map(area_rate[y])
    d = pd.DataFrame({"year": y, "OWN1": own1, "OWN3": own3, "AREA": ar, "FUT": fut, "area": area_of, "units": units.reindex(rate.index)})
    rows.append(d.dropna(subset=["OWN3", "FUT"]))
P = pd.concat(rows)
P.index.name = "pn"
P = P.reset_index().set_index(["pn", "year"])


def rho(g, a, b):
    g = g.dropna(subset=[a, b])
    return round(float(spearmanr(g[a], g[b]).correlation), 3), len(g)


res = {"by_year": {}}
for y, g in P.groupby(level="year"):
    res["by_year"][int(y)] = {k: rho(g, k, "FUT") for k in ("OWN3", "OWN1", "AREA")}
    g2 = g.dropna(subset=["AREA"])
    res["by_year"][int(y)]["OWN3_same_rows_as_AREA"] = rho(g2, "OWN3", "FUT")
TEST, FALL = [2021, 2022, 2023], [2014, 2015, 2016]
bt = res["by_year"]
res["pass"] = all(bt[y]["OWN3"][0] >= 0.3 and bt[y]["OWN3_same_rows_as_AREA"][0] > bt[y]["AREA"][0] for y in TEST)
# falling market: resale rate by liquidity third (from 2011-2013) in 2012-2013 and 2016-2019
base = rate[[2011, 2012, 2013]].mean(axis=1, skipna=False)
slow = rate[[2016, 2017, 2018, 2019]].mean(axis=1, skipna=False)
d = pd.DataFrame({"base": base, "slow": slow}).dropna()
d["third"] = pd.qcut(d.base.rank(method="first"), 3, labels=["Low", "Medium", "High"])
res["falling_market"] = {k: dict(n=int(len(g)), resales_per_100_2011_13=round(float(g.base.median() * 100), 2),
                                 resales_per_100_2016_19=round(float(g.slow.median() * 100), 2),
                                 kept=round(float((g.slow / g.base).replace(np.inf, np.nan).median()), 2))
                         for k, g in d.groupby("third", observed=True)}
res["falling_market_rank_held"] = round(float(spearmanr(d.base, d.slow).correlation), 3)
# liquidity and Return
rp = pd.read_parquet("/home/claude/study/return_buildings_panel.parquet")
j = rp.join(P[["OWN3"]], how="inner")
res["with_return"] = {int(y): rho(g, "OWN3", "R3_n") + rho(g, "OWN3", "R3_r") for y, g in j.groupby(level="year") if len(g) >= 30}
res["rows"] = int(len(P))
P.to_parquet("/home/claude/study/liquidity_panel.parquet")
json.dump(res, open(f"{B}/studies/liquidity_2026-12-11.json", "w"), indent=1)
for y, v in bt.items():
    print(y, v)
print("pass", res["pass"])
print("fall", res["falling_market"], "rank held", res["falling_market_rank_held"])
print("with return (R3_n rho,n, R3_r rho,n)", res["with_return"])

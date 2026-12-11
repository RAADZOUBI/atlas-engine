"""Engine v4 (11 Dec 2026): Risk, tested on what buyers lost when the market fell. Fixed before the run.

Question: which buildings lose money, and fall furthest, when Dubai falls?
Outcomes come from the Return panels already built (ready buildings and off-plan purchases), so Risk and Return share one target.
  LOSS  realised 3-year Return (price + rent) below zero
  DOWN  price-only 3-year change, ranked within the year (lower = fell further)
Market periods (same-building price change, not a mix of what sold):
  falling  start years 2014-2018 (outcomes 2017-2021): 22-79% of ready buildings and 42-70% of off-plan buys lost money
  rising   start years 2011-2013 and 2019-2023: almost nothing lost money, so LOSS cannot be tested there
Fit and test inside the only fall in the data:
  choose  start years 2014-2015 decide which signals join the Risk score (right sign on LOSS and DOWN in both years)
  test    start years 2016-2018 judge the Risk score (equal weights, no fitting). The two windows overlap in 2017-2018,
          so this is not a fully separate fall; said plainly.
  cost    rising years 2019-2023: does a high Risk score also cost return when prices rise? (reported, not a pass rule)
Signals at t (only what was known then; ranked within the year; higher = riskier, sign fixed before the run):
  AREA_FALL  the area's worst past fall, peak to trough, same-building price index from 2003 to t        +
  PROJ_FALL  the building's own worst past fall to t, pulled towards its area with 3 years' weight       +
  VOL        how much the area's yearly price change swung over the last 6 years (standard deviation)    +
  BETA       how strongly the area moved with Dubai, all years to t                                       +
  RUNUP      the area's price rise over the 3 years to t                                                  +
  PIPE       homes under construction in the area per completed home (DLD project register)              +
  OFFSHARE   share of the area's home sales in t that were off-plan                                       +
  THIN       few sales of the building in t (flipped sales count)                                         +
  DEV_NEW    (off-plan only) the developer had handed over no project before t                            +
  LOW_RET    the tested Return score, flipped (reference: is Risk just low Return?)                       +
Pass: the Risk score is right on LOSS (AUC above 0.5) and DOWN in every test year, and adds to the Return score
(loss rate of buildings in the top half of Return but the top third of Risk is higher than the rest of the top half).
Municipality data was checked first: its building register covers only Municipality-zoned land, not JVC, Dubai Hills,
Palm Jumeirah, Arjan and most freehold areas, so the DLD project register is the supply source.
"""
import json, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

B = "/home/claude/atlas-gps"
sys.path.insert(0, B)
t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "ptype", "usage", "date", "price", "size", "pn", "area", "reg"])
t = t[(t.date >= "2003-01-01") & (t.date <= "2026-11-30")]
S = t[(t.usage == "Residential") & (t.grp == "Sales") & t.ptype.isin(["Unit", "Villa"]) & t.pn.notna()].copy()
S["ppsm"] = S.price / S["size"]
S = S[S.ppsm.between(1500, 150000)]
S["year"] = S.date.dt.year
S["area"] = S.area.astype(str).str.strip().str.lower()
S["pn"] = S.pn.astype("int64")
S["off"] = S.reg.astype(str) == "Off-Plan Properties"

# ---- same-building price index by area
ps = S.groupby(["pn", "year"]).ppsm.agg(["median", "size"])
ps = ps[ps["size"] >= 5]["median"]
area_of = S.groupby("pn").area.agg(lambda s: s.mode().iat[0])
d = ps.reset_index()
d.columns = ["pn", "year", "sp"]
d = d.merge(d.assign(year=d.year + 1).rename(columns={"sp": "sp0"}), on=["pn", "year"])
d["dl"] = np.log(d.sp / d.sp0)
d = d[d.dl.abs() < 1.0]
d["area"] = d.pn.map(area_of)
YEARS = list(range(2004, 2027))
D = d.groupby("year").dl.median().reindex(YEARS)
Lg = d.groupby(["area", "year"]).dl.agg(["median", "size"])
L = Lg[Lg["size"] >= 3]["median"].unstack().reindex(columns=YEARS)          # area x year, real changes only
Lf = L.apply(lambda r: r.fillna(D), axis=1)                                  # gaps move with Dubai
first = L.apply(lambda r: r.first_valid_index(), axis=1)
Lf = Lf.apply(lambda r: r.where(r.index >= first[r.name]) if pd.notna(first[r.name]) else r * np.nan, axis=1)


def worst_fall(series):
    """Worst peak-to-trough of a cumulative log index, as a positive number (0.3 = fell 26%)."""
    s = series.dropna()
    if len(s) < 2:
        return np.nan
    i = np.concatenate([[0.0], s.cumsum().values])
    return float(np.max(np.maximum.accumulate(i) - i))


area_sig = {}
for a in Lf.index:
    real = L.loc[a]
    for y in range(2008, 2027):
        if (real.loc[:y].notna().sum()) < 4:
            continue
        hist = Lf.loc[a, :y]
        last6 = real.loc[y - 5:y].dropna()
        pairs = pd.concat([real.loc[:y], D.loc[:y]], axis=1).dropna()
        beta = np.polyfit(pairs.iloc[:, 1], pairs.iloc[:, 0], 1)[0] if len(pairs) >= 5 else np.nan
        area_sig[(a, y)] = dict(area_fall_v=worst_fall(hist), vol_v=last6.std() if len(last6) >= 4 else np.nan,
                                beta_v=beta, runup_v=hist.loc[y - 2:y].sum() if hist.loc[y - 2:y].notna().all() else np.nan)
A = pd.DataFrame(area_sig).T
A.index.names = ["area", "year"]

# building's own worst fall, pulled towards its area
dp = d.pivot(index="pn", columns="year", values="dl").reindex(columns=YEARS)
proj_fall = {}
for pn, r in dp.iterrows():
    a = area_of.get(pn)
    for y in range(2008, 2027):
        own = r.loc[:y]
        k = own.notna().sum()
        if k < 2:
            continue
        lo = own.first_valid_index()
        fill = Lf.loc[a, lo:y] if a in Lf.index else D.loc[lo:y]
        proj_fall[(pn, y)] = (worst_fall(own.loc[lo:].fillna(fill)), k)

# supply: homes under construction per completed home (DLD project register; handover = first ready sale)
reg = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False)
reg["pn"] = pd.to_numeric(reg.project_number, errors="coerce")
reg = reg.dropna(subset=["pn"]).drop_duplicates("pn")
reg["pn"] = reg.pn.astype("int64")
reg = reg.set_index("pn")
units = pd.to_numeric(reg.no_of_units, errors="coerce").fillna(0) + pd.to_numeric(reg.no_of_villas, errors="coerce").fillna(0)
started = pd.to_datetime(reg.project_start_date, errors="coerce")
dev = reg.developer_number
first_off = S[S.off].groupby("pn").date.min()
handover = S[~S.off].groupby("pn").date.min()
handover = handover[handover > first_off.reindex(handover.index).fillna(pd.Timestamp("1900-01-01"))]
reg_area = reg.area_name_en.astype(str).str.strip().str.lower()
pipe = {}
for y in range(2008, 2027):
    e = pd.Timestamp(f"{y}-12-31")
    done = handover[handover <= e].index
    uc = units[(started <= e) & ~units.index.isin(done)].groupby(reg_area).sum()
    cu = units[units.index.isin(done)].groupby(reg_area).sum()
    pipe[y] = (uc / cu.where(cu >= 200)).dropna()
offshare = S.groupby(["area", "year"]).off.mean()
dev_first_done = pd.Series({pn: h for pn, h in handover.items()}).groupby(dev.reindex(handover.index)).min()


def attach(P, offplan):
    P = P.copy()
    ar, yr = P.area.values, P.index.get_level_values("year")
    for c in ["area_fall_v", "vol_v", "beta_v", "runup_v"]:
        P[c] = [A[c].get((a, y), np.nan) for a, y in zip(ar, yr)]
    pf = []
    for (pn, y), a in zip(P.index, ar):
        own = proj_fall.get((pn, y))
        af = A["area_fall_v"].get((a, y), np.nan)
        if own is None or np.isnan(own[0]):
            pf.append(af)
        elif np.isnan(af):
            pf.append(own[0])
        else:
            pf.append((own[1] * own[0] + 3 * af) / (own[1] + 3))
    P["proj_fall_v"] = pf
    P["pipe_v"] = [pipe.get(y, pd.Series(dtype=float)).get(a, np.nan) for a, y in zip(ar, yr)]
    P["offshare_v"] = [offshare.get((a, y), np.nan) for a, y in zip(ar, yr)]
    P["thin_v"] = -(P["n0"] if offplan else P["ns"])
    if offplan:
        P["devnew_v"] = [float(not (pd.notna(dev.get(pn)) and pd.notna(dev_first_done.get(dev.get(pn))) and
                                    dev_first_done.get(dev.get(pn)) < pd.Timestamp(f"{y}-01-01"))) for pn, y in P.index]
    P["lowret_v"] = -P["MODEL"]
    return P


SIG = ["AREA_FALL", "PROJ_FALL", "VOL", "BETA", "RUNUP", "PIPE", "OFFSHARE", "THIN", "DEV_NEW", "LOW_RET"]
VAR = dict(AREA_FALL="area_fall_v", PROJ_FALL="proj_fall_v", VOL="vol_v", BETA="beta_v", RUNUP="runup_v", PIPE="pipe_v",
           OFFSHARE="offshare_v", THIN="thin_v", DEV_NEW="devnew_v", LOW_RET="lowret_v")
CHOOSE, TEST, COST = [2014, 2015], [2016, 2017, 2018], [2019, 2020, 2021, 2022, 2023]


def rank_in_year(P, col):
    return P.groupby(level="year")[col].rank(pct=True)


def year_stats(P, col):
    out = {}
    for y, g in P.groupby(level="year"):
        g = g.dropna(subset=[col, "R3", "P3"])
        if len(g) < 30:
            continue
        loss = (g.R3 < 0).astype(int)
        auc = roc_auc_score(loss, g[col]) if 0.1 <= loss.mean() <= 0.9 else np.nan
        out[int(y)] = dict(n=len(g), loss_rate=round(float(loss.mean()), 3),
                           auc_loss=None if np.isnan(auc) else round(float(auc), 3),
                           rho_down=round(float(spearmanr(g[col], g.P3).correlation), 3),
                           rho_R3=round(float(spearmanr(g[col], g.R3).correlation), 3))
    return out


def run(P, offplan, label):
    P = attach(P, offplan)
    sigs = [s for s in SIG if offplan or s != "DEV_NEW"]
    for s in sigs:
        P[s] = rank_in_year(P, VAR[s])
    res = {"signals": {}}
    chosen = []
    for s in sigs:
        st = year_stats(P, s)
        ok = all(st.get(y, {}).get("auc_loss") and st[y]["auc_loss"] > 0.5 and st[y]["rho_down"] < 0 for y in CHOOSE)
        res["signals"][s] = dict(by_year=st, chosen=bool(ok and s != "LOW_RET"),
                                 coverage=round(float(P[VAR[s]].notna().mean()), 3))
        if ok and s != "LOW_RET":
            chosen.append(s)
    res["chosen"] = chosen
    P["RISK"] = P[chosen].mean(axis=1, skipna=True).where(P[chosen].notna().sum(axis=1) >= max(1, len(chosen) // 2))
    P["RISK"] = rank_in_year(P, "RISK")
    st = year_stats(P, "RISK")
    res["risk_by_year"] = st
    res["pass_test_years"] = all(st.get(y, {}).get("auc_loss") and st[y]["auc_loss"] > 0.5 and st[y]["rho_down"] < 0 for y in TEST)
    # does Risk add to Return? top half of Return, split by Risk
    adds = {}
    for y in CHOOSE + TEST:
        g = P.xs(y, level="year").dropna(subset=["RISK", "MODEL", "R3"])
        top = g[g.MODEL >= g.MODEL.median()]
        hi = top[top.RISK >= 2 / 3]
        lo = top[top.RISK < 2 / 3]
        adds[y] = dict(top_half_high_risk_loss=round(float((hi.R3 < 0).mean()), 3), n_hi=len(hi),
                       top_half_rest_loss=round(float((lo.R3 < 0).mean()), 3), n_rest=len(lo),
                       high_risk_median_R3=round(float(hi.R3.median()), 3), rest_median_R3=round(float(lo.R3.median()), 3))
    res["adds_to_return"] = adds
    # loss rate and median fall by Risk third, falling years pooled (calibration for the live levels)
    fall = P[P.index.get_level_values("year").isin(CHOOSE + TEST)].dropna(subset=["RISK", "R3"])
    lvl = pd.cut(fall.RISK, [0, 1 / 3, 2 / 3, 1.0], labels=["Low", "Medium", "High"], include_lowest=True)
    res["falling_market_by_level"] = {k: dict(n=int(len(g)), loss_rate=round(float((g.R3 < 0).mean()), 3),
                                              median_P3=round(float(np.expm1(g.P3.median())), 3),
                                              worst_tenth_P3=round(float(np.expm1(g.P3.quantile(0.1))), 3))
                                      for k, g in fall.groupby(lvl, observed=True)}
    rise = P[P.index.get_level_values("year").isin(COST)].dropna(subset=["RISK", "R3"])
    lvl = pd.cut(rise.RISK, [0, 1 / 3, 2 / 3, 1.0], labels=["Low", "Medium", "High"], include_lowest=True)
    res["rising_market_by_level"] = {k: dict(n=int(len(g)), median_R3=round(float(g.R3.median()), 3),
                                             loss_rate=round(float((g.R3 < 0).mean()), 3))
                                     for k, g in rise.groupby(lvl, observed=True)}
    P.to_parquet(f"/home/claude/study/risk_panel_{label}.parquet")
    return res


ready = pd.read_parquet("/home/claude/study/return_buildings_panel.parquet")
offp = pd.read_parquet("/home/claude/study/offplan_return_panel.parquet")
out = {"ready": run(ready, False, "ready"), "offplan": run(offp, True, "offplan"),
       "periods": dict(choose=CHOOSE, test=TEST, cost=COST)}
out["area_signal_rows"] = int(len(A))
json.dump(out, open(f"{B}/studies/risk_2026-12-11.json", "w"), indent=1, default=float)
for k in ["ready", "offplan"]:
    r = out[k]
    print("==", k, "chosen:", r["chosen"], "pass:", r["pass_test_years"])
    for s, v in r["signals"].items():
        print(f"  {s:9s} cov {v['coverage']:.2f}", {y: (v['by_year'].get(y, {}).get('auc_loss'), v['by_year'].get(y, {}).get('rho_down'))
                                                     for y in CHOOSE + TEST}, "rise rhoR3",
              [v['by_year'].get(y, {}).get('rho_R3') for y in COST])
    print("  RISK", {y: (r["risk_by_year"].get(y, {}).get("auc_loss"), r["risk_by_year"].get(y, {}).get("rho_down")) for y in CHOOSE + TEST})
    print("  adds", r["adds_to_return"])
    print("  fall", r["falling_market_by_level"])
    print("  rise", r["rising_market_by_level"])

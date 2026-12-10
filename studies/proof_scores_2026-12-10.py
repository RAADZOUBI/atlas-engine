"""Proof test of every current engine score (10 Dec 2026).

Scores: Business Bay, JVC and Creek scored at 24 past dates (end of March and September, 2014-2025) with today's engine
settings (proof_scores_run.py); Forward Score at each date from forward.score_now_v2 at that date.
Outcome per project: change in the project's median flat AED/m2, from the 12 months before the date to the 12 months
ending 1 or 3 years after it (5+ sales in each), compared within its area and date.
Per score: rank correlation within area and date (pooled per date over the three areas on within-area ranks; 15+ projects),
the top third minus the bottom third in points, and the same split by the Dubai phase of the date's year.
Bands: Timing Buy minus Wait; rating A and above minus B and C; risk Low minus High and Severe.
Caveats: weights were set with data that overlaps these years (Pulse weights by backtest on 5 Dec 2026; Forward set-up
chosen on its 2017-2025 walk-forward), so this is a consistency check, not a clean out-of-sample test.
"""
import glob, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
B = "/home/claude/atlas-gps"
import yaml
cfg = yaml.safe_load(open(f"{B}/atlas_engine/config/engine.yaml")); dc = cfg["data"]
AREA = {"bb": "Business Bay", "jvc": "Al Barsha South Fourth", "creek": "Al Khairan First"}
T = pd.concat([pd.read_parquet(f) for f in glob.glob("/home/claude/study/proof_cache/*.parquet") if pd.read_parquet(f).shape[0]], ignore_index=True)
T["pn"] = pd.to_numeric(T.dld_project_no, errors="coerce")
T = T.dropna(subset=["pn"])
mode = lambda s: s.mode().iat[0] if s.notna().any() and len(s.mode()) else np.nan
NUM = ["market_atlas", "asset", "pulse", "alpha", "gravity", "forward_score", "forward_vs_area_pct"]
for c in NUM:
    T[c] = pd.to_numeric(T[c], errors="coerce")
P = T.groupby(["area_id", "as_of", "pn"]).agg({**{c: "median" for c in NUM}, **{c: mode for c in ("timing", "rating", "risk")}}).reset_index()
RK = {r: i for i, r in enumerate(["AAA", "AA", "A", "BBB", "BB", "B", "C"])}
P["rating_rank"] = -P.rating.map(RK)
P["risk_rank"] = -P.risk.map({"Low": 0, "Medium": 1, "High": 2, "Severe": 3})
P["timing_rank"] = P.timing.map({"Buy": 1, "Hold": 0, "Wait": -1})

t = pd.read_parquet(f"{B}/data/store/tx.parquet")
t = t[t.area.isin(AREA.values())]
for c in ("grp", "proc", "ptype", "sub"):
    t[c] = t[c].astype(str)
S = t[(t.grp == "Sales") & t.proc.isin(dc["sales_procedures"]) & (t.ptype == "Unit") & t["sub"].isin(dc["residential_sub_types"])].dropna(subset=["date", "size", "price", "pn"]).copy()
S["ppsm"] = S.price / S["size"]
S = S[S["size"].between(*dc["size_sqm"]) & (S.price >= dc["min_price_aed"]) & S.ppsm.between(*dc["ppsm_aed"]) & (S.date <= "2026-11-30")]
S["pn"] = S.pn.astype(int)
def med(d0, d1):
    w = S[(S.date > d0) & (S.date <= d1)].groupby("pn").ppsm.agg(["median", "size"])
    return w["median"].where(w["size"] >= 5)
for k in (1, 3):
    P[f"out_{k}"] = np.nan
for d in P.as_of.unique():
    D = pd.Timestamp(d); base = med(D - pd.Timedelta(days=365), D)
    for k in (1, 3):
        end = D + pd.Timedelta(days=365 * k)
        if end > pd.Timestamp("2026-11-30"):
            continue
        fut = med(end - pd.Timedelta(days=365), end)
        m = P.as_of == d
        P.loc[m, f"out_{k}"] = np.log(P.loc[m, "pn"].map(fut) / P.loc[m, "pn"].map(base))
# Clean outcome: windows after the score date only (6 months from the date, against 6 months from 1 or 3 years later),
# so noise in the 12 months the scores read cannot flow into the outcome (mean reversion of noisy medians).
def med6(d0, d1):
    w = S[(S.date > d0) & (S.date <= d1)].groupby("pn").ppsm.agg(["median", "size"])
    return w["median"].where(w["size"] >= 3)
for d in P.as_of.unique():
    D = pd.Timestamp(d); b6 = med6(D, D + pd.Timedelta(days=182)); m = P.as_of == d
    for k in (1, 3):
        e = D + pd.Timedelta(days=365 * k)
        if e + pd.Timedelta(days=182) > pd.Timestamp("2026-11-30"):
            continue
        P.loc[m, f"out_{k}c"] = np.log(P.loc[m, "pn"].map(med6(e, e + pd.Timedelta(days=182))) / P.loc[m, "pn"].map(b6))
OUTS = [f"{k}" for k in (1, 3)] + [f"{k}c" for k in (1, 3)]
for k in OUTS:
    P[f"rel_{k}"] = P[f"out_{k}"] - P.groupby(["area_id", "as_of"])[f"out_{k}"].transform("median")
PH = {int(y): v["phase"] for y, v in json.load(open("/home/claude/study/gravity_layers.json"))["phases"].items()}
P["year"] = pd.to_datetime(P.as_of).dt.year
P["side"] = np.where(P.year.map(PH).isin(["Rising", "Peak"]), "rising", "falling")

SC = ["market_atlas", "asset", "pulse", "alpha", "gravity", "forward_score", "rating_rank", "timing_rank", "risk_rank"]
out = {"project_dates": int(len(P)), "dates": sorted(P.as_of.unique().tolist()), "scores": {}, "bands": {}}
def per_date(s, k):
    res = {}
    for d, g in P.groupby("as_of"):
        g = g[[s, f"out_{k}", "area_id", f"rel_{k}"]].dropna()
        if len(g) < 15:
            continue
        rs = g.groupby("area_id")[s].rank(pct=True); ro = g.groupby("area_id")[f"out_{k}"].rank(pct=True)
        hi, lo = g[rs >= 2 / 3][f"rel_{k}"].median(), g[rs <= 1 / 3][f"rel_{k}"].median()
        res[d] = (spearmanr(rs, ro).statistic, 100 * (hi - lo), len(g))
    return res
def summ(res, keep=lambda d: True):
    v = [x for d, x in res.items() if keep(d)]
    if not v:
        return None
    return dict(rank=round(float(np.mean([x[0] for x in v])), 3), right=f"{sum(x[0] > 0 for x in v)}/{len(v)}",
                top_minus_bottom_pts=round(float(np.mean([x[1] for x in v])), 1), projects=int(np.mean([x[2] for x in v])))
side = lambda d: "rising" if PH.get(int(d[:4])) in ("Rising", "Peak") else "falling"
for k in OUTS:
    for s in SC:
        r = per_date(s, k)
        out["scores"][f"{s} | {k}y"] = dict(all=summ(r), rising=summ(r, lambda d: side(d) == "rising"), falling=summ(r, lambda d: side(d) == "falling"),
                                            by_date={d: round(x[0], 3) for d, x in r.items()})
    for nm, col, hi, lo in (("Timing Buy - Wait", "timing", ["Buy"], ["Wait"]), ("Rating A+ - B and C", "rating", ["AAA", "AA", "A"], ["B", "C"]),
                            ("Risk Low - High/Severe", "risk", ["Low"], ["High", "Severe"])):
        v = []
        for d, g in P.groupby("as_of"):
            a, b = g[g[col].isin(hi)][f"rel_{k}"].dropna(), g[g[col].isin(lo)][f"rel_{k}"].dropna()
            if len(a) >= 5 and len(b) >= 5:
                v.append((d, 100 * (a.median() - b.median()), len(a), len(b)))
        out["bands"][f"{nm} | {k}y"] = dict(mean_pts=round(float(np.mean([x[1] for x in v])), 1) if v else None,
                                           right=f"{sum(x[1] > 0 for x in v)}/{len(v)}", by_date={x[0]: round(x[1], 1) for x in v})
json.dump(out, open("/home/claude/study/proof_scores.json", "w"), indent=1)
P.to_parquet("/home/claude/study/proof_scores_panel.parquet")
print("project-dates", len(P), {k: int(P[f"out_{k}"].notna().sum()) for k in OUTS})
for key, v in out["scores"].items():
    f = lambda x: f"{x['rank']:+.3f} [{x['right']}] {x['top_minus_bottom_pts']:+.1f}pts" if x else "   na"
    print(f"{key:22s} all {f(v['all'])} | rising {f(v['rising'])} | falling {f(v['falling'])}")
for key, v in out["bands"].items():
    print(f"{key:30s} {v['mean_pts']} pts [{v['right']}] {v['by_date']}")

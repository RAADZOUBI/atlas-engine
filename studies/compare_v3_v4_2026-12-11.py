"""v4 against v3 on the same buildings, the same years and the same outcomes (11 Dec 2026). Fixed before the run.

Years: purchases at the end of 2021, 2022 and 2023 (v4's test years: its weights were frozen on 2010-2017).
Outcomes, from the v4 panels (same for both engines):
  R3  what an owner earned over 3 years: price change (year t median to year t+3 median) plus rent
  P3  the price part alone          P1  the 1-year price change (v3 Forward's own horizon)
  each Dubai-wide (ranked within the year) and inside the area (ranked within area and year, areas with 5+ buildings).
Scores:
  v4  Return score (ready: studies/return_buildings; off-plan: studies/offplan_return), data to the end of year t
  v3  Forward Score as live (5+ sales; walk-forward: each year scored by a model trained only on earlier years),
      at 31 December of year t, so both engines know the same data. Forward is v3's only Dubai-wide building forecast.
  v3 full (Market Atlas and the AAA-C rating) exists at past dates only for Business Bay, JVC and Creek (proof run of
      10 Dec 2026, end of March and September); compared there at 30 Sep of t and 31 Mar of t+1. Its weights were set
      with data overlapping these years, which favours v3.
Judged on: rank correlation (Spearman) on the buildings both engines scored, and what the top fifth earned against the rest.
v4 counts as better if it ranks the Return outcome higher than v3 in every test year, Dubai-wide and inside areas.
Correction after the first run (said plainly): the outcomes above start from year t's median price, the same prices v4
reads, so noise in that year flows into both v4's score and the outcome and flatters v4 (v3's own proof used outcomes
starting after the score date). Clean outcomes now judge both engines, starting after the score date:
  C1  1-year price change, median of year t+1 to year t+2
  C2  2-year price change, median of year t+1 to year t+3 (the latest the data reaches for 2023)
  RC  what a buyer in year t+1 earned to year t+3: exp(C2) - 1 + rent.
      Ready: 2 years of the building's yield in t+1 (same shrunk yield as the panel).
      Off-plan: price paid = the off-plan median in t+1; rent = its new-lease rent per m2 in t+2 and t+3 (5+ leases).
The first run's numbers are kept in the output as "first_run_shared_year".
Extra years 2018-2020 (decided after the clean run, reported apart, not part of the pass rule): neither engine's test
years, and 2018-2020 includes the end of the last fall. Not fully untouched: v4's base-year outcomes reach 2020, and
v3 Forward's set-up was chosen on its 2017-2025 walk-forward.
Caveat said plainly: v4's design was chosen after earlier area-level looks at 2021-2023, so its test years are not as
untouched as v3 Forward's walk-forward.
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr

B = "/home/claude/atlas-gps"
YEARS = [2021, 2022, 2023]
ready = pd.read_parquet("/home/claude/study/return_buildings_panel.parquet").reset_index()
offp = pd.read_parquet("/home/claude/study/offplan_return_panel.parquet").reset_index()
# 1-year price change for ready buildings from the panel's yearly medians
sp = ready.set_index(["pn", "year"]).sp.where(ready.set_index(["pn", "year"]).ns >= 5)
nxt = sp.copy()
nxt.index = pd.MultiIndex.from_arrays([nxt.index.get_level_values(0), nxt.index.get_level_values(1) - 1])
ready["P1"] = np.log(nxt.reindex(pd.MultiIndex.from_frame(ready[["pn", "year"]])).values / sp.reindex(pd.MultiIndex.from_frame(ready[["pn", "year"]])).values)

# clean outcomes (start after the score date)
rs = ready.set_index(["pn", "year"])
sp5 = rs.sp.where(rs.ns >= 5)
def at(series, df, k):
    return series.reindex(pd.MultiIndex.from_arrays([df.pn, df.year + k])).values
ready["C1"] = np.log(at(sp5, ready, 2) / at(sp5, ready, 1))
ready["C2"] = np.log(at(sp5, ready, 3) / at(sp5, ready, 1))
ready["RC"] = np.exp(ready.C2) - 1 + 2 * at(rs.YP_v, ready, 1)
os_ = offp.set_index(["pn", "year"])
rent5 = rs.rp.where(rs.nr >= 5)
base = at(os_.p0, offp, 1)
offp["C2"] = np.log(at(sp5, offp, 3) / base)
offp["RC"] = np.exp(offp.C2) - 1 + (np.nan_to_num(at(rent5, offp, 2)) + np.nan_to_num(at(rent5, offp, 3))) / base

F = pd.read_parquet("/home/claude/study/fwd_hist_n5.parquet", columns=["pn", "T", "pred", "area_l"])
F["T"] = pd.to_datetime(F["T"])
F = F[(F["T"].dt.month == 12) & (F["T"].dt.day == 31)].assign(year=lambda d: d["T"].dt.year, pn=lambda d: d.pn.astype("int64"))
F = F.groupby(["pn", "year"]).pred.mean().rename("v3_forward")


def compare(D, s4, s3, outs, years=None):
    res = {}
    for y in (years or YEARS):
        g = D[D.year == y].dropna(subset=[s4, s3])
        r = {"n": int(len(g))}
        for o in outs:
            h = g.dropna(subset=[o])
            if len(h) < 30:
                continue
            r[f"{o}_dubai"] = (round(float(spearmanr(h[s4], h[o]).correlation), 3), round(float(spearmanr(h[s3], h[o]).correlation), 3))
            w = h.groupby("area").filter(lambda a: len(a) >= 5)
            if len(w) >= 30:
                rk = lambda c: w.groupby("area")[c].rank(pct=True)
                r[f"{o}_in_area"] = (round(float(spearmanr(rk(s4), rk(o)).correlation), 3), round(float(spearmanr(rk(s3), rk(o)).correlation), 3), int(len(w)))
            top = lambda c: h[c] >= h[c].quantile(0.8)
            r[f"{o}_top_fifth_vs_rest"] = dict(v4=(round(float(h[o][top(s4)].median()), 3), round(float(h[o][~top(s4)].median()), 3)),
                                               v3=(round(float(h[o][top(s3)].median()), 3), round(float(h[o][~top(s3)].median()), 3)))
        res[y] = r
    return res


out = {"first_run_shared_year": {}}
D = ready.join(F, on=["pn", "year"])
out["first_run_shared_year"]["ready"] = compare(D, "MODEL", "v3_forward", ["R3", "P3", "P1"])
out["ready_dubai_v4_vs_v3forward"] = compare(D, "MODEL", "v3_forward", ["RC", "C2", "C1"])
out["ready_coverage"] = {y: dict(v4=int(((D.year == y) & D.MODEL.notna() & D.RC.notna()).sum()),
                                 v3=int(((D.year == y) & D.v3_forward.notna() & D.RC.notna()).sum()),
                                 both=int(((D.year == y) & D.MODEL.notna() & D.v3_forward.notna() & D.RC.notna()).sum())) for y in YEARS}
O = offp.join(F, on=["pn", "year"])
out["first_run_shared_year"]["offplan"] = compare(O, "MODEL", "v3_forward", ["R3", "P3"])
out["offplan_dubai_v4_vs_v3forward"] = compare(O, "MODEL", "v3_forward", ["RC", "C2"])
out["offplan_coverage"] = {y: dict(v4=int(((O.year == y) & O.MODEL.notna() & O.RC.notna()).sum()),
                                   both=int(((O.year == y) & O.MODEL.notna() & O.v3_forward.notna() & O.RC.notna()).sum())) for y in YEARS}

# v3 full scores in Business Bay, JVC and Creek
Q = pd.read_parquet("/home/claude/study/proof_scores_panel.parquet", columns=["area_id", "as_of", "pn", "market_atlas", "rating_rank", "forward_score"])
Q["as_of"] = pd.to_datetime(Q.as_of)
Q["pn"] = Q.pn.astype("int64")
full = {}
for tag, (m, d, shift) in {"sep_t": (9, 30, 0), "mar_t1": (3, 31, 1)}.items():
    q = Q[(Q.as_of.dt.month == m) & (Q.as_of.dt.day == d)].assign(year=lambda x: x.as_of.dt.year - shift)
    q = q.groupby(["pn", "year"])[["market_atlas", "rating_rank"]].mean()
    for src, P in (("ready", ready), ("offplan", offp)):
        X = P.join(q, on=["pn", "year"]).dropna(subset=["market_atlas"])
        full[f"{src}_{tag}_market_atlas"] = compare(X, "MODEL", "market_atlas", ["RC", "C2"])
        full[f"{src}_{tag}_rating"] = compare(X, "MODEL", "rating_rank", ["RC", "C2"])
out["three_areas_v4_vs_v3_full"] = full


def verdict(res, key):
    ys = [res[y].get(key) for y in YEARS if res[y].get(key)]
    return dict(v4_wins=sum(a[0] > a[1] for a in ys), years=len(ys), v4_mean=round(float(np.mean([a[0] for a in ys])), 3) if ys else None,
                v3_mean=round(float(np.mean([a[1] for a in ys])), 3) if ys else None)


out["verdict"] = {f"{k}|{o}": verdict(out[k], o) for k in ("ready_dubai_v4_vs_v3forward", "offplan_dubai_v4_vs_v3forward")
                  for o in ("RC_dubai", "RC_in_area", "C2_dubai", "C2_in_area", "C1_dubai", "C1_in_area")}
out["verdict_three_areas"] = {f"{k}|{o}": verdict(v, o) for k, v in full.items() for o in ("RC_dubai", "RC_in_area", "C2_dubai")}
EXTRA = [2018, 2019, 2020]
out["extra_years"] = dict(ready=compare(D, "MODEL", "v3_forward", ["RC", "C2", "C1"], EXTRA),
                          offplan=compare(O, "MODEL", "v3_forward", ["RC", "C2"], EXTRA))
for k in ("ready", "offplan"):
    print("extra", k, {y: {o: out["extra_years"][k][y].get(o) for o in ("RC_dubai", "C2_dubai", "C1_dubai", "RC_in_area")} | {"n": out["extra_years"][k][y]["n"]} for y in EXTRA})
    print("extra top fifth", k, {y: out["extra_years"][k][y].get("RC_top_fifth_vs_rest") for y in EXTRA})
json.dump(out, open(f"{B}/studies/compare_v3_v4_2026-12-11.json", "w"), indent=1, default=str)
print(json.dumps(out["ready_coverage"]), json.dumps(out["offplan_coverage"]))
for k, v in out["verdict"].items():
    print(k, v)
for k, v in out["verdict_three_areas"].items():
    print(k, v)
for y in YEARS:
    print(y, "ready top fifth RC", out["ready_dubai_v4_vs_v3forward"][y].get("RC_top_fifth_vs_rest"),
          "| offplan", out["offplan_dubai_v4_vs_v3forward"][y].get("RC_top_fifth_vs_rest"))
for k in ("ready_dubai_v4_vs_v3forward", "offplan_dubai_v4_vs_v3forward"):
    print(k, {y: {o: out[k][y].get(o) for o in ("RC_dubai", "C2_dubai", "C1_dubai", "RC_in_area")} for y in YEARS})

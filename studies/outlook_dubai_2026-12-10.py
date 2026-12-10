"""Dubai-wide Outlook (10 Dec 2026). Fixed before the run.

Projects: today's Forward walk-forward (each year scored by a model trained on earlier years), every quarter 2018-2025.
Area score at date T (known then): the mean of the area's ranks on
  - the phase reading: the frozen 3-year price model for the side of the market in the last full year (weights learned
    on 2008-2020),
  - People (holding, occupancy, renewals) in the last full year,
  - Life from the map snapshot of 1 January of T's year.
Combined = half the area score's rank and half the project's Forward rank inside its area.
Outcome: the project's own clean price change across Dubai (not against its area): the 6 months after T against the
6 months starting 1 or 3 years later, 3+ flat sales each, ranked among all projects that date.
Pass: the combined beats Forward's Dubai-wide rank by 0.02 or more at 1 and 3 years, positive in at least two thirds
of years. Also shown: each part alone.
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
B = "/home/claude/atlas-gps"
H = pd.read_parquet("/home/claude/study/fwd_hist_n10_clean.parquet")
import sys
sys.path.insert(0, B)
from atlas_engine import proof
from atlas_engine.run import load_cfg
cfg, _ = load_cfg(B)
end = pd.Timestamp(cfg["data"]["complete_to"])
S = proof._flats(B, cfg)
H["clean3"] = np.nan
for T, g in H.groupby("T"):
    H.loc[g.index, "clean3"] = proof.clean_outcome(S, g.pn.astype(int), pd.Timestamp(T), 3, end).values
G = pd.read_parquet("/home/claude/study/gravity_layers_panel.parquet").reset_index()
w = json.load(open("/home/claude/study/gravity_layers.json"))["models"]["A price | 3y"]
up, dn = w["weights_up"], w["weights_down"]
P_, M_ = G.PRICE.fillna(.5), G.MOM.fillna(.5)
G["reading"] = np.where(G.up, up["const"] + up["PRICE"] * P_ + up["MOM"] * M_, dn["const"] + dn["PRICE"] * P_ + dn["MOM"] * M_)
L = pd.read_parquet(f"{B}/data/cache/life_area_year.parquet")
L["area_l"] = L.area.str.strip().str.lower()
H["Y"] = H["T"].dt.year
A = G[["area", "year", "reading", "PEOPLE"]].rename(columns={"area": "area_l"})
A["Y"] = A.year + 1                                         # the last full year before T's year
H = H.merge(A[["area_l", "Y", "reading", "PEOPLE"]], on=["area_l", "Y"], how="left")
H = H.merge(L[["area_l", "year", "life"]].rename(columns={"year": "Y"}), on=["area_l", "Y"], how="left")
H = H[(H.Y >= 2018)]
g = H.groupby("T")
H["r_reading"], H["r_people"], H["r_life"] = g.reading.rank(pct=True), g.PEOPLE.rank(pct=True), g.life.rank(pct=True)
H["area_score"] = H[["r_reading", "r_people", "r_life"]].mean(axis=1, skipna=True)
H["area_rank"] = H.groupby("T").area_score.rank(pct=True)
H["fwd_in_area"] = H.groupby(["T", "area_l"]).s.rank(pct=True)
H["fwd_dubai"] = H.groupby("T").s.rank(pct=True)
H["combined"] = 0.5 * H.area_rank + 0.5 * H.fwd_in_area
H["combined"] = H.combined.where(H.area_rank.notna(), H.fwd_dubai)
out = {"cases_1y": int(H.clean.notna().sum()), "cases_3y": int(H.clean3.notna().sum()),
       "share_with_area_score": round(float(H.area_rank.notna().mean()), 3), "signals": {}}
for o, lab in (("clean", "1y"), ("clean3", "3y")):
    for s in ("fwd_dubai", "fwd_in_area", "area_rank", "r_reading", "r_people", "r_life", "combined"):
        by = {}
        for Y, gg in H[H[o].notna()].groupby("Y"):
            v = [q[[s, o]].dropna().corr("spearman").iloc[0, 1] for _, q in gg.groupby("T") if q[[s, o]].dropna().shape[0] >= 30]
            if v:
                by[int(Y)] = round(float(np.nanmean(v)), 3)
        vals = list(by.values())
        q = H[H[o].notna() & H[s].notna()]
        sp = q.groupby("T")[s].rank(pct=True)
        beat = (100 * (q[o] > q.groupby("T")[o].transform("median"))).groupby(pd.cut(sp, [0, .2, .4, .6, .8, 1], labels=False, include_lowest=True)).mean().round().to_dict()
        out["signals"][f"{s} | {lab}"] = dict(mean=round(float(np.mean(vals)), 3) if vals else None, right=f"{sum(v > 0 for v in vals)}/{len(vals)}",
                                              by_year=by, beat_dubai_median_by_fifth=beat)
json.dump(out, open("/home/claude/study/outlook_dubai.json", "w"), indent=1)
print("cases", out["cases_1y"], out["cases_3y"], "with area score", out["share_with_area_score"])
for k, v in out["signals"].items():
    print(f"{k:22s} {v['mean']:+.3f} [{v['right']}]  fifths (bottom..top) {list(v['beat_dubai_median_by_fifth'].values())}  {v['by_year']}")

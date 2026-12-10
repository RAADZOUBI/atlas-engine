"""Outlook coverage test (10 Dec 2026), fixed before the run: build the Forward v2 walk-forward (each year scored by a
model trained on earlier years only) on a panel that reads projects with 5+ flat sales in 6 months instead of 10+.
Pass for the projects it adds (5-9 sales): rank against the next 12 months' change vs area, Dubai-wide, positive on
average and in at least two thirds of years 2017-2025, and at least two thirds of the strength on 10+ projects; and the
10+ projects must not lose more than 0.02. Also the clean proof outcome inside Business Bay, JVC and Creek."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/atlas-gps")
from atlas_engine import forward
forward.configure("/home/claude/atlas-gps")
out = {}
for tag, f in (("n10", "/home/claude/atlas-gps/data/cache/forward_panel.parquet"), ("n5", "/home/claude/study/forward_panel_n5.parquet")):
    P = pd.read_parquet(f)
    H = forward.history(P, years=range(2017, 2026))
    H.to_parquet(f"/home/claude/study/fwd_hist_{tag}.parquet")
    print(tag, "history rows", len(H), flush=True)
def per_year(H, mask, within=False):
    r = {}
    for Y, g in H[mask].groupby(H["T"].dt.year):
        vals = []
        for T, gg in g.groupby("T" if not within else ["T", "area_l"]):
            if len(gg) >= (8 if within else 15):
                vals.append(gg[["s", "rel_t"]].corr("spearman").iloc[0, 1])
        if vals:
            r[int(Y)] = round(float(np.nanmean(vals)), 3)
    return r
H10 = pd.read_parquet("/home/claude/study/fwd_hist_n10.parquet"); H5 = pd.read_parquet("/home/claude/study/fwd_hist_n5.parquet")
# score ranks are computed among all projects at each date; read the added group inside the n5 run
H5["s_pct_all"] = H5.groupby("T").s.rank(pct=True)
for name, H, m in (("10+ (today)", H10, H10.n6 >= 10), ("10+ in the 5+ run", H5, H5.n6 >= 10), ("added 5-9", H5, H5.n6 < 10), ("all in the 5+ run", H5, H5.n6 >= 5)):
    d, w = per_year(H, m), per_year(H, m, within=True)
    out[name] = dict(rows=int(m.sum()), dubai=d, dubai_mean=round(float(np.mean(list(d.values()))), 3), dubai_right=f"{sum(v > 0 for v in d.values())}/{len(d)}",
                     within=w, within_mean=round(float(np.mean(list(w.values()))), 3) if w else None)
    print(f"{name:22s} rows {out[name]['rows']:6d}  Dubai {out[name]['dubai_mean']:+.3f} [{out[name]['dubai_right']}]  within area {out[name]['within_mean']}")
# odds for the added group: top fifth (of all projects at the date) beating its area
for name, H, m in (("10+ (today)", H10, H10.n6 >= 10), ("added 5-9", H5, H5.n6 < 10)):
    q = H[m].copy(); s = q.s_pct if "s_pct" in q else q.groupby("T").s.rank(pct=True)
    q["fifth"] = pd.cut(s, [0, .2, .4, .6, .8, 1.0], labels=False, include_lowest=True)
    out[name]["beat_area_by_fifth_pct"] = (100 * (q.rel_t > 0).groupby(q.fifth).mean()).round().to_dict()
    print(name, "beat area by fifth (bottom..top):", out[name]["beat_area_by_fifth_pct"])
json.dump(out, open("/home/claude/study/fwd_cov_test.json", "w"), indent=1)

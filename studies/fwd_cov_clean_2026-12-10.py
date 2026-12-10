"""Clean check of the coverage test: the outcome uses only sales after the score date (the 6 months after it against
the 6 months starting 1 year later, 3+ sales each), against the area's median of the same, so noise in the months the
score read cannot flow into it. Same pass mark."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/atlas-gps")
from atlas_engine import forward
from atlas_engine.run import load_cfg
cfg, _ = load_cfg("/home/claude/atlas-gps")
S = forward.load("/home/claude/atlas-gps", cfg)["S"]
end = pd.Timestamp(cfg["data"]["complete_to"])
def med(a, b):
    w = S[(S.date > a) & (S.date <= b)].groupby("pn").ppsm.agg(["median", "size"])
    return w["median"].where(w["size"] >= 3)
out = {}
for tag in ("n10", "n5"):
    H = pd.read_parquet(f"/home/claude/study/fwd_hist_{tag}.parquet")
    H["clean"] = np.nan
    for T, g in H.groupby("T"):
        if T + pd.Timedelta(days=547) > end:
            continue
        b, f = med(T, T + pd.Timedelta(days=182)), med(T + pd.Timedelta(days=365), T + pd.Timedelta(days=547))
        H.loc[g.index, "clean"] = np.log(g.pn.map(f) / g.pn.map(b)).values
    H["clean_rel"] = H.clean - H.groupby(["T", "area_l"]).clean.transform("median")
    H.to_parquet(f"/home/claude/study/fwd_hist_{tag}_clean.parquet")
    groups = [("10+ (today)", H.n6 >= 10)] if tag == "n10" else [("10+ in the 5+ run", H.n6 >= 10), ("added 5-9", H.n6 < 10)]
    for name, m in groups:
        q = H[m & H.clean_rel.notna()]
        yr = {}
        for Y, g in q.groupby(q["T"].dt.year):
            v = [gg[["s", "clean_rel"]].corr("spearman").iloc[0, 1] for T, gg in g.groupby("T") if len(gg) >= 15]
            if v:
                yr[int(Y)] = round(float(np.nanmean(v)), 3)
        s = q.groupby("T").s.rank(pct=True)
        fifth = pd.cut(s, [0, .2, .4, .6, .8, 1.0], labels=False, include_lowest=True)
        beat = (100 * (q.clean_rel > 0).groupby(fifth).mean()).round().to_dict()
        out[name] = dict(rows=int(len(q)), by_year=yr, mean=round(float(np.mean(list(yr.values()))), 3), right=f"{sum(v > 0 for v in yr.values())}/{len(yr)}", beat_by_fifth=beat)
        print(f"{name:20s} rows {len(q):6d}  clean rank {out[name]['mean']:+.3f} [{out[name]['right']}]  beat by fifth {beat}  {yr}")
json.dump(out, open("/home/claude/study/fwd_cov_clean.json", "w"), indent=1)

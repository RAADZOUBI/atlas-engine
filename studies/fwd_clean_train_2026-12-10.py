"""Forward retrained on the clean outcome (10 Dec 2026). Fixed before the run.

Target: the project's median AED/m2 in the 6 months starting 1 year after the date against the 6 months after it
(3+ flat sales each), minus its area's median of the same (5+ projects in the area at that date). The model, the
cheaper-than-area rule, the look-alikes, the expected-change curve and the ranges are all fitted to it.
Walk-forward: each year 2017-2025 is scored by models trained only on dates whose clean outcome ended before that year.
Both models are measured on the same clean outcome.
Adopt if: Dubai-wide rank at least 0.02 above today's model, positive in at least 7 of 9 years, above the simple rule,
and not lower inside areas.
"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/atlas-gps")
from atlas_engine import forward, proof
from atlas_engine.run import load_cfg
B = "/home/claude/atlas-gps"
cfg, _ = load_cfg(B)
end = pd.Timestamp(cfg["data"]["complete_to"])
forward.configure(B)
P = pd.read_parquet(f"{B}/data/cache/forward_panel.parquet")
S = proof._flats(B, cfg)
P["clean"] = np.nan
for T, g in P.groupby("T"):
    P.loc[g.index, "clean"] = proof.clean_outcome(S, g.pn.astype(int), pd.Timestamp(T), 1, end).values
P["n_clean"] = P.groupby(["T", "area_l"]).clean.transform("count")
P["clean_rel"] = np.where(P.n_clean >= 5, P.clean - P.groupby(["T", "area_l"]).clean.transform("median"), np.nan)
P.to_parquet("/home/claude/study/forward_panel_clean.parquet", index=False)
print("rows with clean outcome", int(P.clean_rel.notna().sum()), "of", len(P), flush=True)

OFFSET = pd.Timedelta(days=547)
def prep_clean(P):
    P = P.copy()
    P["target_c"] = P.clean.clip(-0.5, 0.8)
    P["rel_t"] = P.clean_rel.clip(-0.6, 0.6)
    return P

def history(P, years, prep, offset):
    P = prep(P); out = []
    for Y in years:
        te = P[(P["T"].dt.year == Y)].copy()
        tr = P[(P["T"] + offset < pd.Timestamp(f"{Y}-01-01")) & P.rel_t.notna()]
        M = forward.fit(tr); X = te[forward.FEATURES]
        te["pred"], te["lo_q"], te["hi_q"] = M["mid"].predict(X), M["lo"].predict(X), M["hi"].predict(X)
        te["b"] = forward.blend(te); te = te.join(forward.analogs(tr, te)); te["s"] = forward.score_v2(te)
        out.append(te)
    H = pd.concat(out)
    H["s_pct"] = H.groupby("T").s.rank(pct=True)
    H["down"] = (H.pred - np.minimum(H.lo_q, H.pred)).clip(lower=0.005); H["up"] = (np.maximum(H.hi_q, H.pred) - H.pred).clip(lower=0.005)
    return H

years = range(2017, 2026)
Hn = history(P, years, prep_clean, OFFSET)
Hn = Hn.drop(columns=["clean_rel"]).join(P[["clean_rel"]])
Ho = pd.read_parquet("/home/claude/study/fwd_hist_n10_clean.parquet")          # today's model, walk-forward, with clean outcomes
def scorecard(H, col="s", target="clean_rel"):
    q = H[H[target].notna()].copy(); q["rule"] = -q.rel_area
    by = {}
    for Y, g in q.groupby(q["T"].dt.year):
        f = [gg[[col, target]].corr("spearman").iloc[0, 1] for _, gg in g.groupby("T") if len(gg) >= 15]
        w = [gg[[col, target]].corr("spearman").iloc[0, 1] for _, gg in g.groupby(["T", "area_l"]) if len(gg) >= 8]
        r = [gg[["rule", target]].corr("spearman").iloc[0, 1] for _, gg in g.groupby("T") if len(gg) >= 15]
        by[int(Y)] = (round(float(np.nanmean(f)), 3), round(float(np.nanmean(w)), 3), round(float(np.nanmean(r)), 3))
    sp = q.groupby("T")[col].rank(pct=True)
    tb = 100 * (q[sp > .9][target].median() - q[sp <= .1][target].median())
    fifth = pd.cut(sp, [0, .2, .4, .6, .8, 1.0], labels=["bottom", "4th", "middle", "2nd", "top"], include_lowest=True)
    beat = (100 * (q[target] > 0).groupby(fifth, observed=True).mean()).round().to_dict()
    d = [v[0] for v in by.values()]
    return dict(dubai=round(float(np.mean(d)), 3), right=int(sum(x > 0 for x in d)), years=len(d), within=round(float(np.mean([v[1] for v in by.values()])), 3),
                rule=round(float(np.mean([v[2] for v in by.values()])), 3), top_vs_bottom_tenth_pts=round(float(tb), 1), beat_by_fifth=beat,
                by_year={y: v[0] for y, v in by.items()}, cases=int(len(q)))
out = {"today (trained on the old outcome)": scorecard(Ho), "retrained on the clean outcome": scorecard(Hn),
       "retrained, model alone": scorecard(Hn, "pred")}
Hn.to_parquet("/home/claude/study/fwd_hist_clean_trained.parquet")
json.dump(out, open("/home/claude/study/fwd_clean_train.json", "w"), indent=1)
for k, v in out.items():
    print(f"{k:36s} Dubai {v['dubai']:+.3f} [{v['right']}/{v['years']}] inside areas {v['within']:+.3f} rule {v['rule']:+.3f} "
          f"top-bottom tenth {v['top_vs_bottom_tenth_pts']} pts  beat by fifth {v['beat_by_fifth']}")
    print("   ", v["by_year"])

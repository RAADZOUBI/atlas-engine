"""Outlook test (10 Dec 2026). Fixed before the run: Outlook = the mean of the within-area ranks of the Forward Score and
Alpha (yield against peers and the cheapness gap; the fair-value gap cannot be back-tested), Forward alone where Alpha is
missing. Kept if it beats Forward alone on the clean 1- and 3-year outcomes with a higher mean and on at least two thirds
of the dates where both exist. Weights 0.25 and 0.75 on Alpha are shown for reference only."""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
P = pd.read_parquet("/home/claude/study/proof_scores_panel.parquet")
g = P.groupby(["area_id", "as_of"])
P["F"], P["A"] = g.forward_score.rank(pct=True), g.alpha.rank(pct=True)
for w in (0.25, 0.5, 0.75):
    P[f"O{w}"] = np.where(P.A.notna(), (1 - w) * P.F + w * P.A, P.F)
P["O{w}"] = None
out = {}
for k in ("1c", "3c"):
    res = {}
    for d, gg in P.groupby("as_of"):
        q = gg.dropna(subset=["F", "A", f"out_{k}"])
        if len(q) < 15:
            continue
        ro = q.groupby("area_id")[f"out_{k}"].rank(pct=True)
        res[d] = {s: spearmanr(q[s], ro).statistic for s in ("F", "A", "O0.25", "O0.5", "O0.75")}
    R = pd.DataFrame(res).T
    out[k] = dict(dates=len(R), mean=R.mean().round(3).to_dict(),
                  outlook_beats_forward=f"{(R['O0.5'] > R['F']).sum()}/{len(R)}",
                  by_date=R.round(3).to_dict(orient="index"))
json.dump(out, open("/home/claude/study/outlook_test.json", "w"), indent=1, default=str)
for k, v in out.items():
    print(k, "dates", v["dates"], v["mean"], "Outlook(0.5) beats Forward:", v["outlook_beats_forward"])

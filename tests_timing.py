"""Timing test: the rule (Buy = Alpha 6+ and Pulse 5+; Wait = Pulse under 4 and falling) against the learned Timing
(Forward Score + stage path), on the same Creek, Business Bay and JVC projects at three past dates, each with only the
data known then. Outcome: the project's next-12-month price change minus its DLD area's median change (Dubai-wide)."""
import sys, json, pickle; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from atlas_engine import run, engine, rating, registry, forward as F
cfg, areas = run.load_cfg(".")
P = pd.read_parquet("data/cache/forward_panel.parquet")
Df = F.load(".", cfg)
rows = []
for T0 in map(pd.Timestamp, ["2024-05-20", "2024-11-20", "2025-05-20"]):
    T1 = T0 + pd.DateOffset(years=1)
    a, b = F.features_at(Df, T0), F.features_at(Df, T1)
    now = a.reset_index().rename(columns={"index": "pn"}); now["T"] = T0
    now["target"] = now.pn.map(b.ppsm) / now.ppsm - 1
    Q = pd.concat([P[P["T"] < T0], now], ignore_index=True)                     # the panel as it stood at T0, plus T0 itself
    Qp = F.prep(Q)
    now = Qp[Qp["T"] == T0].copy()
    M = F.fit(Qp[(Qp["T"] + pd.DateOffset(years=1) <= T0) & Qp.rel_t.notna()])
    now["pred"] = M["mid"].predict(now[F.FEATURES]); now["b"] = F.blend(now)
    pool = Qp[(Qp["T"] + pd.DateOffset(years=1) <= T0) & Qp.rel_t.notna()]
    now = now.join(F.analogs(pool, now)); now["s"] = F.score_v2(now); now["s_pct"] = now.s.rank(pct=True)
    now = F.path_now(now, F.path_tables(Q, T0))
    now["learned"] = F.timing_learned(now.s_pct, now.path_next)
    ctx = rating.ctx_at(".", cfg, T0)
    for aid in ["creek", "bb", "jvc"]:
        K = registry.load(".", aid)
        R = engine.score_area(".", aid, cfg, areas, T0, as_of=T0, keys=K, ctx=ctx)
        o = R["out"][R["out"].timing.isin(["Buy", "Hold", "Wait"])].drop_duplicates("dld_project_no")
        o = o.assign(pn=pd.to_numeric(o.dld_project_no, errors="coerce"))[["pn", "timing"]]
        o = o.merge(now[["pn", "learned", "rel_t", "s_pct"]], on="pn").dropna(subset=["rel_t"])
        o["area"], o["date"] = aid, str(T0.date())
        rows.append(o)
    print(T0.date(), flush=True)
X = pd.concat(rows)
X.to_csv("out/timing_test.csv", index=False)
def gap(df, col):
    g = df.groupby(col).rel_t.agg(["size", "median"])
    return g, (round(100 * (g.loc["Buy", "median"] - g.loc["Wait", "median"]), 1) if {"Buy", "Wait"} <= set(g.index) else None)
res = {}
for name, col in (("rule", "timing"), ("learned", "learned")):
    g, d = gap(X, col)
    res[name] = dict(groups={k: dict(projects=int(v["size"]), median_vs_area_pts=round(100 * v["median"], 1)) for k, v in g.iterrows()},
                     buy_minus_wait_pts=d,
                     by_date={dt: gap(x, col)[1] for dt, x in X.groupby("date")})
res["projects"] = int(len(X)); res["same_label_pct"] = round(100 * (X.timing == X.learned).mean(), 1)
json.dump(res, open("out/timing_test.json", "w"), indent=1)
print(json.dumps(res, indent=1))

"""Which parts of Market Atlas come before a project's next-12-month price change? Two start dates."""
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from atlas_engine import run, engine, rating, store, registry
cfg, areas = run.load_cfg(".")
out = {}
for T0 in [pd.Timestamp("2024-05-20"), pd.Timestamp("2025-05-20")]:
    T1 = T0 + pd.DateOffset(years=1)
    ctx = rating.ctx_at(".", cfg, T0)
    rows = []
    for aid in ["creek", "bb", "jvc"]:
        K = registry.load(".", aid)
        o = engine.score_area(".", aid, cfg, areas, T0, as_of=T0, keys=K, ctx=ctx)["out"]
        o = o[o.market_atlas.notna()].drop_duplicates("dld_project_no")
        t = store.load_tx(".", areas=areas[aid]["dld_areas"], columns=["grp", "ptype", "sub", "date", "pn", "price", "size"])
        t = t[(t.grp == "Sales") & (t.ptype == "Unit") & t["sub"].isin(["Flat", "Hotel Apartment"])].copy()
        t["ppsm"] = t.price / t["size"]; t = t[t.ppsm.between(2000, 150000)]
        med = lambda d: (lambda w: w[w["size"] >= 10]["median"])(t[(t.date > d - pd.Timedelta(days=182)) & (t.date <= d)].groupby("pn").ppsm.agg(["median", "size"]))
        m0, m1 = med(T0), med(T1)
        o["pn"] = pd.to_numeric(o.dld_project_no, errors="coerce"); o["chg"] = o.pn.map(m1) / o.pn.map(m0) - 1; o["area"] = aid
        rows.append(o)
    X = pd.concat(rows).dropna(subset=["chg"])
    corr = lambda c: round(X[[c, "chg"]].dropna().corr("spearman").iloc[0, 1], 3)
    out[str(T0.date())] = dict(projects=len(X), market_atlas=corr("market_atlas"), asset=corr("asset"), pulse=corr("pulse"),
                               alpha=corr("alpha"), gravity=corr("gravity"),
                               price_level=round(X[["_price", "chg"]].corr("spearman").iloc[0, 1], 3),
                               by_area={a: dict(n=len(g), market=round(g[["market_atlas", "chg"]].corr("spearman").iloc[0, 1], 3),
                                                asset=round(g[["asset", "chg"]].corr("spearman").iloc[0, 1], 3),
                                                pulse=round(g[["pulse", "chg"]].corr("spearman").iloc[0, 1], 3)) for a, g in X.groupby("area")})
json.dump(out, open("out/rating_parts_test.json", "w"), indent=1)
print(json.dumps(out, indent=1))

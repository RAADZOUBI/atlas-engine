"""Rating test: rate every project as of 20 May 2025 with only the data known then, then compare each rating step with
the project's price change over the next 12 months (median AED/sq m of its flat sales in the 6 months before each date,
10+ sales in both). Better ratings should come before better outcomes, step by step."""
import sys, json; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from atlas_engine import run, engine, rating, store, registry
cfg, areas = run.load_cfg(".")
T0, T1 = pd.Timestamp("2025-05-20"), pd.Timestamp("2026-05-20")
ctx = rating.ctx_at(".", cfg, T0)
rows = []
for aid in ["creek", "bb", "jvc"]:
    K = registry.load(".", aid)
    R = engine.score_area(".", aid, cfg, areas, T0, as_of=T0, keys=K, ctx=ctx)
    o = rating.rate(".", aid, cfg, areas, R)
    o = o[o.rating != ""].drop_duplicates("dld_project_no")
    t = store.load_tx(".", areas=areas[aid]["dld_areas"], columns=["grp", "ptype", "sub", "date", "pn", "price", "size"])
    t = t[(t.grp == "Sales") & (t.ptype == "Unit") & t["sub"].isin(["Flat", "Hotel Apartment"])].copy()
    t["ppsm"] = t.price / t["size"]; t = t[t.ppsm.between(2000, 150000)]
    def med(d):
        w = t[(t.date > d - pd.Timedelta(days=182)) & (t.date <= d)].groupby("pn").ppsm.agg(["median", "size"])
        return w[w["size"] >= 10]["median"]
    m0, m1 = med(T0), med(T1)
    o["pn"] = pd.to_numeric(o.dld_project_no, errors="coerce")
    o["change_12m"] = o.pn.map(m1) / o.pn.map(m0) - 1
    o["area"] = aid
    rows.append(o[["area", "pn", "name", "market_atlas", "market_atlas_conf_pct", "rating", "outlook", "risk", "change_12m"]])
X = pd.concat(rows).dropna(subset=["change_12m"])
X.to_csv("out/rating_test_2025.csv", index=False)
order = rating.ORDER
by = X.groupby("rating").change_12m.agg(["size", "median", "mean"]).reindex(order).dropna()
X["grp"] = np.select([X.rating.isin(["AAA", "AA", "A"]), X.rating.isin(["BBB", "BB"]), X.rating.isin(["B"])], ["A and above", "BBB-BB", "B"], "C")
by3 = X.groupby("grp").change_12m.agg(["size", "median", "mean"]).reindex(["A and above", "BBB-BB", "B", "C"])
res = {"projects": len(X), "by_rating": (by.round(3)).to_dict("index"), "grouped": by3.round(3).to_dict("index"),
       "rank_corr_market_atlas_vs_change": round(X[["market_atlas", "change_12m"]].corr("spearman").iloc[0, 1], 3),
       "by_area_rank_corr": {a: round(g[["market_atlas", "change_12m"]].corr("spearman").iloc[0, 1], 3) for a, g in X.groupby("area")},
       "outlook": X.groupby("outlook").change_12m.agg(["size", "median"]).round(3).to_dict("index")}
json.dump(res, open("out/rating_test_2025.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))

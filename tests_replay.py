"""Replay test: projects launched in 2024 to mid-2025 are added one quarter at a time as if new (no DLD sale yet),
scored by the engine from their parents, then checked against what their own first sales showed.

Areas: Business Bay, JVC, Al Khairan First (Creek). Peers = every project in the DLD area with flat sales.
Checks: (1) every launch gets a valid row, flagged new, with confidence under 40%;
        (2) price: the inherited AED/sq m vs the median of its first 6 months of sales (error, and vs a naive area median);
        (3) ranking: does a higher inherited Pulse come before faster first-year sales (share of units sold in 12 months)?
"""
import sys, copy, json
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from atlas_engine import engine, store, run

cfg, areas = run.load_cfg(".")
areas2 = copy.deepcopy(areas)
for a in areas2:
    areas2[a]["peers"] = "dld_area"
areas2["creek"]["name"] = "Al Khairan First (whole area)"
dc = cfg["data"]
proj = pd.read_csv("data/dld/projects.csv", dtype=str, low_memory=False).fillna("")
proj["pn"] = pd.to_numeric(proj.project_number, errors="coerce"); units = pd.to_numeric(proj.dropna(subset=["pn"]).drop_duplicates("pn").set_index("pn").no_of_units, errors="coerce")

def flats(area):
    t = store.load_tx(".", areas=area["dld_areas"])
    for c in ("grp", "proc", "ptype", "sub", "reg"):
        t[c] = t[c].astype(str)
    S = t[(t.grp == "Sales") & t.proc.isin(dc["sales_procedures"]) & (t.ptype == "Unit") & t["sub"].isin(dc["residential_sub_types"])].copy()
    S["ppsm"] = S.price / S["size"]
    S = S[S["size"].between(*dc["size_sqm"]) & (S.price >= dc["min_price_aed"]) & S.ppsm.between(*dc["ppsm_aed"])]
    return S[S.date <= pd.Timestamp(dc["complete_to"])].dropna(subset=["pn"])

rows = []
quarters = pd.period_range("2024Q1", "2025Q2", freq="Q")
L = {}
for aid in ["bb", "jvc", "creek"]:
    S = flats(areas2[aid])
    first = S.groupby("pn").date.min(); first_off = S[S.reg == "Off-Plan Properties"].groupby("pn").date.min()
    lp = first_off[(first_off <= first.reindex(first_off.index) + pd.Timedelta(days=1))]
    L[aid] = (S, lp)
for q in quarters:
    as_of = q.start_time - pd.Timedelta(days=1)
    ctx = engine.dubai_context(".", cfg, as_of)
    for aid in ["bb", "jvc", "creek"]:
        S, lp = L[aid]
        pns = lp[(lp >= q.start_time) & (lp <= q.end_time)].index.astype(int)
        if not len(pns):
            continue
        K = pd.DataFrame({"engine_key": [f"REPLAY-{p}" for p in pns], "area_id": aid, "kind": "pin", "model_id": [f"P{p}" for p in pns],
                          "name": "", "dld_project_no": [str(p) for p in pns], "dld_project_nos": [str(p) for p in pns],
                          "scope": "scored", "scope_note": "", "status": "active", "source": "add-project"})
        K["pn"] = pns.astype(float)
        R = engine.score_area(".", aid, cfg, areas2, as_of, as_of=as_of, keys=K, ctx=ctx)
        o = R["out"]
        for _, r in o.iterrows():
            pn = int(r.dld_project_no)
            own = S[S.pn == pn]
            f6 = own[own.date < lp[pn] + pd.Timedelta(days=182)]
            f12 = own[own.date < lp[pn] + pd.Timedelta(days=365)]
            area_recent = S[(S.reg == "Off-Plan Properties") & (S.date > as_of - pd.Timedelta(days=90)) & (S.date <= as_of)]
            rows.append(dict(area=aid, quarter=str(q), pn=pn, launch=lp[pn].date(), basis=r.basis, notes=r.notes[:60],
                             inherited_ppsm=r._price, asset=r.asset, pulse=r.pulse, act=r._act, market=r.market_atlas,
                             market_conf=r.market_atlas_conf_pct, asset_conf=r.asset_conf_pct, pulse_conf=r.pulse_conf_pct,
                             timing=r.timing, risk=r.risk, actual_ppsm_6m=f6.ppsm.median() if len(f6) >= 10 else np.nan,
                             n6=len(f6), sales_12m=len(f12), units=units.get(pn, np.nan),
                             naive_area_ppsm=area_recent.ppsm.median() if len(area_recent) >= 10 else np.nan))
    print(q, "scored so far:", len(rows), flush=True)

X = pd.DataFrame(rows)
X.to_csv("out/replay_new_projects.csv", index=False)
sc = X[X.basis.str.startswith("inherited")]
res = {"launches": len(X), "scored_from_parent": len(sc),
       "not_scored": X[~X.basis.str.startswith("inherited")].notes.value_counts().to_dict(),
       "max_conf_inherited": {c: float(sc[c].max()) for c in ["market_conf", "asset_conf", "pulse_conf"]},
       "parents": sc.basis.str.extract(r"inherited: ([A-Za-z ]+?) \(")[0].value_counts().to_dict()}
P = sc.dropna(subset=["actual_ppsm_6m"]).copy()
P["err"] = (P.inherited_ppsm / P.actual_ppsm_6m - 1).abs(); P["err_naive"] = (P.naive_area_ppsm / P.actual_ppsm_6m - 1).abs()
P["parent"] = P.basis.str.extract(r"inherited: ([A-Za-z ]+?) \(")[0]
res["price"] = {"projects_with_10_sales_in_6_months": len(P),
                "median_abs_error_inherited": round(P.err.median(), 3), "median_abs_error_naive_area": round(P.err_naive.median(), 3),
                "within_15pct_inherited": round((P.err <= 0.15).mean(), 3), "within_15pct_naive": round((P.err_naive <= 0.15).mean(), 3),
                "by_parent": P.groupby("parent").agg(n=("err", "size"), err=("err", "median"), err_naive=("err_naive", "median")).round(3).to_dict("index"),
                "rank_corr_price": round(P[["inherited_ppsm", "actual_ppsm_6m"]].corr("spearman").iloc[0, 1], 3),
                "rank_corr_naive": round(P[["naive_area_ppsm", "actual_ppsm_6m"]].corr("spearman").iloc[0, 1], 3)}
Q = sc[(sc.units > 0) & sc.act.notna()].copy(); Q["absorb12"] = Q.sales_12m / Q.units
res["pulse"] = {"projects": len(Q), "rank_corr_inherited_pulse_vs_first_year_absorption": round(Q[["act", "absorb12"]].corr("spearman").iloc[0, 1], 3),
                "by_parent_level": Q.assign(parent=Q.basis.str.extract(r"inherited: ([A-Za-z ]+?) \(")[0]).groupby("parent").apply(
                    lambda g: round(g[["act", "absorb12"]].corr("spearman").iloc[0, 1], 3) if len(g) >= 8 else None).to_dict()}
json.dump(res, open("out/replay_new_projects.json", "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))

"""Forward Score: the expected 12-month price change of a project, from a model trained on Dubai's own sales history.

Panel   every Dubai project at every quarter-end 2012–2025 with 10+ flat sales in the 6 months before (its price level).
Target  median AED/sq m of its flat sales in the 6 months before T+12 months vs the 6 months before T (10+ sales each).
Inputs  only data known at T: price vs its area and Dubai, its own and its area's momentum, sales pace, off-plan share,
        stage (years since launch / handover), sell-through, developer record, the area's pipeline, mortgages, unit mix,
        the area's rent yield (previous full year, Ejari).
Model   gradient-boosted trees (LightGBM): a median model plus 20th and 80th percentile models for the band.
Test    walk-forward: for each year 2015–2025, train only on samples whose 12 months had ended before that year began,
        predict the year, compare with simple rules. Reasons = the model's own contributions per input.
"""
import json, os
import numpy as np
import pandas as pd
from . import store

FEATURES = ["log_ppsm", "rel_area", "rel_dubai", "mom_12m", "mom_6m", "area_mom_12m", "dubai_mom_12m", "n_90", "n_365",
            "activity", "area_activity", "offplan_share", "yrs_since_launch", "handed_over", "yrs_since_handover", "sell_through",
            "units", "dev_done", "dev_rel_price", "area_pipeline", "mortgage_share", "median_size", "studio_share", "area_yield",
            "area_renew_share", "area_n_projects"]
LABELS = {"log_ppsm": "price level", "rel_area": "price vs its area", "rel_dubai": "price vs Dubai", "mom_12m": "its last 12 months",
          "mom_6m": "its last 6 months", "area_mom_12m": "its area's last 12 months", "dubai_mom_12m": "Dubai's last 12 months",
          "n_90": "sales in the last 90 days", "n_365": "sales in the last year", "activity": "its sales pace", "area_activity": "its area's sales pace",
          "offplan_share": "off-plan share of its sales", "yrs_since_launch": "years since launch", "handed_over": "handed over",
          "yrs_since_handover": "years since handover", "sell_through": "share of units sold", "units": "project size (units)",
          "dev_done": "developer's handed-over projects", "dev_rel_price": "developer's price vs areas", "area_pipeline": "area's launches in 3 years",
          "mortgage_share": "mortgage share", "median_size": "unit size", "studio_share": "studio share", "area_yield": "area rent yield",
          "area_renew_share": "area lease renewals", "area_n_projects": "projects selling in its area"}

def project_names(B):
    """English names: the engine's own key names where keyed, else the project's most used DLD building name (English),
    else DLD's project name (Arabic)"""
    p = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False, usecols=["project_number", "project_name"]).fillna("")
    p["pn"] = pd.to_numeric(p.project_number, errors="coerce")
    names = dict(zip(p.dropna(subset=["pn"]).pn, p.dropna(subset=["pn"]).project_name.str.strip()))
    t = store.load_tx(B, columns=["grp", "pn", "bname"])
    t = t[(t.grp.astype(str) == "Sales") & t.pn.notna() & t.bname.fillna("").str.strip().ne("")]
    names.update(t.groupby("pn").bname.agg(lambda v: v.str.strip().mode().iat[0]).str.title().to_dict())
    k = pd.read_csv(f"{B}/registry/keys.csv", dtype=str).fillna("") if os.path.exists(f"{B}/registry/keys.csv") else None
    if k is not None and "dld_project_no" in k:
        k = k[k.dld_project_no.str.match(r"^\d+$")]
        names.update(k.groupby(k.dld_project_no.astype(float))["name"].agg(lambda v: v.mode().iat[0]).to_dict())
    return names

def load(B, cfg):
    dc = cfg["data"]
    t = store.load_tx(B, columns=["grp", "proc", "ptype", "sub", "reg", "area", "pn", "date", "price", "size", "rooms"])
    for c in ("grp", "proc", "ptype", "sub", "reg", "area", "rooms"):
        t[c] = t[c].astype(str)
    t = t[t.date <= pd.Timestamp(dc["complete_to"])]
    S = t[(t.grp == "Sales") & t.proc.isin(dc["sales_procedures"]) & (t.ptype == "Unit") & t["sub"].isin(dc["residential_sub_types"])].copy()
    S = S.dropna(subset=["pn", "date", "size", "price"]); S["ppsm"] = S.price / S["size"]
    S = S[S["size"].between(*dc["size_sqm"]) & (S.price >= dc["min_price_aed"]) & S.ppsm.between(*dc["ppsm_aed"])]
    S["area_l"] = S.area.str.strip().str.lower()
    M = t[(t.grp == "Mortgages")].dropna(subset=["pn"])[["pn", "date"]]
    SA = t[(t.grp == "Sales")].dropna(subset=["pn"])[["pn", "date"]]
    tr = t[t.grp == "Sales"].dropna(subset=["pn"])
    launch = tr[tr.reg == "Off-Plan Properties"].groupby("pn").date.min()
    handover = tr[(tr.reg == "Existing Properties") & tr.ptype.isin(["Unit", "Villa"])].groupby("pn").date.min()
    p = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False).fillna("")
    p["pn"] = pd.to_numeric(p.project_number, errors="coerce"); p = p.dropna(subset=["pn"]).drop_duplicates("pn").set_index("pn")
    dev = p.developer_number.replace("", np.nan); units = pd.to_numeric(p.no_of_units, errors="coerce")
    rent = pd.read_csv(f"{B}/data/dubai/rent_area_year.csv"); rent["area_l"] = rent.area.str.strip().str.lower()
    return dict(S=S, M=M, SA=SA, launch=launch, handover=handover, dev=dev, units=units, rent=rent)

MIN_N6 = 10       # flat sales in the last 6 months for a project to be read (engine.yaml forward.min_sales_6m)

def features_at(D, T):
    S = D["S"]
    w6 = S[(S.date > T - pd.Timedelta(days=182)) & (S.date <= T)]
    w12 = S[(S.date > T - pd.Timedelta(days=365)) & (S.date <= T)]
    prev6 = S[(S.date > T - pd.Timedelta(days=547)) & (S.date <= T - pd.Timedelta(days=365))]
    prev6b = S[(S.date > T - pd.Timedelta(days=365)) & (S.date <= T - pd.Timedelta(days=182))]
    g = w6.groupby("pn").agg(ppsm=("ppsm", "median"), n6=("ppsm", "size"), area_l=("area_l", lambda v: v.mode().iat[0]),
                             median_size=("size", "median"), studio_share=("rooms", lambda v: (v == "Studio").mean()),
                             offplan_share=("reg", lambda v: (v == "Off-Plan Properties").mean()))
    g = g[g.n6 >= MIN_N6].copy()
    if g.empty:
        return g
    area_med = w6.groupby("area_l").ppsm.median(); dubai_med = w6.ppsm.median()
    g["log_ppsm"] = np.log(g.ppsm)
    g["rel_area"] = g.ppsm / g.area_l.map(area_med); g["rel_dubai"] = g.ppsm / dubai_med
    p_prev = prev6.groupby("pn").ppsm.agg(["median", "size"]); p_prev = p_prev[p_prev["size"] >= 5]["median"]
    p_b = prev6b.groupby("pn").ppsm.agg(["median", "size"]); p_b = p_b[p_b["size"] >= 5]["median"]
    g["mom_12m"] = g.ppsm / g.index.map(p_prev) - 1
    g["mom_6m"] = g.ppsm / g.index.map(p_b) - 1
    a_prev = prev6.groupby("area_l").ppsm.median()
    g["area_mom_12m"] = g.area_l.map(area_med) / g.area_l.map(a_prev) - 1
    g["dubai_mom_12m"] = dubai_med / prev6.ppsm.median() - 1
    n90 = S[(S.date > T - pd.Timedelta(days=90)) & (S.date <= T)].groupby("pn").size()
    n365 = w12.groupby("pn").size()
    g["n_90"] = g.index.map(n90).fillna(0); g["n_365"] = g.index.map(n365).fillna(0)
    g["activity"] = (g.n_90 + 1) / (g.n_365 / 4 + 1)
    a90 = S[(S.date > T - pd.Timedelta(days=90)) & (S.date <= T)].groupby("area_l").size(); a365 = w12.groupby("area_l").size()
    g["area_activity"] = (g.area_l.map(a90).fillna(0) + 1) / (g.area_l.map(a365).fillna(0) / 4 + 1)
    la, ho = D["launch"].reindex(g.index), D["handover"].reindex(g.index)
    la = la.where(la <= T); ho = ho.where(ho <= T)
    g["yrs_since_launch"] = (T - la).dt.days / 365.25
    g["handed_over"] = ho.notna().astype(float)
    g["yrs_since_handover"] = (T - ho).dt.days / 365.25
    off_cum = S[(S.date <= T) & (S.reg == "Off-Plan Properties")].groupby("pn").size()
    u = D["units"].reindex(g.index)
    g["units"] = u.values
    g["sell_through"] = (g.index.map(off_cum).fillna(0) / u).where(u > 0).clip(upper=1.5).values
    dv = D["dev"].reindex(g.index)
    ho_all = D["handover"][D["handover"] <= T]
    done = ho_all.index.to_series().map(D["dev"]).value_counts()
    g["dev_done"] = dv.map(done).fillna(0).values
    rel = g.rel_area.groupby(dv.values).median()
    g["dev_rel_price"] = dv.map(rel).values
    lau = D["launch"][(D["launch"] <= T) & (D["launch"] > T - pd.Timedelta(days=3 * 365))]
    lau_area = S[S.pn.isin(lau.index)].groupby("pn").area_l.agg(lambda v: v.mode().iat[0]).value_counts()
    g["area_pipeline"] = g.area_l.map(lau_area).fillna(0)
    g["area_n_projects"] = g.area_l.map(w6.groupby("area_l").pn.nunique())
    m24 = D["M"][(D["M"].date > T - pd.Timedelta(days=730)) & (D["M"].date <= T)].groupby("pn").size()
    s24 = D["SA"][(D["SA"].date > T - pd.Timedelta(days=730)) & (D["SA"].date <= T)].groupby("pn").size()
    g["mortgage_share"] = (g.index.map(m24).fillna(0) / g.index.map(s24)).where(g.index.map(s24) >= 10)
    r = D["rent"][D["rent"].year == T.year - 1].set_index("area_l")
    rpsm = (r.rent_sum / r.area_sum).where(r.n_rent >= 20)
    g["area_yield"] = g.area_l.map(rpsm) / g.area_l.map(area_med)
    g["area_renew_share"] = g.area_l.map((r.renew / (r.new + r.renew)).where((r.new + r.renew) >= 50))
    g["T"] = T
    return g

def panel(B, cfg, start="2011-03-31", end=None):
    D = load(B, cfg)
    end = pd.Timestamp(end or cfg["data"]["complete_to"])
    Ts = list(pd.date_range(start, end, freq="QE")) + ([end] if end not in pd.date_range(start, end, freq="QE") else [])
    rows = [features_at(D, T) for T in Ts]
    P = pd.concat([r for r in rows if len(r)]).reset_index().rename(columns={"index": "pn"})
    # target: the same price measure 12 months later
    fut = {T: P[P["T"] == T].set_index("pn").ppsm for T in P["T"].unique()}
    tgt = []
    for T, g in P.groupby("T"):
        T1 = T + pd.DateOffset(years=1)
        f = fut.get(T1)
        if f is None:
            # T+12m is not a quarter-end in the panel (the last date); compute it directly
            later = features_at(D, T1) if T1 <= end else None
            f = later.ppsm if later is not None and len(later) else None
        tgt.append(pd.Series(g.pn.map(f).values / g.ppsm.values - 1 if f is not None else np.nan, index=g.index))
    P["target"] = pd.concat(tgt).reindex(P.index)
    return P, D

def train(X, y, q=None, seed=1):
    import lightgbm as lgb
    params = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1)
    if q is not None:
        params.update(objective="quantile", alpha=q)
    else:
        params.update(objective="huber", alpha=0.15)
    m = lgb.LGBMRegressor(**params)
    m.fit(X, y)
    return m

def walk_forward(P, years=range(2015, 2026)):
    P = P.dropna(subset=["target"]).copy()
    P["target_c"] = P.target.clip(-0.5, 0.8)
    res, preds = [], []
    for Y in years:
        test = P[P["T"].dt.year == Y]
        train_ = P[P["T"] + pd.DateOffset(years=1) < pd.Timestamp(f"{Y}-01-01")]
        if len(test) < 50 or len(train_) < 500:
            continue
        m = train(train_[FEATURES], train_.target_c)
        pr = m.predict(test[FEATURES])
        t = test.assign(pred=pr)
        # simple rules to beat
        t["b_area"] = t.area_mom_12m.fillna(t.dubai_mom_12m)
        t["b_own"] = t.mom_12m.fillna(t.area_mom_12m).fillna(t.dubai_mom_12m)
        t["b_dubai"] = t.dubai_mom_12m
        t["b_zero"] = 0.0
        def sp(a):
            return t.groupby("T").apply(lambda g: g[[a, "target"]].corr("spearman").iloc[0, 1] if len(g) >= 20 else np.nan).mean()
        mae = lambda a: (t[a] - t.target_c).abs().median()
        top = t.groupby("T").apply(lambda g: g[g.pred >= g.pred.quantile(0.8)].target.median() - g[g.pred <= g.pred.quantile(0.2)].target.median()).mean()
        res.append(dict(year=Y, samples=len(t), projects=t.pn.nunique(), train=len(train_),
                        rank_model=round(sp("pred"), 3), rank_area=round(sp("b_area"), 3), rank_own=round(sp("b_own"), 3),
                        mae_model=round(mae("pred"), 4), mae_area=round(mae("b_area"), 4), mae_own=round(mae("b_own"), 4),
                        mae_dubai=round(mae("b_dubai"), 4), mae_zero=round(mae("b_zero"), 4),
                        top_minus_bottom_fifth=round(top, 4), actual_median=round(t.target.median(), 4)))
        preds.append(t[["pn", "T", "area_l", "target", "pred", "b_area", "b_own"]])
    return pd.DataFrame(res), pd.concat(preds)


# ------------------------------------------------------------------ chosen set-up (see out/forward_walkforward.json)
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=120, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=5.0, random_state=1, verbose=-1)

def prep(P):
    P = P.copy()
    P["target_c"] = P.target.clip(-0.5, 0.8)
    P["area_t"] = P.groupby(["T", "area_l"]).target_c.transform("median")
    P["n_area"] = P.groupby(["T", "area_l"]).target_c.transform("size")
    # the market's own move is not predictable from these inputs (tested); the model predicts the project vs its area
    P["rel_t"] = np.where(P.n_area >= 3, P.target_c - P.area_t, np.nan)
    return P

def fit(tr):
    import lightgbm as lgb
    tr = tr[tr.rel_t.notna()]
    return {"mid": lgb.LGBMRegressor(**PARAMS, objective="huber", alpha=0.15).fit(tr[FEATURES], tr.rel_t),
            "lo": lgb.LGBMRegressor(**PARAMS, objective="quantile", alpha=0.2).fit(tr[FEATURES], tr.rel_t),
            "hi": lgb.LGBMRegressor(**PARAMS, objective="quantile", alpha=0.8).fit(tr[FEATURES], tr.rel_t)}

def evaluate(P, years=range(2015, 2026)):
    P = prep(P)
    rows, allp = [], []
    for Y in years:
        te = P[(P["T"].dt.year == Y) & P.rel_t.notna()]
        tr = P[P["T"] + pd.DateOffset(years=1) < pd.Timestamp(f"{Y}-01-01")]
        M = fit(tr)
        te = te.assign(pred=M["mid"].predict(te[FEATURES]), lo=M["lo"].predict(te[FEATURES]), hi=M["hi"].predict(te[FEATURES]))
        te["lo"], te["hi"] = np.minimum(te.lo, te.pred), np.maximum(te.hi, te.pred)
        sp = lambda g, a: g[[a, "rel_t"]].corr("spearman").iloc[0, 1]
        within = lambda a: te.groupby(["T", "area_l"]).apply(lambda g: sp(g, a) if len(g) >= 8 else np.nan).mean()
        te["rule"] = -te.rel_area
        spread = te.groupby("T").apply(lambda g: g[g.pred >= g.pred.quantile(.8)].rel_t.median() - g[g.pred <= g.pred.quantile(.2)].rel_t.median()).mean()
        rows.append(dict(year=Y, samples=len(te), rank_dubai=round(te.groupby("T").apply(lambda g: sp(g, "pred")).mean(), 3),
                         rank_within_area=round(within("pred"), 3), rule_within_area=round(within("rule"), 3),
                         top_minus_bottom_fifth_pts=round(100 * spread, 1),
                         band_holds=round(((te.rel_t >= te.lo) & (te.rel_t <= te.hi)).mean(), 3)))
        allp.append(te[["pn", "T", "area_l", "rel_t", "pred", "lo", "hi"]])
    return pd.DataFrame(rows), pd.concat(allp)

def predict_now(P, at):
    """train on every sample whose 12 months have ended, predict every project at the as-of date"""
    P = prep(P)
    M = fit(P[P["T"] + pd.DateOffset(years=1) <= at])
    now = P[P["T"] == at].copy()
    X = now[FEATURES]
    now["pred"], now["lo"], now["hi"] = M["mid"].predict(X), M["lo"].predict(X), M["hi"].predict(X)
    now["lo"], now["hi"] = np.minimum(now.lo, now.pred), np.maximum(now.hi, now.pred)
    full = M["mid"].predict(X, pred_contrib=True)
    contrib = full[:, :-1]
    for i, f in enumerate(FEATURES):          # each input's own push on the model's figure (kept for "why this score")
        now[f"c_{f}"] = contrib[:, i]
    now["c_bias"] = full[:, -1]
    reasons = []
    for row in contrib:
        top = np.argsort(-np.abs(row))[:3]
        reasons.append("; ".join(f"{LABELS[FEATURES[i]]} ({'+' if row[i] > 0 else '−'}{abs(100 * row[i]):.1f} pts)" for i in top))
    now["reasons"] = reasons
    now["rank_dubai"] = 10 * (now.pred.rank(pct=True) - 0.5 / len(now))
    return now, M


# ------------------------------------------------------------------ Forward Score = model + simple rule, calibrated on history
W_MODEL = 0.5   # defaults only: the live values come from engine.yaml `forward:` (configure)

def blend(df):
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    zp = df.groupby("T").pred.transform(z); zr = df.groupby("T").rel_area.transform(lambda s: z(-np.log(s)))
    return W_MODEL * zp + (1 - W_MODEL) * zr

def calibrate(P, years=range(2015, 2026)):
    """walk-forward: blended score per test sample -> decile within its quarter -> what actually happened vs its area"""
    P = prep(P); rows = []
    for Y in years:
        te = P[(P["T"].dt.year == Y) & P.rel_t.notna()].copy()
        tr = P[P["T"] + pd.DateOffset(years=1) < pd.Timestamp(f"{Y}-01-01")]
        te["pred"] = fit(tr)["mid"].predict(te[FEATURES]); te["b"] = blend(te)
        te["decile"] = te.groupby("T").b.transform(lambda s: np.ceil(10 * s.rank(pct=True)).clip(1, 10))
        rows.append(te[["pn", "T", "area_l", "rel_t", "b", "decile"]])
    H = pd.concat(rows)
    cal = H.groupby("decile").rel_t.agg(median="median", lo=lambda v: v.quantile(0.2), hi=lambda v: v.quantile(0.8), n="size")
    sp = lambda g: g[["b", "rel_t"]].corr("spearman").iloc[0, 1]
    by_year = H.groupby(H["T"].dt.year).apply(lambda g: g.groupby("T").apply(sp).mean())
    within = H.groupby(H["T"].dt.year).apply(lambda g: g.groupby(["T", "area_l"]).apply(lambda x: sp(x) if len(x) >= 8 else np.nan).mean())
    return cal, dict(rank_dubai_by_year=by_year.round(3).to_dict(), rank_within_area_by_year=within.round(3).to_dict(),
                     mean_rank_dubai=round(by_year.mean(), 3), mean_rank_within_area=round(within.mean(), 3),
                     years_positive=int((by_year > 0).sum()), years=len(by_year),
                     top_minus_bottom_decile_pts=round(100 * (cal["median"].iloc[-1] - cal["median"].iloc[0]), 1))

def score_now(P, at):
    cal, test = calibrate(P)
    now, M = predict_now(P, at)
    now["b"] = blend(now)
    now["decile"] = np.ceil(10 * now.b.rank(pct=True)).clip(1, 10)
    now["forward_score"] = (10 * (now.b.rank(pct=True) - 0.5 / len(now))).round(1)
    c = cal.reindex(now.decile.values)
    now["forward_vs_area_pct"] = (100 * c["median"].values).round(1)
    now["forward_low_pct"], now["forward_high_pct"] = (100 * c["lo"].values).round(1), (100 * c["hi"].values).round(1)
    now["forward_conf_pct"] = (100 * 0.6 * now.n6 / (now.n6 + 20)).round(0)   # 0.6: the 20–80 band held about 60% of the time in testing
    now["area_trend_12m_pct"] = (100 * now.area_mom_12m).round(1)
    cheap = now.rel_area - 1
    now["forward_reasons"] = [f"{'cheaper' if v < 0 else 'dearer'} than its area by {abs(100 * v):.0f}%; " + r for v, r in zip(cheap, now.reasons)]
    return now, cal, test


# ------------------------------------------------------------------ v2: look-alike projects + a band for each project
# Look-alikes: the 20 other projects that looked most like this one (stage, price vs area, momentum, sales pace, mix,
# sell-through, developer record) at any earlier quarter whose 12 months are over; what they did next vs their area.
# Tested 2015–2025: alone they rank 0.19 (positive every year); added at half weight they lift the worst years
# (2017 0.08 -> 0.14, 2018 0.02 -> 0.08) and the Dubai-wide mean (0.249 -> 0.260), within an area unchanged.
ANALOG_F = ["yrs_since_launch", "handed_over", "yrs_since_handover", "rel_area", "mom_12m", "mom_6m", "area_mom_12m", "offplan_share",
            "sell_through", "activity", "median_size", "studio_share", "units", "dev_done", "mortgage_share", "n_365"]
W_ANALOG, K_ANALOG = 0.5, 20

def _amat(q, ref):
    X, R = q[ANALOG_F].astype(float).copy(), ref[ANALOG_F].astype(float).copy()
    X["rel_area"], R["rel_area"] = np.log(X.rel_area), np.log(R.rel_area)
    for c in ("units", "n_365", "median_size"):
        X[c], R[c] = np.log1p(X[c]), np.log1p(R[c])
    med = R.median(); iqr = (R.quantile(.75) - R.quantile(.25)).replace(0, 1)
    f = lambda M: ((M.fillna(med) - med) / iqr).clip(-4, 4).values
    return f(X), f(R)

def analogs(pool, q, names=None, k=None, show=5):
    from sklearn.neighbors import NearestNeighbors
    k = k or K_ANALOG
    pool = pool[pool.rel_t.notna()]
    Xq, Xp = _amat(q, pool)
    _, ix = NearestNeighbors(n_neighbors=min(150, len(pool))).fit(Xp).kneighbors(Xq)
    ppn, prt, pT = pool.pn.values, pool.rel_t.values, pool["T"].dt.year.values
    out = []
    for qi, row in enumerate(ix):
        seen, vals, lst = set(), [], []
        for j in row:
            p = ppn[j]
            if p == q.pn.values[qi] or p in seen:
                continue
            seen.add(p); vals.append(prt[j])
            if names is not None and len(lst) < show:
                lst.append(f"{names.get(p, 'project ' + str(int(p)))} ({pT[j]}): {'+' if prt[j] >= 0 else '−'}{abs(100 * prt[j]):.0f} pts")
            if len(vals) == k:
                break
        v = np.array(vals)
        out.append(dict(an_median=np.median(v), an_q25=np.quantile(v, .25), an_q75=np.quantile(v, .75), an_n=len(v),
                        an_beat=(v > 0).mean(), an_list="; ".join(lst)))
    return pd.DataFrame(out, index=q.index)

def _z(s):
    return (s - s.mean()) / (s.std() + 1e-9)

def score_v2(df):
    return df.groupby("T").b.transform(_z) + W_ANALOG * df.groupby("T").an_median.transform(_z)

def history(P, years=range(2015, 2026)):
    """walk-forward record: for each year, a model trained only on earlier years scores that year's projects"""
    P = prep(P); out = []
    for Y in years:
        te = P[(P["T"].dt.year == Y) & P.rel_t.notna()].copy()
        tr = P[(P["T"] + pd.DateOffset(years=1) < pd.Timestamp(f"{Y}-01-01")) & P.rel_t.notna()]
        M = fit(tr); X = te[FEATURES]
        te["pred"], te["lo_q"], te["hi_q"] = M["mid"].predict(X), M["lo"].predict(X), M["hi"].predict(X)
        te["b"] = blend(te); te = te.join(analogs(tr, te)); te["s"] = score_v2(te)
        out.append(te)
    H = pd.concat(out)
    H["s_pct"] = H.groupby("T").s.rank(pct=True)
    H["down"] = (H.pred - np.minimum(H.lo_q, H.pred)).clip(lower=0.005); H["up"] = (np.maximum(H.hi_q, H.pred) - H.pred).clip(lower=0.005)
    return H

CENTER_BINS = 20
BAND_TARGET, TIMING_BUY_TOP, TIMING_WAIT_BOTTOM = 0.60, 0.30, 0.30
BAND_POW = 0.5   # band = scale x sqrt(the model's own 20–80 spread): tested 2017–2025, narrow and wide bands both held ~57–59%
                 # (straight scaling: narrow 48%, wide 63%; a separate band model: 53% / 59%)

def center_curve(H):
    """expected change vs area by score percentile (20 bins, read between bin middles)"""
    b = np.minimum((H.s_pct * CENTER_BINS).astype(int), CENTER_BINS - 1)
    c = H.groupby(b).rel_t.median().reindex(range(CENTER_BINS)).interpolate().bfill().ffill()
    return ((np.arange(CENTER_BINS) + .5) / CENTER_BINS, c.rolling(3, center=True, min_periods=1).median().values)

def band_scale(H, curve, target=None):
    target = target or BAND_TARGET
    """how far to stretch each project's own model band so that 60% of outcomes landed inside it"""
    ctr = np.interp(H.s_pct, *curve)
    best = None
    for a in np.arange(0.05, 6.0, 0.01):
        cov = ((H.rel_t >= ctr - a * H.down ** BAND_POW) & (H.rel_t <= ctr + a * H.up ** BAND_POW)).mean()
        if best is None or abs(cov - target) < abs(best[1] - target):
            best = (round(a, 2), cov)
    return best[0]

def test_v2(H, years=range(2017, 2026)):
    """honest per-year check: curve and band scale fitted on earlier years only"""
    sp = lambda g, a: g[[a, "rel_t"]].corr("spearman").iloc[0, 1]
    rows = []
    for Y in years:
        past, te = H[H["T"].dt.year < Y], H[H["T"].dt.year == Y].copy()
        cur = center_curve(past); a = band_scale(past, cur)
        te["ctr"] = np.interp(te.s_pct, *cur); te["lo"], te["hi"] = te.ctr - a * te.down ** BAND_POW, te.ctr + a * te.up ** BAND_POW
        inside = (te.rel_t >= te.lo) & (te.rel_t <= te.hi); w = te.hi - te.lo
        narrow = w <= w.median()
        rows.append(dict(year=Y, rank_dubai=round(te.groupby("T").apply(lambda g: sp(g, "s")).mean(), 3),
                         rank_within_area=round(te.groupby(["T", "area_l"]).apply(lambda g: sp(g, "s") if len(g) >= 8 else np.nan).mean(), 3),
                         band_holds=round(inside.mean(), 3), band_holds_narrow=round(inside[narrow].mean(), 3), band_holds_wide=round(inside[~narrow].mean(), 3),
                         miss_narrow_pts=round(100 * (te.rel_t - te.ctr)[narrow].abs().median(), 1), miss_wide_pts=round(100 * (te.rel_t - te.ctr)[~narrow].abs().median(), 1),
                         median_width_pts=round(100 * w.median(), 1)))
    return pd.DataFrame(rows)

def score_now_v2(P, at, names=None, B="."):
    from . import learn
    configure(B)                 # settings from engine.yaml `forward:` (the learning loop promotes there)
    H = history(P)
    T2 = test_v2(H)
    cur = center_curve(H); a = band_scale(H, cur)
    Pp = prep(P)
    now, M = predict_now(P, at)
    now["b"] = blend(now)
    pool = Pp[(Pp["T"] + pd.DateOffset(years=1) <= at) & Pp.rel_t.notna()]
    now = now.join(analogs(pool, now, names=names))
    now["s"] = score_v2(now); now["s_pct"] = now.s.rank(pct=True)
    now["forward_score"] = (10 * (now.s_pct - 0.5 / len(now))).round(1)
    # the score's parts, which add up to s exactly (one date): the model, the cheaper-than-its-area rule, the look-alikes,
    # and the small centring of the blend; in standard deviations across Dubai's projects
    sb, mb = now.b.std() + 1e-9, now.b.mean()
    now["part_model"] = W_MODEL * _z(now.pred) / sb
    now["part_cheap"] = (1 - W_MODEL) * _z(-np.log(now.rel_area)) / sb
    now["part_centre"] = -mb / sb
    now["part_lookalike"] = W_ANALOG * _z(now.an_median)
    ctr = np.interp(now.s_pct, *cur)
    down = (now.pred - np.minimum(now.lo, now.pred)).clip(lower=0.005); up = (np.maximum(now.hi, now.pred) - now.pred).clip(lower=0.005)
    now["forward_vs_area_pct"] = (100 * ctr).round(1)
    now["forward_low_pct"], now["forward_high_pct"] = (100 * (ctr - a * down ** BAND_POW)).round(1), (100 * (ctr + a * up ** BAND_POW)).round(1)
    held = T2.band_holds.mean()
    now["forward_conf_pct"] = (100 * held * now.n6 / (now.n6 + 20)).round(0)
    now["area_trend_12m_pct"] = (100 * now.area_mom_12m).round(1)
    now["lookalike_vs_area_pct"] = (100 * now.an_median).round(1)
    now["lookalike_beat_area_pct"] = (100 * now.an_beat).round(0)
    now["lookalike_projects"] = now.an_list
    now = path_now(now, path_tables(P, at))
    now["path_stage"] = now.path_stage
    now["path_next_12m_pct"] = (100 * now.path_next).round(1)
    now["path_vs_usual_pts"] = (100 * now.path_vs_usual).round(1)
    now["timing_learned"] = timing_learned(now.s_pct, now.path_next)
    cheap = now.rel_area - 1
    now["forward_reasons"] = [f"{'cheaper' if v < 0 else 'dearer'} than its area by {abs(100 * v):.0f}%; " + r +
                              f"; look-alike projects {'+' if m >= 0 else '−'}{abs(100 * m):.0f} pts vs their areas"
                              for v, r, m in zip(cheap, now.reasons, now.an_median)]
    sp = lambda g, c: g[[c, "rel_t"]].corr("spearman").iloc[0, 1]
    test = dict(version="forward v2 (model + cheaper-than-area rule + look-alikes)",
                by_year=T2.to_dict("records"), mean_rank_dubai=round(T2.rank_dubai.mean(), 3),
                mean_rank_within_area=round(T2.rank_within_area.mean(), 3), years_positive=int((T2.rank_dubai > 0).sum()), years=len(T2),
                band_holds=round(held, 3), band_scale=a,
                full_history_rank_dubai=round(H.groupby("T").apply(lambda g: sp(g, "s")).groupby(lambda t: t.year).mean().mean(), 3),
                top_minus_bottom_tenth_pts=round(100 * (H[H.s_pct > .9].rel_t.median() - H[H.s_pct <= .1].rel_t.median()), 1))
    return now, dict(curve=[list(map(float, cur[0])), list(map(float, cur[1]))], band_scale=a), test


# ------------------------------------------------------------------ price path by stage (v2)
# The usual path: what projects at the same stage (launch year 1 ... handed over 8+ years) and price position in their area
# (below / near / above, thirds within Dubai at each date) did over the next 12 months vs their area, from every earlier
# quarter whose 12 months are over. Tested 2017–2025: alone it ranks 0.16 (positive 8 of 9 years). A project already
# ahead of the usual path since launch tends to lag next (rank −0.17): shown, not scored.
# Learned Timing: Buy = top 30% Forward Score and its stage path is not negative; Wait = bottom 30% and its path is not
# positive; else Hold. Tested 2017–2025: Buy beat Wait by 5.1 pts vs area a year on average, every year positive.
STAGE_ORDER = ["off-plan, year 1", "off-plan, year 2", "off-plan, year 3", "off-plan, 3+ years", "handed over, year 1",
               "handed over, years 2-3", "handed over, years 4-7", "handed over, 8+ years"]

def stage(df):
    ho = df.handed_over.fillna(0) > 0
    yl, yh = df.yrs_since_launch, df.yrs_since_handover
    s = np.select([~ho & (yl < 1), ~ho & (yl < 2), ~ho & (yl < 3), ~ho, ho & (yh < 1), ho & (yh < 3), ho & (yh < 7), ho], STAGE_ORDER, "")
    return pd.Series(s, index=df.index)

def price_pos(df):
    return df.groupby("T").rel_area.transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=["below area", "near area", "above area"]).astype(str))

def path_tables(P, at):
    P = prep(P).reset_index(drop=True)
    P = P[P["T"] <= at].copy()
    P["stage"], P["price_pos"] = stage(P), price_pos(P)
    first = P.sort_values("T").groupby("pn").rel_area.transform("first")
    P["since_first"] = np.log(P.rel_area / first)
    done = P[(P["T"] + pd.DateOffset(years=1) <= at) & P.rel_t.notna()]
    cell = done.groupby(["stage", "price_pos"]).rel_t.agg(["median", "size"])
    usual = done.groupby("stage").since_first.median()
    return dict(cell=cell, usual=usual, rows=P)

def path_now(now, tabs):
    R = tabs["rows"].set_index(["pn", "T"])
    key = list(zip(now.pn, now["T"]))
    now = now.copy()
    now["path_stage"] = stage(now)
    now["price_pos"] = [R.price_pos.get(k, "") for k in key]
    sf = np.array([R.since_first.get(k, np.nan) for k in key])
    c = tabs["cell"]
    now["path_next"] = [c["median"].get((a, b), np.nan) if c["size"].get((a, b), 0) >= 30 else np.nan for a, b in zip(now.path_stage, now.price_pos)]
    now["path_vs_usual"] = sf - now.path_stage.map(tabs["usual"]).values
    return now

def timing_learned(s_pct, path_next):
    return np.where((s_pct >= 1 - TIMING_BUY_TOP) & (path_next.fillna(0) >= 0), "Buy",
                    np.where((s_pct <= TIMING_WAIT_BOTTOM) & (path_next.fillna(0) <= 0), "Wait", "Hold"))


def configure(B):
    """load the Forward settings from engine.yaml (the one config file)"""
    import yaml
    global W_MODEL, W_ANALOG, K_ANALOG, BAND_POW, BAND_TARGET, TIMING_BUY_TOP, TIMING_WAIT_BOTTOM
    f = yaml.safe_load(open(f"{B}/atlas_engine/config/engine.yaml")).get("forward", {})
    W_MODEL, W_ANALOG, K_ANALOG = f.get("w_model", W_MODEL), f.get("w_analog", W_ANALOG), int(f.get("k_analog", K_ANALOG))
    BAND_POW, BAND_TARGET = f.get("band_pow", BAND_POW), f.get("band_target", BAND_TARGET)
    t = f.get("timing", {})
    TIMING_BUY_TOP, TIMING_WAIT_BOTTOM = t.get("buy_top", TIMING_BUY_TOP), t.get("wait_bottom", TIMING_WAIT_BOTTOM)
    PARAMS.update(f.get("tree", {}))
    return f

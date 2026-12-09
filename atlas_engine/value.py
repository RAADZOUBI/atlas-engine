"""Fair price model v1: prices any flat from the sales known before a date, Dubai-wide.

Base    the comparable ladder Customer Success already uses (same building and rooms 6 months -> same project and rooms
        6 / 12 months -> same project 12 months -> same area, rooms and status 6 months), each sale brought to the date
        with its area's price index.
Model   gradient-boosted trees learn how far a flat's price sits from that base: its size against the usual size for its
        rooms, every rung of the ladder at once, how many sales each rung rests on, the project's stage and trend, the
        area's momentum, and how many months ahead the price is asked for. Value = base x the learned correction.
Train   quarterly snapshots: features from sales before the quarter start, targets = sales in the next 6 months.
Test    walk-forward: train on snapshots whose sales all came before the test date, price the next 6 months' sales,
        compare with the ladder alone.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from . import store

ROOMS = {"Studio": 0, "Single Room": 0, "1 B/R": 1, "2 B/R": 2, "3 B/R": 3, "4 B/R": 4, "5 B/R": 5, "6 B/R": 6, "7 B/R": 7, "PENTHOUSE": 8}
LADDER = [  # name, keys, days, min sales
    ("b_r6", ["bid", "rooms"], 182, 3), ("p_r6", ["pn", "rooms"], 182, 3), ("p_r12", ["pn", "rooms"], 365, 3),
    ("p_12", ["pn"], 365, 5), ("a_rs6", ["area", "rooms", "off"], 182, 10)]
# developer and master-community prices were tested as extra rungs (Dec 2026): no better in one test half-year and 30% worse
# for brand-new projects in the other, so they stay out
EXTRA = [("b_12", ["bid"], 365, 3), ("a_r12", ["area", "rooms"], 365, 10), ("a_12", ["area"], 365, 10)]
BASIS = {"b_r6": "same building, same rooms", "p_r6": "same project, same rooms", "p_r12": "same project, same rooms, 12 months",
         "p_12": "same project, all rooms, 12 months", "a_rs6": "area, same rooms and status"}
FEATURES = ["rooms", "off", "hotel", "log_size", "size_vs_rooms", "months_ahead", "launch_m", "handover_m", "p_offplan_share",
            "p_trend", "p_last_days", "a_mom3", "a_mom12", "a_n6", "base_level", "units", "reg_m"] + \
           [f"r_{n}" for n, *_ in LADDER + EXTRA] + [f"n_{n}" for n, *_ in LADDER + EXTRA]
# value used = 70% the model, 30% the ladder (geometric): tested on 2024-05 and 2025-11, best or near-best in every area
# (Business Bay: the model alone 8.0%, the ladder 7.3%, the mix 7.5%; Dubai: 6.2% / 6.7% / 6.0%)
W_MODEL = 0.7          # default only: the live value comes from engine.yaml `fair_price: w_model`
PARAMS = dict(objective="l1", n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=200, subsample=0.7,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, random_state=1, verbose=-1, n_jobs=2)

def load(B, cfg):
    dc = cfg["data"]
    t = store.load_tx(B, columns=["tid", "grp", "proc", "ptype", "sub", "reg", "area", "pn", "bname", "date", "price", "size", "rooms"])
    for c in ("grp", "proc", "ptype", "sub", "reg", "area", "rooms"):
        t[c] = t[c].astype(str)
    t = t[t.date <= pd.Timestamp(dc["complete_to"])]
    sales = t[t.grp == "Sales"]
    launch = sales[sales.reg == "Off-Plan Properties"].dropna(subset=["pn"]).groupby("pn").date.min()
    handover = sales[(sales.reg == "Existing Properties") & sales.ptype.isin(["Unit", "Villa"])].dropna(subset=["pn"]).groupby("pn").date.min()
    S = t[(t.grp == "Sales") & t.proc.isin(dc["sales_procedures"]) & (t.ptype == "Unit") & t["sub"].isin(dc["residential_sub_types"])].copy()
    S = S.dropna(subset=["date", "size", "price"]); S["ppsm"] = S.price / S["size"]
    S = S[S["size"].between(*dc["size_sqm"]) & (S.price >= dc["min_price_aed"]) & S.ppsm.between(*dc["ppsm_aed"])].copy()
    S["rooms"] = S.rooms.map(ROOMS).fillna(-1).astype(int)
    S["off"] = (S.reg == "Off-Plan Properties").astype(int)
    S["hotel"] = (S["sub"] == "Hotel Apartment").astype(int)
    S["bname"] = S.bname.fillna("").astype(str).str.strip().str.upper()
    S["bid"] = S.area + "|" + S.pn.fillna(-1).astype(int).astype(str) + "|" + S.bname
    S["month"] = S.date.dt.to_period("M")
    p = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False).fillna("")
    p["pn"] = pd.to_numeric(p.project_number, errors="coerce"); p = p.dropna(subset=["pn"]).drop_duplicates("pn").set_index("pn")
    S["dev"] = S.pn.map(p.developer_number.replace("", np.nan))
    S["master"] = S.pn.map(p.master_project_en.str.strip().str.upper().replace("", np.nan))
    proj = dict(units=pd.to_numeric(p.no_of_units, errors="coerce"), start=pd.to_datetime(p.project_start_date, errors="coerce", dayfirst=True))
    # area price index: monthly median, 3-month rolling; thin areas (under 300 sales in all) use Dubai's
    I = S.groupby(["area", "month"]).ppsm.median().unstack(0).sort_index()
    I = I.reindex(pd.period_range(I.index.min(), I.index.max(), freq="M")).rolling(3, min_periods=1).median().ffill()
    dub = S.groupby("month").ppsm.median().reindex(I.index).rolling(3, min_periods=1).median().ffill()
    thin = S.area.value_counts(); thin = thin[thin < 300].index
    for a in thin:
        I[a] = dub
    I = I.fillna(pd.DataFrame({a: dub for a in I.columns}))
    return dict(S=S.sort_values("date").reset_index(drop=True), I=I, dub=dub, launch=launch, handover=handover, proj=proj)

def _idx(D, areas, months):
    I = D["I"]
    col = I.columns.get_indexer(areas); row = I.index.get_indexer(months)
    row = np.where(row < 0, len(I) - 1, row)
    v = I.to_numpy()[row, np.where(col < 0, 0, col)]
    return np.where(col < 0, D["dub"].to_numpy()[row], v)

def snapshot(D, c):
    """everything known at date c (sales strictly before c), as group tables"""
    S = D["S"]; k = S[(S.date < c) & (S.date >= c - pd.Timedelta(days=365))].copy()
    refm = (c - pd.offsets.MonthBegin(1)).to_period("M")
    ref = _idx(D, k.area.values, pd.PeriodIndex([refm] * len(k)))
    k["adj"] = k.ppsm.values * ref / _idx(D, k.area.values, k.month.values)
    age = (c - k.date).dt.days
    T = {}
    for name, keys, days, nmin in LADDER + EXTRA:
        w = k[age < days]
        w = w.dropna(subset=[c for c in keys if c in ("pn", "dev", "master")])
        g = w.groupby(keys).adj.agg(["median", "size"])
        T[name] = g[g["size"] >= nmin]
    T["size"] = k.groupby(["area", "rooms"])["size"].median()
    pk = k[k.pn.notna()]
    T["p_off"] = pk.groupby("pn").off.mean()
    a6, b6 = pk[(c - pk.date).dt.days < 182], pk[(c - pk.date).dt.days >= 182]
    m6, m612 = a6.groupby("pn").adj.median(), b6.groupby("pn").adj.median()
    T["p_trend"] = (m6 / m612)[(a6.groupby("pn").size() >= 5) & (b6.groupby("pn").size() >= 5)].dropna()
    T["p_last"] = pk.groupby("pn").date.max()
    I = D["I"]; r = I.index.get_indexer([refm])[0]
    T["a_mom3"] = I.iloc[r] / I.iloc[max(r - 3, 0)] - 1; T["a_mom12"] = I.iloc[r] / I.iloc[max(r - 12, 0)] - 1
    T["a_n6"] = k[age < 182].groupby("area").size()
    T["c"] = c
    return T

def features(D, T, U, at=None):
    """U: flats to price (area, pn, bid, rooms, off, hotel, size, and date unless `at` is given)"""
    c = T["c"]; X = pd.DataFrame(index=U.index)
    for f in ("rooms", "off", "hotel"):
        X[f] = U[f].values
    X["log_size"] = np.log(U["size"].values)
    sz = T["size"].reindex(pd.MultiIndex.from_arrays([U.area, U.rooms])).values
    X["size_vs_rooms"] = U["size"].values / sz
    d = U.date if at is None else pd.Series(pd.Timestamp(at), index=U.index)
    X["months_ahead"] = ((d - c).dt.days / 30.44).values
    l, h = U.pn.map(D["launch"]), U.pn.map(D["handover"])
    X["launch_m"] = ((c - l).dt.days / 30.44).values
    X["handover_m"] = np.where(h.notna() & (h < c), (c - h).dt.days / 30.44, np.nan)
    X["p_offplan_share"] = U.pn.map(T["p_off"]).values
    X["p_trend"] = U.pn.map(T["p_trend"]).values
    X["p_last_days"] = (c - U.pn.map(T["p_last"])).dt.days.values
    X["a_mom3"] = U.area.map(T["a_mom3"]).values; X["a_mom12"] = U.area.map(T["a_mom12"]).values
    X["a_n6"] = U.area.map(T["a_n6"]).fillna(0).values
    X["units"] = U.pn.map(D["proj"]["units"]).values
    X["reg_m"] = ((c - U.pn.map(D["proj"]["start"])).dt.days / 30.44).values
    base = pd.Series(np.nan, index=U.index); lvl = pd.Series(-1, index=U.index)
    for i, (name, keys, *_ ) in enumerate(LADDER + EXTRA):
        g = T[name]
        idx = pd.MultiIndex.from_frame(U[keys]) if len(keys) > 1 else U[keys[0]]
        m = g.reindex(idx); med = pd.Series(m["median"].values, index=U.index)
        X[f"n_{name}"] = np.nan_to_num(m["size"].values)
        X[f"_m_{name}"] = med.values
        if i < len(LADDER):
            take = base.isna() & med.notna(); base[take] = med[take]; lvl[take] = i
    for name, *_ in LADDER + EXTRA:
        X[f"r_{name}"] = np.log(X.pop(f"_m_{name}") / base.values)
    X["base_level"] = lvl.values
    return X, base, lvl

def training_rows(D, cutoffs, end, horizon_m=6):
    S = D["S"]; out = []
    for c in cutoffs:
        T = snapshot(D, c)
        U = S[(S.date >= c) & (S.date < min(c + pd.DateOffset(months=horizon_m), end))]
        if not len(U):
            continue
        X, base, lvl = features(D, T, U)
        ok = base.notna().values
        X = X[ok]; X["y"] = np.log(U.ppsm.values[ok] / base.values[ok]); X["c"] = c
        out.append(X)
    return pd.concat(out)

def fit(R, max_rows=900_000):
    R = R[R.y.abs() < 1.2]
    if len(R) > max_rows:   # newer snapshots count more: keep all of the last 3 years, sample the rest
        new = R[R.c >= R.c.max() - pd.DateOffset(years=3)]; old = R[R.c < R.c.max() - pd.DateOffset(years=3)]
        R = pd.concat([new, old.sample(max(0, max_rows - len(new)), random_state=1) if len(old) > max_rows - len(new) else old])
    m = lgb.LGBMRegressor(**PARAMS); m.fit(R[FEATURES], R.y, categorical_feature=["rooms", "base_level"]); return m

def walk_forward(D, tests, first="2016-01-01"):
    """price each test date's next 6 months of sales with a model trained only on earlier sales; compare with the ladder"""
    rows, parts = [], []
    for t in map(pd.Timestamp, tests):
        cut = pd.date_range(first, t - pd.DateOffset(months=1), freq="QS")
        m = fit(training_rows(D, cut, end=t))
        T = snapshot(D, t); S = D["S"]
        U = S[(S.date >= t) & (S.date < t + pd.DateOffset(months=6))]
        X, base, lvl = features(D, T, U)
        ok = base.notna().values
        pred = np.full(len(U), np.nan); pred[ok] = base.values[ok] * np.exp(m.predict(X[ok][FEATURES]))
        e_m, e_b = np.abs(pred / U.ppsm.values - 1), np.abs(base.values / U.ppsm.values - 1)
        P = pd.DataFrame(dict(tid=U.tid.values, area=U.area.values, pn=U.pn.values, lvl=lvl.values, e_model=e_m, e_ladder=e_b, test=t,
                              ppsm=U.ppsm.values, pred=pred, ladder=base.values))
        parts.append(P)
        v = P.dropna(subset=["e_model"])
        rows.append(dict(test=str(t.date()), sales=len(U), valued_pct=round(100 * ok.mean(), 1),
                         model_median_err_pct=round(100 * v.e_model.median(), 2), ladder_median_err_pct=round(100 * v.e_ladder.median(), 2),
                         model_within_10=round(100 * (v.e_model <= .1).mean(), 1), ladder_within_10=round(100 * (v.e_ladder <= .1).mean(), 1)))
        print(rows[-1], flush=True)
    return pd.DataFrame(rows), pd.concat(parts)

def price(D, m, U, at):
    """fair price at date `at` for flats U (as they stand at `at`)"""
    T = snapshot(D, pd.Timestamp(at))
    X, base, lvl = features(D, T, U, at=at)
    ok = base.notna().values
    v = np.full(len(U), np.nan); v[ok] = base.values[ok] * np.exp(W_MODEL * m.predict(X[ok][FEATURES]))
    return pd.Series(v, index=U.index), lvl.map(lambda i: BASIS.get(LADDER[i][0], "") if i >= 0 else "")

# ------------------------------------------------------------------ production use
import json, os, pickle

def fit_at(D, at, first="2016-01-01"):
    at = pd.Timestamp(at)
    return fit(training_rows(D, pd.date_range(first, at - pd.DateOffset(months=1), freq="QS"), end=at))

_CACHE = {}

def models(B, cfg):
    """the fair price models for this data date, trained once and kept in models/: `now` prices flats today, `back` was
    trained only on sales before the last 6 months, so it gives the fair price those recent buyers faced when they bought"""
    as_of = pd.Timestamp(cfg["data"]["complete_to"])
    key = str(as_of.date())
    global W_MODEL
    fp = cfg.get("fair_price", {})
    W_MODEL = fp.get("w_model", W_MODEL)
    if key in _CACHE:
        return _CACHE[key]
    os.makedirs(f"{B}/models", exist_ok=True)
    f = f"{B}/models/fair_price_{key}.pkl"
    D = load(B, cfg)
    if os.path.exists(f):
        M = pickle.load(open(f, "rb"))
    else:
        first = str(fp.get("train_from", "2016-01-01"))
        M = dict(now=fit_at(D, as_of, first), back=fit_at(D, as_of - pd.DateOffset(months=6), first), as_of=key, features=FEATURES)
        pickle.dump(M, open(f, "wb"))
    _CACHE[key] = (D, M)
    return D, M

def as_units(S):
    """Customer Success's flats in this model's terms"""
    U = pd.DataFrame(index=S.index)
    U["area"] = S.area.astype(str).values; U["pn"] = S.pn.values
    U["rooms"] = S.rooms.astype(str).map(ROOMS).fillna(-1).astype(int).values
    U["off"] = (S.reg.astype(str) == "Off-Plan Properties").astype(int).values
    U["hotel"] = (S["sub"].astype(str) == "Hotel Apartment").astype(int).values
    U["size"] = S["size"].values; U["date"] = S.date.values
    bn = S.bname.fillna("").astype(str).str.strip().str.upper()
    U["bid"] = U.area + "|" + S.pn.fillna(-1).astype(int).astype(str).values + "|" + bn.values
    return U

def value_today(D, M, S, at):
    """fair AED/sq m of each flat as it stands at `at`: off-plan only if its project has not handed over yet; own building or project
    comparables only (a flat priced from its area alone was 24% off for luxury towers, so those keep their own price x index)"""
    U = as_units(S); at = pd.Timestamp(at)
    h = U.pn.map(D["handover"])
    U.loc[h.notna() & (h <= at), "off"] = 0
    T = snapshot(D, at)
    X, base, lvl = features(D, T, U, at=at)
    ok = base.notna().values & (lvl.values <= 3)
    v = np.full(len(U), np.nan); v[ok] = base.values[ok] * np.exp(W_MODEL * M["now"].predict(X[ok][FEATURES]))
    return pd.Series(v, index=S.index), lvl

def fair_at_purchase(D, M, S, at):
    """fair AED/sq m for recent sales (last 6 months) against the fair price known when they were bought (model trained before them)"""
    at = pd.Timestamp(at); c = at - pd.DateOffset(months=6)
    R = S[(S.date >= c) & (S.date <= at)]
    if not len(R):
        return pd.Series(dtype=float)
    U = as_units(R); T = snapshot(D, c)
    X, base, lvl = features(D, T, U)
    ok = base.notna().values & (lvl.values <= 3)
    v = np.full(len(U), np.nan); v[ok] = base.values[ok] * np.exp(W_MODEL * M["back"].predict(X[ok][FEATURES]))
    return pd.Series(v, index=R.index)

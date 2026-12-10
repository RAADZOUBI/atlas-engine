"""Atlas Engine v2 — scoring for one area: load -> link -> score -> (checks in run.py) -> write.

Ported from scripts/engine_v0.py (scores v0.4); with legacy=True it reproduces v0.4 exactly.
New in beta: one data store for all areas, as-of = the data date, new projects scored from a parent (developer in the
area, then the developer across Dubai, then the area) at inferred trust, and the fair-value gap computed in the engine.
"""
import json
import numpy as np
import pandas as pd
from . import store, registry

SQFT = 10.7639
ROOMS = {0: "Studio", 1: "1 B/R", 2: "2 B/R", 3: "3 B/R", 4: "4 B/R", 5: "5 B/R"}

def pct(s):                                    # percentile in peers -> 0..1, NaN stays NaN
    return (s.rank(method="average") - 0.5) / s.notna().sum()

def pct_ref(v, ref):
    """beta: rank values against the peer PROJECTS (one value per project with its own sales in 12 months), so adding
    keys, buildings or new projects never moves anyone else's score"""
    v = np.asarray(v, float); r = np.asarray(ref, float); r = np.sort(r[~np.isnan(r)]); n = len(r)
    if n == 0:
        return np.full(len(v), np.nan)
    lo, hi = np.searchsorted(r, v, side="left"), np.searchsorted(r, v, side="right")
    return np.where(np.isnan(v), np.nan, np.clip((lo + 0.5 * (hi - lo)) / n, 0.5 / n, 1 - 0.5 / n))

def combine(parts, weights):
    """weighted mean of present parts (0..1); returns score 0..10 and coverage 0..1"""
    w = np.array(weights, float); P = np.vstack(parts).T
    have = ~np.isnan(P)
    cov = (have * w).sum(1) / w.sum()
    val = np.where(have.any(1), np.nansum(np.nan_to_num(P) * w * have, 1) / np.maximum((have * w).sum(1), 1e-9), np.nan)
    return 10 * val, cov

# ------------------------------------------------------------------ Dubai-wide context (risk, developers)
def dubai_context(B, cfg, as_of, legacy=False):
    if legacy:      # v0.4 read the first Dubai snapshot only
        t = pd.read_pickle(f"{B}/data/dubai/tx_dubai_may26.pkl").iloc[:, :14]
        t = t[t.trans_group_en == "Sales"].copy()
        t = pd.DataFrame({"date": pd.to_datetime(t.instance_date, errors="coerce"), "pn": pd.to_numeric(t.project_number, errors="coerce"),
                          "reg": t.reg_type_en, "area": t.area_name_en, "usage": t.property_usage_en, "price": pd.to_numeric(t.actual_worth, errors="coerce"),
                          "size": pd.to_numeric(t.procedure_area, errors="coerce"), "sub": t.property_sub_type_en, "proc": t.procedure_name_en,
                          "ptype": t.property_type_en})
    else:
        t = store.load_tx(B, columns=["grp", "date", "pn", "reg", "area", "usage", "price", "size", "sub", "proc", "ptype"])
        t = t[t.grp == "Sales"].drop(columns="grp")
        for c in ("reg", "area", "usage", "sub", "proc", "ptype"):
            t[c] = t[c].astype(str)
    t = t.dropna(subset=["date"]); t = t[t.date <= as_of]
    p = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False).fillna("")
    p["pn"] = pd.to_numeric(p.project_number, errors="coerce"); p = p.dropna(subset=["pn"]).drop_duplicates("pn").set_index("pn")
    # risk frame (as risk_v1.load)
    tr = t.dropna(subset=["pn"]).copy(); tr["area_l"] = tr.area.str.strip().str.lower()
    off = tr[tr.reg == "Off-Plan Properties"]
    # handed over = first ready sale of a unit (v0.4 counted any ready sale, so a plot sale could mark a launch handed over)
    rdy = tr[(tr.reg == "Existing Properties") & (tr.ptype.isin(["Unit", "Villa"]) if not legacy else True)]
    d = pd.DataFrame({"first": tr.groupby("pn").date.min(), "launch": off.groupby("pn").date.min(),
                      "handover": rdy.groupby("pn").date.min(), "area": tr.groupby("pn").area_l.agg(lambda x: x.mode()[0])})
    d["dev"] = p.developer_number.reindex(d.index).replace("", np.nan)
    d["units"] = pd.to_numeric(p.no_of_units.reindex(d.index), errors="coerce")
    res = tr[tr.usage == "Residential"].copy(); res["ppsm"] = res.price / res["size"]
    res = res[res.ppsm.between(1_500, 150_000)]
    mon = res.groupby(res.date.dt.to_period("M")).ppsm.median().rolling(3, min_periods=1).median()
    off_r = off.rename(columns={"area_l": "area_l"})
    model = json.load(open(f"{B}/" + ("out/backtest_risk.json" if legacy else cfg["risk"]["model_file"])))["model"]
    # residential flat sales Dubai-wide, for developer premiums of new projects
    dc = cfg["data"]
    fl = t[(t.ptype == "Unit") & t["sub"].isin(dc["residential_sub_types"]) & t.proc.isin(dc["sales_procedures"])].copy()
    fl["ppsm"] = fl.price / fl["size"]
    fl = fl[fl["size"].between(*dc["size_sqm"]) & (fl.price >= dc["min_price_aed"]) & fl.ppsm.between(*dc["ppsm_aed"])]
    fl["dev"] = fl.pn.map(p.developer_number).replace("", np.nan)
    return dict(risk_d=d, risk_off=off_r, risk_mon=mon, risk_model=model, projects=p, flats=fl)

# ------------------------------------------------------------------ Risk v1 (same maths as scripts/risk_v1.py)
def risk_features(pn, d, off, mon, T, row=None):
    r = d.loc[pn] if row is None else row
    known = d[d.launch < T]
    dev_hist = known[(known.dev == r.dev) & (known.index != pn)] if pd.notna(r.dev) else known.iloc[0:0]
    y1 = off[(off.pn == pn) & (off.date < T)].shape[0]
    a = known[known.area == r.area]
    pipeline = ((a.launch >= T - pd.Timedelta(days=3 * 365)) & (a.handover.isna() | (a.handover > T))).sum()
    m0, m1 = mon.get((T - pd.Timedelta(days=365)).to_period("M"), np.nan), mon.get(T.to_period("M") - 1, np.nan)
    return {"dev_new": float((dev_hist.handover < T).sum() == 0),
            "absorb": (y1 / r.units if r.units and r.units > 0 else np.nan) if row is None else np.nan,
            "pipeline_ratio": pipeline / ((a.handover < T).sum() + 1),
            "market_trend": m1 / m0 - 1 if m0 else np.nan}

def risk_level(f, model):
    z = [((f[k] if pd.notna(f[k]) else model["median_fill"][k]) - model["mean"][k]) / model["sd"][k] for k in model["features"]]
    p = 1 / (1 + np.exp(-(model["weights"][0] + np.dot(model["weights"][1:], z))))
    c1, c2 = model["level_cuts"]
    return ("Low" if p < c1 else "Medium" if p < c2 else "High"), float(p)

def risk_severe(insp, filed_handover, as_of, flat_min=0.0, pace_min=0.0):
    """v0.4 rules (kept for the regression test): Severe on any filed-handover pass, 6 flat months or a pace a year late."""
    if insp is None or insp.empty:
        return False, ""
    i = insp.sort_values("date"); last = i.iloc[-1]
    if last.pct >= 100:
        return False, "construction 100%"
    if pd.notna(filed_handover) and filed_handover < as_of:
        return True, f"filed handover {filed_handover.date()} passed at {last.pct:.0f}%"
    old = i[i.date <= last.date - pd.Timedelta(days=180)]
    if len(old) and last.pct - old.iloc[-1].pct < 1:
        return True, f"progress flat for 6 months at {last.pct:.0f}%"
    prev = i[i.date <= last.date - pd.Timedelta(days=90)]
    if len(prev):
        rate = (last.pct - prev.iloc[-1].pct) / max((last.date - prev.iloc[-1].date).days, 1)
        if rate > 0 and pd.notna(filed_handover):
            finish = last.date + pd.Timedelta(days=(100 - last.pct) / rate)
            if finish > filed_handover + pd.Timedelta(days=365):
                return True, f"current pace finishes {finish.date()}, over a year after the filed handover"
            return False, f"{last.pct:.0f}% on {last.date.date()}; current pace finishes about {finish:%b %Y} (filed {filed_handover:%b %Y})"
    return False, f"{last.pct:.0f}% on {last.date.date()}"

def risk_evidence(insp, filed_handover, today, rc):
    """Beta rules. Construction evidence can raise the model's level, never lower it.
    Severe = a stall: filed handover passed 6+ months ago under 90% built, or no progress for 6 months once started.
    High   = a delay: filed handover passed 6+ months ago, or passed under 90% built, or the last year's pace finishing
             over a year after the filed date. Medium = finishing: filed date passed under 6 months ago at 90%+.
    Not backtested: the packs hold inspection history for active projects only."""
    if insp is None or insp.empty:
        return None, ""
    i = insp.dropna(subset=["date", "pct"]).sort_values("date")
    if i.empty:
        return None, ""
    last = i.iloc[-1]
    if last.pct >= 100:
        return None, "construction 100%"
    if pd.notna(filed_handover) and filed_handover < today:
        months = (today - filed_handover).days / 30.4
        late_long, far = months >= rc["severe_handover_months"], last.pct < rc["severe_handover_max_pct"]
        lvl = "Severe" if late_long and far else ("High" if late_long or far else "Medium")
        return lvl, f"filed handover {filed_handover.date()} passed {max(months, 0):.0f} months ago at {last.pct:.0f}%"
    old = i[i.date <= last.date - pd.Timedelta(days=180)]
    if len(old) and last.pct - old.iloc[-1].pct < 1:
        if rc["severe_flat_min_pct"] <= last.pct < 95:
            return "Severe", f"no progress for 6 months at {last.pct:.0f}%"
        if last.pct < rc["severe_flat_min_pct"]:
            return None, f"construction not started yet ({last.pct:.0f}% on {last.date.date()})"
    prev = i[i.date <= last.date - pd.Timedelta(days=300)]          # pace over about a year, not one quarter
    if len(prev) and last.pct >= rc["pace_min_pct"] and pd.notna(filed_handover):
        rate = (last.pct - prev.iloc[-1].pct) / max((last.date - prev.iloc[-1].date).days, 1)
        if rate > 0:
            finish = last.date + pd.Timedelta(days=(100 - last.pct) / rate)
            if finish > filed_handover + pd.Timedelta(days=365):
                return "High", f"{last.pct:.0f}% on {last.date.date()}; the last year's pace finishes about {finish:%b %Y} (filed {filed_handover:%b %Y})"
            return None, f"{last.pct:.0f}% on {last.date.date()}; the last year's pace finishes about {finish:%b %Y} (filed {filed_handover:%b %Y})"
    return None, f"{last.pct:.0f}% on {last.date.date()}"

ORDER = {"Low": 0, "Medium": 1, "High": 2, "Severe": 3}

# ------------------------------------------------------------------ fair-value gap (beta; as scripts/alpha_fv_gap.py)
def fair_value_gap(B, pack, dld_areas, sales_all, projects, complete_to):
    """developer list prices from the area pack vs fair value from the project's own recent sales"""
    try:
        a = pd.read_csv(f"{B}/{pack}/full/Active projects.csv", dtype=str).fillna("")
        ut = pd.read_csv(f"{B}/{pack}/full/Unit type breakdown.csv", dtype=str).fillna("")
    except FileNotFoundError:
        return pd.DataFrame(columns=["dld_project_no", "fair_value_gap_pct", "status"])
    tx = sales_all[(sales_all.date <= complete_to) & (sales_all.ptype == "Unit") & sales_all.proc.isin(
        {"Sell", "Sell - Pre registration", "Delayed Sell", "Sale On Payment Plan"})].copy()
    tx["ppsm"] = tx.price / tx["size"]; tx = tx[tx.ppsm.between(2_000, 150_000)]
    dev = projects.developer_number
    tx["dev"] = tx.pn.map(dev)
    ut["bed"] = pd.to_numeric(ut.bedrooms, errors="coerce"); ut["smin"] = pd.to_numeric(ut.size_sqft_min, errors="coerce")
    ut["pn"] = pd.to_numeric(ut.project_number, errors="coerce")
    recent = lambda df, days: df[(complete_to - df.date).dt.days < days]
    rows = []
    for _, r in a.iterrows():
        pn = pd.to_numeric(r["DLD project number"], errors="coerce")
        ask = pd.to_numeric(r["Marketing price from AED"], errors="coerce")
        units, sold = pd.to_numeric(r["Registered units"], errors="coerce"), pd.to_numeric(r["Registry sold units"], errors="coerce")
        row = dict(dld_project_no=int(pn) if pd.notna(pn) else np.nan, project=r["Registered project"])
        u = ut[(ut.pn == pn) & ut.bed.notna() & ut.smin.notna()].sort_values(["bed", "smin"])
        share = sold / units if units and pd.notna(sold) else np.nan
        if pd.isna(ask) or u.empty:
            row["status"] = "no asking price or unit sizes"; rows.append(row); continue
        if pd.notna(share) and round(share, 3) >= 0.98:
            row["status"] = "sold out (98%+): left out"; rows.append(row); continue
        bed, size_sqft = int(u.iloc[0].bed), float(u.iloc[0].smin)
        rooms = ROOMS.get(bed, f"{bed} B/R")
        own = recent(tx[(tx.pn == pn) & (tx.rooms == rooms)], 365)
        if len(own) < 3:
            row["status"] = "check data: no recent sales in the project itself"; rows.append(row); continue
        fair_ppsm = own.ppsm.median()
        fair = fair_ppsm * size_sqft / SQFT
        ratio = (ask / size_sqft) / (fair_ppsm / SQFT)
        if not 0.5 <= round(ask / size_sqft) / round(fair_ppsm / SQFT) <= 2:
            row["status"] = "check data: list price and unit size do not match"; rows.append(row); continue
        row.update(unit_type=rooms, fair_value_gap_pct=round(100 * (fair - ask) / fair, 1), status="ok", n_comps=len(own))
        rows.append(row)
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ the scoring run
def score_area(B, area_id, cfg, areas, run_date, as_of=None, legacy=False, ctx=None, keys=None, version=None):
    A = areas[area_id]
    complete_to = pd.Timestamp(cfg["data"]["complete_to"])
    AS_OF = pd.Timestamp(as_of) if as_of is not None else (complete_to if cfg["as_of"] == "data" else pd.Timestamp(cfg["as_of"]))
    AGE = (run_date - AS_OF).days if legacy else 0
    FRESH = {k: 0.5 ** (AGE / v) for k, v in cfg["confidence"]["half_life_days"].items()}
    TRUST_INF = cfg["confidence"]["source_trust"]["inferred"]
    K_ = cfg["signals"]["shrinkage_k"]; PEND = cfg["confidence"]["pending_below"]
    samp = lambda n: n / (n + K_)
    samp_shrunk = lambda n: (n + K_) / (n + 2 * K_)     # a shrunk estimate also carries its parent's K_ pseudo-records
    ctx = ctx or dubai_context(B, cfg, AS_OF, legacy)

    K = keys if keys is not None else registry.load(B, area_id)
    K = K.copy()
    NAME_MAP = registry.sales_names(B, area_id)
    tx = store.load_tx(B, areas=A["dld_areas"])
    for c in ("grp", "proc", "ptype", "sub", "usage", "reg", "area", "rooms"):
        tx[c] = tx[c].astype(str)
    sal_all = tx[tx.grp == "Sales"]
    MAIN_TYPE = sal_all[sal_all.date <= AS_OF].groupby("pn")["sub"].agg(
        lambda v: v.replace("", np.nan).dropna().mode().iat[0] if v.replace("", np.nan).notna().any() else "")

    dc = cfg["data"]
    S = tx[(tx.grp == "Sales") & tx.proc.isin(dc["sales_procedures"]) & (tx.ptype == "Unit") & tx["sub"].isin(dc["residential_sub_types"])].copy()
    S_raw = S.copy()
    S = S.dropna(subset=["date", "size", "price"]); S["ppsm"] = S.price / S["size"]
    S = S[S["size"].between(*dc["size_sqm"]) & (S.price >= dc["min_price_aed"]) & S.ppsm.between(*dc["ppsm_aed"])]
    S = S[S.date <= AS_OF]
    keyed = K[(K.scope == "scored") & K.pn.notna()]
    ISL = sorted(keyed.pn.astype(int).unique())
    if A.get("peers") == "dld_area":
        ISL = sorted(set(ISL) | set(S[(AS_OF - S.date).dt.days < 365].pn.dropna().astype(int)))

    S["month"] = S.date.dt.to_period("M")
    I = S.groupby("month").ppsm.median().sort_index().rolling(3, min_periods=1).median()
    ref = I.loc[(AS_OF - pd.offsets.MonthBegin(1)).to_period("M")]
    S["adj"] = S.ppsm * ref / S.month.map(I)
    S_area = S.copy()                                # all area flat sales (for parents of new projects)
    S = S[S.pn.isin(ISL)]
    tx = tx[tx.date <= AS_OF]
    G = tx[(tx.grp == "Gifts") & tx.pn.isin(ISL)]
    Mo = tx[(tx.grp == "Mortgages") & tx.pn.isin(ISL)]
    SA = tx[(tx.grp == "Sales") & tx.pn.isin(ISL)]

    R = store.load_rent(B)
    R = R[R.pn.isin(ISL) & (R.usage.astype(str) == "Residential")].copy()
    R["rtype"] = R.rtype.astype(str)
    R["psm"] = R.annual / R.sqm
    R = R[(R.start <= AS_OF) & R.psm.between(*dc["rent_psm_aed"])]

    def win(df, col, a, b):
        d = (AS_OF - df[col]).dt.days
        return df[(d >= a) & (d < b)]

    def measures(df, key):
        y12, d90, prev = win(df, "date", 0, 365), win(df, "date", 0, 90), win(df, "date", 90, 365)
        out = pd.DataFrame({
            "n12": y12.groupby(key).size(), "p12": y12.groupby(key).adj.median(),
            "n90": d90.groupby(key).size(), "p90_raw": d90.groupby(key).ppsm.median(),
            "pprev_raw": prev.groupby(key).ppsm.median(), "n_prev": prev.groupby(key).size()})
        return out.fillna({"n12": 0, "n90": 0, "n_prev": 0})

    def shrink(x, n, parent):
        return np.where(np.isnan(x), parent, (n * np.nan_to_num(x) + K_ * parent) / (n + K_))

    proj = measures(S, "pn").reindex(ISL)
    S["ekey"] = [NAME_MAP.get((int(q), n)) for q, n in zip(S.pn, S.bname)]
    bld = measures(S.dropna(subset=["ekey"]), "ekey")
    isl_p12 = win(S, "date", 0, 365).adj.median()
    isl_ratio = len(win(S, "date", 0, 90)) / (len(win(S, "date", 0, 365)) / 4)
    isl_mom = win(S, "date", 0, 90).ppsm.median() / win(S, "date", 90, 365).ppsm.median() - 1
    proj["p12_s"] = shrink(proj.p12.values, proj.n12.values, isl_p12)
    proj["mom"] = proj.p90_raw / proj.pprev_raw - 1
    proj["mom_s"] = shrink(proj.mom.values, proj.n90.values, isl_mom)
    c = cfg["pulse"]["activity_pseudo_quarters"]
    proj["act_s"] = (proj.n90 + c * isl_ratio) / (proj.n12 / 4 + c)

    gm = cfg["asset"]["growth_min_sales"]
    y_now = win(S, "date", 0, 365).groupby("pn").ppsm.agg(["median", "size"])
    y_old = win(S, "date", 3 * 365, 4 * 365).groupby("pn").ppsm.agg(["median", "size"])
    g3 = (y_now["median"] / y_old["median"]) ** (1 / 3) - 1
    proj["growth3"] = g3.where((y_now["size"] >= gm) & (y_old["size"] >= gm))

    ay = cfg["alpha"]["min_rent_contracts_yield"]
    new = R[R.rtype == "New"]
    r90, rprev, r12 = win(new, "start", 0, 90), win(new, "start", 90, 365), win(new, "start", 0, 365)
    rm = (r90.groupby("pn").psm.median() / rprev.groupby("pn").psm.median() - 1)
    proj["rent_mom"] = rm.where((r90.groupby("pn").size() >= ay) & (rprev.groupby("pn").size() >= ay))
    proj["rent_n12"] = r12.groupby("pn").size()
    rent12 = r12.groupby("pn").psm.median().where(r12.groupby("pn").size() >= ay)
    p12_raw = win(S, "date", 0, 365).groupby("pn").ppsm.median()
    proj["yield"] = rent12 / p12_raw
    r24 = win(R, "start", 0, 730)
    gcf = cfg["gravity"]
    proj["renewal"] = r24.groupby("pn").rtype.agg(lambda x: (x == "Renew").sum() / len(x) if len(x) >= gcf["min_rent_contracts_renewal"] else np.nan)

    proj["gift_rate"] = (G.groupby("pn").size() / SA.groupby("pn").size()).reindex(ISL).fillna(0)
    m24, s24 = win(Mo, "date", 0, 730).groupby("pn").size(), win(SA, "date", 0, 730).groupby("pn").size()
    proj["mortgage_share"] = (m24 / s24).reindex(ISL).fillna(0).where(s24.reindex(ISL) >= gcf["min_sales_mortgage"])
    n_prev12 = win(S, "date", 365, 730).groupby("pn").size()
    p_prev12 = win(S, "date", 365, 730).groupby("pn").ppsm.median()
    form = np.log((proj.n12 + 1) / (n_prev12.reindex(ISL).fillna(0) + 1)) - np.log(p12_raw / p_prev12)
    proj["formation"] = form.where(n_prev12.reindex(ISL).fillna(0) >= gcf["min_sales_formation"])
    yr = S.groupby([S.pn, S.date.dt.year]).ppsm.agg(["median", "size"])
    def res(pn):
        try:
            a, b = yr.loc[(pn, 2019)], yr.loc[(pn, 2020)]
        except KeyError:
            return np.nan
        return b["median"] / a["median"] - 1 if a["size"] >= gcf["min_sales_resistance"] and b["size"] >= gcf["min_sales_resistance"] else np.nan
    proj["resist_2020"] = [res(p) for p in ISL]
    proj["n24"] = s24.reindex(ISL).fillna(0)

    peer_mask = (proj.n12 > 0).values
    def pctP(x):            # project-level percentile among peer projects with their own sales
        x = pd.Series(np.asarray(x, float), index=proj.index)
        return pct(x) if legacy else pd.Series(pct_ref(x.values, x.values[peer_mask]), index=proj.index)
    gw = gcf["weights"]
    mass, cov_m = combine([pctP(proj.gift_rate).values, pctP(proj.renewal).values, np.full(len(ISL), np.nan)], [1, 1, 1])
    vel, cov_v = combine([pctP(proj.formation).values, pctP(proj.mortgage_share).values], [1, 1])
    resi, cov_r = combine([pctP(proj.resist_2020).values], [1])
    grav, _ = combine(list(np.vstack([mass, vel, resi]) / 10), [gw["mass"], gw["velocity"], gw["resistance"]])
    cov_g = gw["mass"] * cov_m + gw["velocity"] * cov_v + gw["resistance"] * cov_r
    proj["gravity"] = grav
    proj["gravity_conf"] = 100 * cov_g * samp(proj.n24.values) * FRESH["dld"]
    proj["cov_gravity"] = cov_g

    gap = ((pctP(proj.gravity) - pctP(proj.p12_s)) + 1) / 2
    aw = cfg["alpha"]["weights"]
    y_p = pctP(proj["yield"]).values
    if legacy:
        fv = pd.read_csv(f"{B}/{cfg['alpha']['fair_value_gap_file']}")
    else:
        # Sales up to the scoring date only. The list prices are the area pack's (one date), so at an earlier date they
        # count only within `list_prices_max_age_days` of it; otherwise the gap is left out (it would see the future).
        lp = pd.Timestamp(cfg["alpha"].get("list_prices_as_of", complete_to))
        if (lp - AS_OF).days <= cfg["alpha"].get("list_prices_max_age_days", 90):
            fv = fair_value_gap(B, A["pack"], A["dld_areas"], sal_all, ctx["projects"], AS_OF)
        else:
            fv = pd.DataFrame(columns=["dld_project_no", "fair_value_gap_pct", "status"])
    fv_ok = fv[fv.status == "ok"].drop_duplicates("dld_project_no") if len(fv) else fv
    proj["fv_gap"] = fv_ok.set_index("dld_project_no").fair_value_gap_pct.reindex(ISL) if len(fv_ok) else np.nan
    fv_p = pctP(proj.fv_gap).values
    nong = np.vstack([fv_p, y_p]).T; wn = np.array([aw["fair_value_gap"], aw["yield_vs_peers"]]); hv = ~np.isnan(nong)
    nong_val = np.where(hv.any(1), (np.nan_to_num(nong) * wn * hv).sum(1) / np.maximum((wn * hv).sum(1), 1e-9), np.nan)
    alpha_val = np.where(np.isnan(gap), nong_val, aw["gravity_gap"] * gap + (1 - aw["gravity_gap"]) * nong_val)
    proj["alpha"] = 10 * alpha_val
    cov_a = (aw["gravity_gap"] * ~np.isnan(gap.values) + aw["fair_value_gap"] * ~np.isnan(fv_p) + aw["yield_vs_peers"] * ~np.isnan(y_p)) / sum(aw.values())
    n_a = np.where(proj.rent_n12.notna(), np.minimum(proj.n12.values, proj.rent_n12.fillna(0).values), proj.n12.values)
    proj["alpha_conf"] = 100 * cov_a * samp(n_a) * FRESH["dld"]
    proj["cov_alpha"], proj["n_alpha"] = cov_a, n_a

    # ---------- new projects: no flat sale in DLD yet -> parent values at inferred trust
    ever = S_area.groupby("pn").size()
    # a project counts as new only if DLD or the pack shows it under way (old towers with no sales are not new launches)
    pr_ = ctx["projects"]
    active_pns = set(pr_.index[pr_.project_status.isin(["ACTIVE", "NOT_STARTED", "PENDING", "CONDITIONAL_ACTIVATING"])].astype(int))
    try:
        ap = pd.read_csv(f"{B}/{A['pack']}/full/Active projects.csv", dtype=str)
        active_pns |= set(pd.to_numeric(ap["DLD project number"], errors="coerce").dropna().astype(int))
    except FileNotFoundError:
        pass
    active_pns -= set(pr_.index[pr_.project_status == "FINISHED"].astype(int))
    REG, PACK_DEV, PACK_UNITS = {}, {}, {}           # the pack's registration list: status, developer, units per project
    try:
        rs = pd.read_csv(f"{B}/{A['pack']}/full/All registration statuses.csv", dtype=str).fillna("")
        rpn = pd.to_numeric(rs["Project Number"], errors="coerce")
        for q, st, dv, un in zip(rpn, rs["Project Status"], rs["Developer Number"], rs["Total Units"]):
            if pd.notna(q):
                REG[int(q)] = st; PACK_DEV[int(q)] = dv or None; PACK_UNITS[int(q)] = pd.to_numeric(un, errors="coerce")
    except FileNotFoundError:
        pass
    active_pns |= {k for k, v in REG.items() if v == "Active" or "PENDING" in v.upper()}
    active_pns -= {k for k, v in REG.items() if v in ("Finished", "Cancelled", "Under Cancellation") or "CANCEL" in v.upper()}
    active_pns |= set(K[(K.kind == "pin") & (K.source == "add-project")].pn.dropna().astype(int))   # added by hand = new
    parents = {}
    def parent_for(pn):
        if pn in parents:
            return parents[pn]
        ic = cfg["inherit"]
        dev = ctx["projects"].developer_number.get(pn, "") or PACK_DEV.get(pn) or None
        fl = ctx["flats"]; w0 = AS_OF - pd.Timedelta(days=ic["window_days"])
        fl = fl[(fl.date > w0) & (fl.pn != pn)]
        if ic["offplan_only"]:
            fl = fl[fl.reg == "Off-Plan Properties"]
        area_w = S_area[(S_area.date > w0) & (S_area.pn != pn)]
        if ic["offplan_only"]:
            area_w = area_w[area_w.reg == "Off-Plan Properties"]
        out = None
        for lvl in ic["order"]:
            if lvl == "developer_in_area" and dev:
                d = area_w[area_w.pn.map(ctx["projects"].developer_number) == dev]
                if len(d) >= ic["min_sales"]:
                    out = dict(key="developer_in_area", level="developer in the area", n=len(d), price=d.adj.median(),
                               n90=int(((AS_OF - d.date).dt.days < 90).sum()), dev=dev); break
            if lvl == "developer_dubai" and dev:
                d = fl[fl.dev == dev]
                if len(d) >= ic["min_sales"]:
                    amed = fl.groupby("area").ppsm.median()
                    prem = (d.ppsm / d.area.map(amed)).median()
                    out = dict(key="developer_dubai", level="developer across Dubai", n=len(d), price=prem * area_w.adj.median(),
                               n90=int(((AS_OF - d.date).dt.days < 90).sum()), dev=dev, premium=round(float(prem), 3)); break
            if lvl == "area" and len(area_w) >= ic["min_sales"]:
                out = dict(key="area", level="area", n=len(area_w), price=area_w.adj.median(),
                           n90=int(((AS_OF - area_w.date).dt.days < 90).sum()), dev=dev); break
        parents[pn] = out
        return out

    # ---------- Risk v1, project level
    d_r, off_r, mon_r, model_r = ctx["risk_d"], ctx["risk_off"], ctx["risk_mon"], ctx["risk_model"]
    try:
        insp = pd.read_csv(f"{B}/{A['pack']}/full/Inspections.csv", dtype=str)
        insp["pn"] = pd.to_numeric(insp.project_number, errors="coerce"); insp["date"] = pd.to_datetime(insp.inspection_date, errors="coerce")
        insp["pct"] = pd.to_numeric(insp.completion_pct, errors="coerce")
        act = pd.read_csv(f"{B}/{A['pack']}/full/Active projects.csv", dtype=str).fillna("")
        act["pn"] = pd.to_numeric(act["DLD project number"], errors="coerce")
        filed = pd.to_datetime(act.drop_duplicates("pn").set_index("pn")["Filed handover"], errors="coerce")
    except FileNotFoundError:
        insp, filed = pd.DataFrame(columns=["pn", "date", "pct"]), pd.Series(dtype="datetime64[ns]")
    sev_date = run_date if legacy else max(AS_OF, insp.date.max() if len(insp) else AS_OF)
    def evidence(pn, lvl):
        ii, fh = insp[insp.pn == pn][["date", "pct"]], filed.get(pn, pd.NaT)
        if legacy:
            sev, why = risk_severe(ii, fh, sev_date)
            return ("Severe" if sev else lvl), why
        ev, why = risk_evidence(ii, fh, sev_date, cfg["risk"])
        return (ev if ev and ORDER[ev] > ORDER[lvl] else lvl), why
    RISK = {}
    for pn in sorted(set(ISL) | set(keyed.pn.astype(int))):
        if pn in d_r.index and pd.notna(d_r.loc[pn, "handover"]):
            RISK[pn] = ("Low", f"handed over (first ready-home sale {d_r.loc[pn, 'handover'].date()})")
        elif pn in d_r.index and pd.notna(d_r.loc[pn, "launch"]):
            T = d_r.loc[pn, "launch"] + pd.Timedelta(days=365)
            early = T > AS_OF and not legacy
            T = min(T, AS_OF) if not legacy else T
            lvl, prob = risk_level(risk_features(pn, d_r, off_r, mon_r, T), model_r)
            lvl, why = evidence(pn, lvl)
            RISK[pn] = (lvl, (why + "; " if why else "") +
                        (f"early read, under a year of sales: {prob:.0%} chance of a late handover" if early
                         else f"scored one year after launch: {prob:.0%} chance of a late handover"))
        elif not legacy and (pn in ctx["projects"].index or pn in PACK_DEV):
            pr = ctx["projects"].loc[pn] if pn in ctx["projects"].index else None
            dev_ = (pr.developer_number if pr is not None else "") or PACK_DEV.get(pn) or np.nan
            units_ = pd.to_numeric(pr.no_of_units, errors="coerce") if pr is not None else PACK_UNITS.get(pn, np.nan)
            row = pd.Series({"dev": dev_, "units": units_, "area": str(A["dld_areas"][0]).strip().lower()})
            lvl, prob = risk_level(risk_features(pn, d_r, off_r, mon_r, AS_OF, row=row), model_r)
            lvl, why = evidence(pn, lvl)
            RISK[pn] = (lvl, (why + "; " if why else "") +
                        f"early read, no DLD sale yet: {prob:.0%} chance of a late handover")
        else:
            RISK[pn] = ("", "pending: no off-plan launch in the DLD data")

    # ---------- rows: one per key
    rows = []
    for _, k in K.iterrows():
        row = dict(engine_building_key=k.engine_key, model_id=k.model_id, dld_project_no=k.dld_project_no)
        if k.scope != "scored":
            row["notes"] = k.scope_note or "not scored"; rows.append(row); continue
        if np.isnan(k.pn):
            row["notes"] = "not scored: hotel, not a DLD project and no DLD sales"; rows.append(row); continue
        pn = int(k.pn)
        p = proj.loc[pn]
        basis, trust, n_par = None, 1.0, None
        if not (p.n12 > 0):
            mt = MAIN_TYPE.get(pn, "")
            is_new = (not legacy) and ever.get(pn, 0) == 0 and mt in ("", "Flat", "Hotel Apartment") and pn in active_pns
            par = parent_for(pn) if is_new else None
            if par is None and not legacy and "cancel" in REG.get(pn, "").lower():
                row["notes"] = "not scored: its DLD project is cancelled (DLD registration list)"; rows.append(row); continue
            if par is None:
                row["notes"] = ("not scored: its DLD project had no flat or hotel-apartment sales in the 12 months to the as-of date"
                                + (f" (DLD units here are mostly: {mt.lower()})" if mt and mt not in ("Flat", "Hotel Apartment") else ""))
                rows.append(row); continue
            # inherited: price from the parent, activity from the parent's 90 days vs its year, momentum from the area
            n_par = par["n"]
            price = float(par["price"])
            # Pulse is not inherited: in the replay test a parent's sales pace said nothing about how fast a new launch
            # sells (rank correlation -0.02), so Pulse waits for the project's own sales
            act = (par["n90"] + c * isl_ratio) / (par["n"] / 4 + c) if cfg["inherit"]["pulse"] else np.nan
            mom = float(isl_mom) if cfg["inherit"]["pulse"] else np.nan
            basis, trust = f"inherited: {par['level']} ({par['n']} off-plan sales in 12 months)", cfg["inherit"]["trust"][par["key"]]
            row.update(dict(_price=price, _growth=np.nan, _act=act, _mom=mom, _rent_mom=np.nan, _n12=n_par, _trust=trust,
                            gravity_raw=np.nan, gravity_conf=0.0, alpha_raw=p.alpha, alpha_conf=p.alpha_conf if pd.notna(p.alpha_conf) else 0.0,
                            _from=["Asset", "Pulse", "Alpha", "Gravity"], _own=False, _basis=basis))
            rows.append(row); continue
        own = k.engine_key in bld.index and bld.loc[k.engine_key, "n12"] > 0
        from_project = ["Alpha", "Gravity"]
        if own:
            b = bld.loc[k.engine_key]
            n12, n90 = b.n12, b.n90
            price = float(shrink(np.array([b.p12]), np.array([n12]), p.p12_s)[0])
            mom = b.p90_raw / b.pprev_raw - 1 if b.n90 > 0 and b.n_prev > 0 else np.nan
            mom = float(shrink(np.array([mom]), np.array([n90]), p.mom_s)[0])
            act = (n90 + c * p.act_s) / (n12 / 4 + c)
            basis = "own building"
        else:
            n12, price, mom, act = p.n12, p.p12_s, p.mom_s, p.act_s
            from_project = ["Asset", "Pulse", "Alpha", "Gravity"]
            basis = "project"
        row.update(dict(_price=price, _growth=p.growth3, _act=act, _mom=mom, _rent_mom=p.rent_mom, _n12=n12, _trust=1.0,
                        gravity_raw=p.gravity, gravity_conf=p.gravity_conf,
                        alpha_raw=p.alpha, alpha_conf=p.alpha_conf, _from=from_project, _own=own, _basis=basis))
        rows.append(row)
    X = pd.DataFrame(rows)
    for col in ["_price", "_growth", "_act", "_mom", "_n12", "_trust", "gravity_raw", "gravity_conf", "alpha_raw", "alpha_conf", "_basis", "_from"]:
        if col not in X:
            X[col] = np.nan
    sc = X[X._price.notna()].copy()

    aw2 = cfg["asset"]["weights"]
    # percentiles against peers only: an inherited (new) project is ranked among the peers but does not move them
    peer = sc._basis.fillna("").str.startswith("inherited").values == False
    def pct_mixed(v):
        v = pd.Series(np.asarray(v, float))
        if peer.all():
            return pct(v).values
        base = pct(v.where(peer)).to_numpy(dtype=float, copy=True)   # peers among themselves: unchanged by new projects
        ref_ = np.sort(v[peer & v.notna().values].values)
        nn = len(ref_)
        newv = v.values[~peer]
        lo = np.searchsorted(ref_, newv, side="left"); hi = np.searchsorted(ref_, newv, side="right")
        base[~peer] = np.where(np.isnan(newv), np.nan, (lo + 0.5 * (hi - lo) + 0.5) / (nn + 1))
        return base
    own_p = proj[proj.n12 > 0]
    if legacy:      # v0.4: percentiles among the scored rows (buildings)
        P_price, P_growth = pct_mixed(sc._price), pct_mixed(sc._growth)
    else:
        P_price, P_growth = pct_ref(sc._price, own_p.p12_s), pct_ref(sc._growth, own_p.growth3)
    asset, cov_as = combine([P_price, P_growth], [aw2["price_level"], aw2["value_growth_3y"]])
    sc["asset_raw"] = asset; sc["_cov_asset"] = cov_as
    sc["asset_conf"] = 100 * cov_as * samp_shrunk(sc._n12.values.astype(float)) * FRESH["dld"] * sc._trust.values.astype(float)
    pw = cfg["pulse"]["weights"]
    if legacy:
        P_act, P_mom = pct_mixed(sc._act), pct_mixed(sc._mom)
    else:
        P_act, P_mom = pct_ref(sc._act, own_p.act_s), pct_ref(sc._mom, own_p.mom_s)
    pulse, cov_pu = combine([P_act, P_mom], [pw["activity"], pw["price_change"]])
    sc["pulse_raw"] = pulse; sc["_cov_pulse"] = cov_pu
    sc["pulse_conf"] = 100 * cov_pu * samp_shrunk(sc._n12.values.astype(float)) * FRESH["dld"] * sc._trust.values.astype(float)
    inh = sc._basis.fillna("").str.startswith("inherited").values
    cap = cfg["inherit"]["max_conf"]
    sc.loc[inh, "asset_conf"] = np.minimum(sc.loc[inh, "asset_conf"], cap)
    sc.loc[inh, "pulse_conf"] = np.minimum(sc.loc[inh, "pulse_conf"], cap)
    mw = cfg["composites"]["market_atlas"]
    parts = np.vstack([sc.asset_raw, sc.pulse_raw, sc.alpha_raw.astype(float)]).T
    wts = np.array([mw["asset"], mw["pulse"], mw["alpha"]])
    have = ~np.isnan(parts)
    sc["market_raw"] = (np.nan_to_num(parts) * wts * have).sum(1) / (wts * have).sum(1)
    sc["market_conf"] = (np.vstack([sc.asset_conf, sc.pulse_conf, sc.alpha_conf.astype(float).fillna(0)]).T * wts).sum(1)

    zones = cfg["pulse"]["zones"]
    def zone(v):
        return next(z for lo, z in zones if v >= lo) if not np.isnan(v) else ""
    t = cfg["timing"]
    def timing(r):
        if r.market_conf < PEND or r.pulse_conf < PEND:
            return "pending"
        alpha_shown = r.alpha_conf >= PEND
        if alpha_shown and r.alpha_raw >= t["buy_alpha_min"] and r.pulse_raw >= t["buy_pulse_min"]:
            return "Buy"
        if r.pulse_raw < t["wait_pulse_below"] and r._mom < 0:
            return "Wait"
        return "Hold"
    sc["timing"] = sc.apply(timing, axis=1)
    NOT_SCORED = X.set_index("engine_building_key")["notes"].dropna().to_dict() if "notes" in X else {}
    X = X.drop(columns=[c_ for c_ in X.columns if c_ in sc.columns and c_ not in ("engine_building_key",)], errors="ignore").merge(
        sc, on="engine_building_key", how="left", suffixes=("", "_sc"))

    KK = K.set_index("engine_key")
    out = pd.DataFrame({"engine_building_key": X.engine_building_key, "model_id": X.engine_building_key.map(KK.model_id),
                        "name": X.engine_building_key.map(KK["name"]), "dld_project_no": X.engine_building_key.map(KK.dld_project_no),
                        "all_dld_project_nos": X.engine_building_key.map(KK.dld_project_nos)})
    for s_ in ["market", "asset", "pulse", "alpha", "gravity"]:
        v, cf = X[f"{s_}_raw"].astype(float), X[f"{s_}_conf"].astype(float)
        nm = "market_atlas" if s_ == "market" else s_
        out[nm] = np.where(cf >= PEND, v.round(1), np.nan)
        out[f"{nm}_conf_pct"] = cf.round(0).astype("Int64")
    out["pulse_zone"] = [zone(v) if cf >= PEND else "" for v, cf in zip(X.pulse_raw.astype(float), X.pulse_conf.astype(float))]
    out["timing"] = X.timing.fillna("")
    pn_num = pd.to_numeric(out.dld_project_no, errors="coerce")
    scored_mask = out.market_atlas_conf_pct.notna() | ~out.engine_building_key.isin(NOT_SCORED)
    out["risk"] = [RISK.get(int(p), ("", ""))[0] if pd.notna(p) and sm else "" for p, sm in zip(pn_num, scored_mask)]
    out["risk_note"] = [RISK.get(int(p), ("", ""))[1] if pd.notna(p) and sm else "" for p, sm in zip(pn_num, scored_mask)]
    if legacy:      # v0.4 showed Risk on every row with a project number
        out["risk"] = [RISK.get(int(p), ("", ""))[0] if pd.notna(p) else "" for p in pn_num]
        out["risk_note"] = [RISK.get(int(p), ("", ""))[1] if pd.notna(p) else "" for p in pn_num]
    out["basis"] = X._basis.fillna("")
    out["key_kind"] = X.engine_building_key.map(KK.kind)

    def note(r):
        if r.engine_building_key in NOT_SCORED:
            return NOT_SCORED[r.engine_building_key]
        f = r["_from"] if isinstance(r["_from"], list) else []
        b_ = r["_basis"] if isinstance(r["_basis"], str) else ""
        if b_.startswith("inherited"):
            msg = ("new project, no flat sale in DLD yet: Asset is priced from its " + b_.split(": ", 1)[1].split(" (")[0]
                   + " at low confidence; Pulse, Gravity and Alpha wait for its own sales")
        else:
            if KK.kind.get(r.engine_building_key) == "pin":
                msg = "pin key (no building outline yet): all scores are the project's"
            else:
                msg = ("no flat or hotel-apartment sales under this building's name in the 12 months to the as-of date: all scores are its project's, repeated on each of its buildings"
                       if len(f) == 4 else "Alpha, Gravity and Risk are project scores, repeated on each of the project's buildings")
        pend = [n for n in ["market_atlas", "asset", "pulse", "alpha", "gravity"] if pd.isna(out.loc[r.name, n]) and pd.notna(out.loc[r.name, n + "_conf_pct"])]
        if pend:
            msg += "; pending (confidence under 20%): " + ", ".join(p.replace("_", " ") for p in pend)
        return msg
    out["notes"] = X.apply(note, axis=1)
    out["data_as_of"] = AS_OF.date().isoformat()
    out["run_date"] = run_date.date().isoformat()
    out["engine_version"] = version or cfg["version"]
    # raw values for the output checks (dropped before writing)
    for c_ in ["_asset_raw", "_pulse_raw", "_alpha_raw", "_market_raw"]:
        out[c_] = X[c_[1:]].astype(float).values
    out["_mom"] = X._mom.astype(float).values
    for c_ in ["_price", "_act", "_n12", "_growth", "_trust", "_cov_asset", "_cov_pulse"]:
        out[c_] = X[c_].astype(float).values if c_ in X else np.nan
    out["_fresh_dld"] = FRESH["dld"]

    summ = {"area": area_id, "as_of": str(AS_OF.date()), "age_days": AGE, "freshness": FRESH, "rows": len(out),
            "peers": len(ISL), "scored": int(out.market_atlas_conf_pct.notna().sum()),
            "market_atlas_shown": int(out.market_atlas.notna().sum()),
            "new_projects_inherited": int(out.basis.str.startswith("inherited").sum()),
            "timing": out.timing.value_counts().to_dict(),
            "conf_median": {c_: float(out[c_].median()) for c_ in out.columns if c_.endswith("_conf_pct")},
            "signal_coverage_projects": {c_: int(proj[c_].notna().sum()) for c_ in
                                         ["growth3", "rent_mom", "yield", "renewal", "mortgage_share", "formation", "resist_2020", "fv_gap"]}}
    return dict(out=out, proj=proj, summary=summ, S_raw=S_raw, tx=tx, as_of=AS_OF, fv=fv, keys=K)

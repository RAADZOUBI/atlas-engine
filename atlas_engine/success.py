"""Customer Success engine v1 — the map layer: how the deals in each building turned out.

Deal        = every DLD flat sale (off-plan or ready), linked to its building key (DLD sales-building name) or its project.
Value today = what the same flat would sell for at the as-of date: median AED/sq m of recent sales of the same room count
              in the same building, then the project, then the project's other room counts, then the area — each
              brought to the as-of month with the area's price index — times the flat's size.
ROI         = value today / (price paid + 4% DLD fee): as a multiple (x) and as %; per year for deals held a year or more.
Successful  = worth more today than it cost.
Rating A–E  = the deal against every other deal in the same DLD area in the same quarter (A = top fifth); deals under
              6 months old are not rated.
Per building: deals, successful share, median ROI, rating mix, best deal, value increase since launch (first year of
              off-plan sales vs value today, and the area's median price over the same years: a mix-sensitive yardstick,
              as new luxury launches lift the median), and resales (ready sales) since handover.
DLD has no unit numbers, so a flat's own resale chain cannot be followed; resales are counted per building.
Off-plan buyers pay in instalments: ROI is on the full price.
"""
import json, os
import numpy as np
import pandas as pd
from . import store, registry, value

LEVELS = [  # (name, group keys, window days, min comps, base confidence)
    ("same building, same rooms", ["ekey", "rooms"], 182, 3, 0.90),
    ("same project, same rooms", ["pn", "rooms"], 182, 3, 0.85),
    ("same project, same rooms, 12 months", ["pn", "rooms"], 365, 3, 0.75),
    ("same project, all rooms, 12 months", ["pn"], 365, 5, 0.60),
    ("area, same rooms and status", ["rooms", "reg"], 182, 10, 0.40),   # used only to price a new sale (accuracy test)
]

def flats(B, A, cfg):
    dc = cfg["data"]
    t = store.load_tx(B, areas=A["dld_areas"])
    for c in ("grp", "proc", "ptype", "sub", "reg", "rooms", "area"):
        t[c] = t[c].astype(str)
    S = t[(t.grp == "Sales") & t.proc.isin(dc["sales_procedures"]) & (t.ptype == "Unit") & t["sub"].isin(dc["residential_sub_types"])].copy()
    S = S.dropna(subset=["date", "size", "price"]); S["ppsm"] = S.price / S["size"]
    S = S[S["size"].between(*dc["size_sqm"]) & (S.price >= dc["min_price_aed"]) & S.ppsm.between(*dc["ppsm_aed"])]
    return S[S.date <= pd.Timestamp(dc["complete_to"])].copy()

def value_table(S, as_of):
    """comparable AED/sq m at as_of for every level, from sales up to as_of only"""
    k = S[S.date <= as_of].copy()
    k["month"] = k.date.dt.to_period("M")
    I = k.groupby("month").ppsm.median().sort_index().rolling(3, min_periods=1).median()
    ref = I.get((as_of - pd.offsets.MonthBegin(1)).to_period("M"), I.iloc[-1])
    k["adj"] = k.ppsm * ref / k.month.map(I)
    tabs = []
    for name, keys, days, nmin, base in LEVELS:
        w = k[(as_of - k.date).dt.days < days]
        g = w.dropna(subset=[c for c in keys if c != "rooms"] or None).groupby(keys).adj.agg(["median", "size"])
        g = g[g["size"] >= nmin]
        tabs.append((name, keys, g, base))
    return tabs, I, ref

def value_deals(D, tabs):
    D = D.copy()
    D["value_ppsm"], D["value_basis"], D["comps"], D["value_conf"] = np.nan, "", np.nan, np.nan
    for name, keys, g, base in tabs:
        todo = D.value_ppsm.isna()
        if not todo.any():
            break
        idx = pd.MultiIndex.from_frame(D.loc[todo, keys]) if len(keys) > 1 else D.loc[todo, keys[0]]
        m = g.reindex(idx)
        hit = m["median"].notna().values
        rows = D.index[todo][hit]
        D.loc[rows, "value_ppsm"] = m["median"].values[hit]
        D.loc[rows, "comps"] = m["size"].values[hit]
        D.loc[rows, "value_basis"] = name
        D.loc[rows, "value_conf"] = base * m["size"].values[hit] / (m["size"].values[hit] + 3)
    return D

def run(B, area_id, cfg, areas, keys=None, as_of=None):
    A = areas[area_id]; cs = cfg.get("success", {})
    fee = cs.get("deal_cost_pct", 4.0) / 100
    AS_OF = pd.Timestamp(as_of or cfg["data"]["complete_to"])
    K = keys if keys is not None else registry.load(B, area_id)
    NAME_MAP = registry.sales_names(B, area_id)
    S = flats(B, A, cfg)
    # the area's own peers: in Creek's case the island only
    proj_keys = K[K.dld_project_no != ""].assign(pns=K.dld_project_nos.str.split()).explode("pns")
    proj_keys["pns"] = pd.to_numeric(proj_keys.pns, errors="coerce")
    keyed_pn = set(proj_keys.pns.dropna().astype(int))
    S["ekey"] = [NAME_MAP.get((int(q), n)) if pd.notna(q) else None for q, n in zip(S.pn, S.bname)]
    one_key = proj_keys.groupby("pns").engine_key.agg(lambda v: v.iloc[0] if len(set(v)) == 1 else None)
    S["ekey"] = S.ekey.fillna(S.pn.map(one_key))
    S["link"] = np.where(S.ekey.notna(), "building", np.where(S.pn.isin(keyed_pn), "project", "not keyed"))
    tabs, I, ref = value_table(S, AS_OF)
    # a deal priced far from its area and month (under 0.3x or over 3.5x the area median) is a DLD record error: kept, not valued
    S["odd_price"] = ~(S.ppsm / S.date.dt.to_period("M").map(I)).between(*cs.get("odd_price_ratio", [0.3, 3.5]))
    # a deal with no sales of its own project in the last year moves with the area: its own price x the area's index change
    # (pricing it at the area's average instead was 24% off for Business Bay's luxury towers)
    D = value_deals(S, tabs[:4])
    miss = D.value_ppsm.isna() & ~S.odd_price.reindex(D.index).fillna(False)
    D.loc[miss, "value_ppsm"] = D.loc[miss, "ppsm"] * ref / D.loc[miss, "date"].dt.to_period("M").map(I)
    D.loc[miss, ["value_basis", "comps", "value_conf"]] = ["its own price moved with the area index", np.nan, 0.35]
    # trained fair price (v2): replaces the ladder's median where the flat's own building or project has sales
    # (tested Dubai-wide over six half-years 2023–2025: median error 8.1% vs the ladder's 9.5%)
    if cs.get("fair_price_model", True):
        VD, VM = value.models(B, cfg)
        fv, lvl = value.value_today(VD, VM, S, AS_OF)
        use = fv.notna() & ~S.odd_price
        D.loc[use[use].index, "value_ppsm"] = fv[use]          # AED/sq m
        D.loc[use[use].index, "value_basis"] = "trained fair price: " + D.loc[use[use].index, "value_basis"].replace(
            "its own price moved with the area index", "own building or project")
        fp = value.fair_at_purchase(VD, VM, S[~S.odd_price], AS_OF)
        D["fair_at_purchase_aed"] = fp.reindex(D.index) * D["size"]
        D["paid_vs_fair_pct"] = 100 * (D.ppsm / fp.reindex(D.index) - 1)
    else:
        D["fair_at_purchase_aed"], D["paid_vs_fair_pct"] = np.nan, np.nan
    D.loc[D.odd_price, ["value_ppsm", "value_basis", "comps", "value_conf"]] = [np.nan, "price looks wrong in DLD", np.nan, np.nan]
    D["value_aed"] = D.value_ppsm * D["size"]
    D["cost_aed"] = D.price * (1 + fee)
    D["multiple"] = D.value_aed / D.cost_aed
    D["roi_pct"] = 100 * (D.multiple - 1)
    D["years"] = (AS_OF - D.date).dt.days / 365.25
    D["annual_pct"] = np.where(D.years >= 1, 100 * (D.multiple ** (1 / D.years.clip(lower=1)) - 1), np.nan)
    D["successful"] = np.where(D.multiple.notna(), D.multiple > 1, np.nan)
    # rating: against every deal in the same DLD area in the same quarter, deals 6+ months old
    D["quarter"] = D.date.dt.to_period("Q").astype(str)
    old = D.years >= 0.5
    grp = D[old & D.multiple.notna()].groupby(["area", "quarter"]).multiple
    pr = grp.rank(pct=True); n = grp.transform("size")
    D.loc[pr.index, "rating"] = np.where(n >= 20, pd.cut(pr, [0, .2, .4, .6, .8, 1.0], labels=["E", "D", "C", "B", "A"]).astype(str), "")
    D["rating"] = D.rating.fillna("").replace("nan", "")
    # ---- per building key
    first12 = D[(D.reg == "Off-Plan Properties") & ~D.odd_price].copy()
    # launch = the first date from which the project sold 5+ off-plan flats within a year (a lone early record is not a launch)
    def _launch(dates):
        d = np.sort(dates.values)
        cnt = np.searchsorted(d, d + np.timedelta64(365, "D")) - np.arange(len(d))
        ok = np.nonzero(cnt >= 5)[0]
        return pd.Timestamp(d[ok[0]]) if len(ok) else pd.NaT
    launch = first12.groupby("pn").date.agg(_launch).dropna()
    first12 = first12[first12.pn.isin(launch.index)]
    first12 = first12[(first12.date >= first12.pn.map(launch))]
    first12 = first12[first12.date < first12.pn.map(launch) + pd.Timedelta(days=365)]
    launch_ppsm = first12.groupby("pn").ppsm.median(); launch_n = first12.groupby("pn").size()
    handover = D[D.reg == "Existing Properties"].groupby("pn").date.min()
    rows = []
    for _, k in K.iterrows():
        row = dict(engine_building_key=k.engine_key, name=k["name"], dld_project_no=k.dld_project_no, key_kind=k.kind)
        if k.scope != "scored" or k.dld_project_no == "":
            row["notes"] = k.scope_note or "no DLD project"; rows.append(row); continue
        pn = int(k.pn)
        own = D[D.ekey == k.engine_key]
        basis = "building"
        if len(own) == 0:
            own = D[D.pn == pn]; basis = "project"
        if len(own) == 0:
            row["notes"] = "no flat sales in DLD yet"; rows.append(row); continue
        v = own[own.multiple.notna()]
        r = own[own.rating != ""]
        best = v.sort_values("multiple").iloc[-1] if len(v) else None
        lp, ld = launch_ppsm.get(pn, np.nan), launch.get(pn, pd.NaT)
        now_t = [t for t in tabs if t[1] == ["pn"]][0][2]
        now = now_t["median"].get(pn, np.nan)
        yrs = (AS_OF - ld).days / 365.25 if pd.notna(ld) else np.nan
        inc = now / lp if pd.notna(lp) and pd.notna(now) else np.nan
        i0 = I.get(ld.to_period("M"), np.nan) if pd.notna(ld) else np.nan
        area_chg = (ref / i0 - 1) if pd.notna(i0) else np.nan
        rs = own[own.reg == "Existing Properties"]
        hd = handover.get(pn, pd.NaT)
        rows.append(dict(row, basis=basis, deals=len(own), deals_valued=len(v), deals_rated=len(r),
                         successful_pct=round(100 * v.successful.astype(float).mean(), 1) if len(v) else np.nan,
                         median_multiple=round(v.multiple.median(), 2) if len(v) else np.nan,
                         median_roi_pct=round(v.roi_pct.median(), 1) if len(v) else np.nan,
                         median_annual_pct=round(v.annual_pct.median(), 1) if v.annual_pct.notna().any() else np.nan,
                         rating_A=int((r.rating == "A").sum()), rating_B=int((r.rating == "B").sum()), rating_C=int((r.rating == "C").sum()),
                         rating_D=int((r.rating == "D").sum()), rating_E=int((r.rating == "E").sum()),
                         best_deal_id=best.tid if best is not None else "", best_deal_date=str(best.date.date()) if best is not None else "",
                         best_deal_price_aed=round(best.price) if best is not None else np.nan,
                         best_deal_multiple=round(best.multiple, 2) if best is not None else np.nan,
                         launch_date=str(ld.date()) if pd.notna(ld) else "", launch_aed_sqm=round(lp) if pd.notna(lp) else np.nan,
                         launch_sales=int(launch_n.get(pn, 0)), value_now_aed_sqm=round(now) if pd.notna(now) else np.nan,
                         value_increase_x=round(inc, 2) if pd.notna(inc) else np.nan,
                         value_increase_pct=round(100 * (inc - 1), 1) if pd.notna(inc) else np.nan,
                         years_since_launch=round(yrs, 1) if pd.notna(yrs) else np.nan,
                         value_increase_annual_pct=round(100 * (inc ** (1 / yrs) - 1), 1) if pd.notna(inc) and yrs >= 1 else np.nan,
                         area_median_change_same_years_pct=round(100 * area_chg, 1) if pd.notna(area_chg) else np.nan,
                         handover_first_ready_sale=str(hd.date()) if pd.notna(hd) else "",
                         resales_ready=len(rs), resales_ready_12m=int(((AS_OF - rs.date).dt.days < 365).sum()),
                         resale_vs_launch_x=round(rs[(AS_OF - rs.date).dt.days < 365].ppsm.median() / lp, 2)
                         if pd.notna(lp) and ((AS_OF - rs.date).dt.days < 365).sum() >= 3 else np.nan,
                         value_conf_pct=round(100 * v.value_conf.median()) if len(v) else np.nan,
                         recent_sales_6m=int(own.paid_vs_fair_pct.notna().sum()),
                         recent_paid_vs_fair_pct=round(own.paid_vs_fair_pct.median(), 1) if own.paid_vs_fair_pct.notna().sum() >= 3 else np.nan,
                         recent_under_fair_pct=round(100 * (own.paid_vs_fair_pct.dropna() < 0).mean()) if own.paid_vs_fair_pct.notna().sum() >= 3 else np.nan,
                         notes=("deals under this building's DLD name" if basis == "building" else
                                "the project's deals (no building name link): shown on each of its buildings")))
    M = pd.DataFrame(rows)
    M["data_as_of"] = AS_OF.date().isoformat()
    deals = D[["tid", "date", "ekey", "pn", "bname", "rooms", "size", "price", "ppsm", "reg", "link", "odd_price", "value_aed", "value_ppsm", "value_basis",
               "comps", "value_conf", "multiple", "roi_pct", "years", "annual_pct", "successful", "rating", "fair_at_purchase_aed",
               "paid_vs_fair_pct"]].rename(columns={
        "tid": "deal_id", "ekey": "engine_building_key", "pn": "dld_project_no", "bname": "dld_building_name", "size": "size_sqm",
        "price": "price_aed", "ppsm": "price_aed_sqm", "reg": "registration"})
    for c, nd in [("value_aed", -3), ("value_ppsm", 0), ("multiple", 3), ("roi_pct", 1), ("years", 2), ("annual_pct", 1), ("value_conf", 2),
                  ("fair_at_purchase_aed", -3), ("paid_vs_fair_pct", 1)]:
        deals[c] = deals[c].round(nd)
    deals["dld_project_no"] = deals.dld_project_no.astype("Int64")
    return M, deals, dict(I=I, ref=ref, tabs=tabs, S=S, as_of=AS_OF)

def accuracy(B, area_id, cfg, areas, months=6):
    """value-today check: value the sales of the last 6 months from comparables known before them"""
    A = areas[area_id]
    S = flats(B, A, cfg)
    end = pd.Timestamp(cfg["data"]["complete_to"]); start = end - pd.DateOffset(months=months)
    keys = registry.load(B, area_id); NAME_MAP = registry.sales_names(B, area_id)
    S["ekey"] = [NAME_MAP.get((int(q), n)) if pd.notna(q) else None for q, n in zip(S.pn, S.bname)]
    tabs, I, ref = value_table(S, start)
    T = S[(S.date > start) & (S.date <= end)].copy()
    T = value_deals(T, tabs)
    T["pred"] = T.value_ppsm            # the level known at the start; the sales come 0-6 months later
    e_ladder = (T.pred / T.ppsm - 1).abs()
    if cfg.get("success", {}).get("fair_price_model", True):   # the trained fair price, from a model trained before `start`
        VD, VM = value.models(B, cfg)
        fp = value.fair_at_purchase(VD, VM, T, end).reindex(T.index)
        m = fp.notna()
        T.loc[m, "pred"] = fp[m]                                   # AED/sq m
        T.loc[m, "value_basis"] = "trained fair price: " + T.loc[m, "value_basis"]
    e = (T.pred / T.ppsm - 1).abs()
    return dict(sales=len(T), valued_pct=round(100 * T.pred.notna().mean(), 1), median_abs_error_pct=round(100 * e.median(), 1),
                ladder_median_abs_error_pct=round(100 * e_ladder.median(), 1),
                within_10_pct=round(100 * (e <= 0.10).mean(), 1), within_20_pct=round(100 * (e <= 0.20).mean(), 1),
                by_basis=T.assign(e=e).groupby("value_basis").e.agg(["size", "median"]).round(3).to_dict("index"))

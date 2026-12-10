"""Yesterday / Today / Tomorrow for the Atlas Desk: out/engine-today.json

  python3 -m atlas_engine today

Yesterday  the market behind the engine: Dubai flat sales by month (count, off-plan share, AED per sq m, value),
           the last 3 months against the same months a year earlier, the engine's areas and the busiest areas.
Today      what changed in the engine's calls since the previous quarter end. Both dates are scored with the same
           engine settings and the same data, so only the data date differs: rating up or down, new Buy and
           Buy dropped, newly Severe handover risk, newly scored projects.
Phase      the Dubai market phase and each area's phase reading (atlas_engine/phase.py).
Tomorrow   the Forward Score leaders and laggards across Dubai, filed handovers due in the next 6 months
           (engine areas with their late-handover risk, Dubai counts from the DLD project register) and new launches.

Every number comes from the engine's own files or the DLD data behind them. Nothing is estimated or filled in.
"""
import json, os, re
import numpy as np
import pandas as pd

ORDER = ["AAA", "AA", "A", "BBB", "BB", "B", "C"]
LIMIT = 10


def _r(x, n=1):
    return None if x is None or pd.isna(x) else round(float(x), n)


def _pct(a, b):
    return None if not b else round(100 * (a / b - 1), 1)


# ------------------------------------------------------------------ Yesterday
def yesterday(B, cfg, areas):
    end = pd.Timestamp(cfg["data"]["complete_to"])
    t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "date", "sub", "usage", "reg", "area", "price", "size", "pn"])
    t = t[(t.grp == "Sales") & (t["sub"] == "Flat") & (t.usage == "Residential") & (t.price > 0) & (t["size"] > 0) & (t.date <= end)].copy()
    t["ppsm"] = t.price / t["size"]
    t = t[(t.ppsm > 1000) & (t.ppsm < 200000)]
    t["m"] = t.date.dt.to_period("M")
    last = end.to_period("M")
    months = []
    for m in pd.period_range(last - 12, last, freq="M"):
        g = t[t.m == m]
        months.append(dict(month=str(m), sales=int(len(g)), offplan_share_pct=_r(100 * (g.reg == "Off-Plan Properties").mean(), 0),
                           median_aed_sqm=_r(g.ppsm.median(), 0), value_aed_bn=_r(g.price.sum() / 1e9, 2)))

    def window(g, months_back):
        lo = last - (months_back - 1)
        now = g[(g.m >= lo) & (g.m <= last)]
        ly = g[(g.m >= lo - 12) & (g.m <= last - 12)]
        return dict(sales=int(len(now)), sales_vs_last_year_pct=_pct(len(now), len(ly)),
                    median_aed_sqm=_r(now.ppsm.median(), 0), price_vs_last_year_pct=_pct(now.ppsm.median(), ly.ppsm.median()),
                    offplan_share_pct=_r(100 * (now.reg == "Off-Plan Properties").mean(), 0))

    dubai3 = dict(window(t, 3), months=f"{last - 2} to {last}", compared_with=f"{last - 14} to {last - 12}")
    eng = []
    for aid, a in areas.items():
        for d in a["dld_areas"]:
            eng.append(dict(window(t[t.area == d], 3), dld_area=d, engine_area=a["name"]))
    lo = last - 2
    busiest = t[(t.m >= lo)].area.value_counts().head(LIMIT).index
    top = [dict(window(t[t.area == d], 3), dld_area=str(d)) for d in busiest]
    return dict(scope="Dubai flat sales registered with DLD (residential flats; mortgages and gifts excluded). The median price per sq m "
                      "moves with the mix of projects sold, not only with prices",
                months=months, last_3_months=dubai3, engine_areas=eng, busiest_areas_3_months=top,
                completeness="DLD registers sales within weeks: April 2026 had the same count (11,277 vs 11,261) in the 26 May "
                             "export as in the 1 Dec export. The newest month may still rise a little.")


# ------------------------------------------------------------------ Today
def _verdicts(B, areas):
    V = {}
    for aid, a in areas.items():
        f = f"{B}/{a['out'].replace('-scores.csv', '-map.geojson')}"
        if os.path.exists(f):
            for ft in json.load(open(f))["features"]:
                p = ft["properties"]
                V[p["engine_building_key"]] = (p.get("verdict_en", ""), p.get("verdict_ar", ""))
    return V


def compare_date(B, cfg):
    """the latest quarter end before the data date that the Forward panel holds"""
    P = pd.read_parquet(f"{B}/data/cache/forward_panel.parquet", columns=["T"])
    end = pd.Timestamp(cfg["data"]["complete_to"])
    return max(d for d in pd.to_datetime(P["T"].unique()) if d < end)


def forward_at(B, at):
    """Forward scores at an earlier date, same settings (cached)"""
    from . import forward, notes
    from .run import FORWARD_COLS
    f = f"{B}/data/cache/forward_at_{at.date()}.parquet"
    if os.path.exists(f):
        return pd.read_parquet(f)
    P = pd.read_parquet(f"{B}/data/cache/forward_panel.parquet")
    names = forward.project_names(B)
    now, _, _ = forward.score_now_v2(P, at, names, B=B)
    now["name"] = now.pn.map(names)
    F = now[["pn", "name", "area_l"] + FORWARD_COLS].copy()
    F.to_parquet(f, index=False)
    return F


def today(B, cfg, areas):
    from .run import score
    prev = compare_date(B, cfg)
    Fp = forward_at(B, prev)
    V = _verdicts(B, areas)
    items, by_area = [], []
    for aid, a in areas.items():
        now = pd.read_csv(f"{B}/{a['out']}", dtype={"dld_project_no": str})
        then = score(B, aid, as_of=str(prev.date()), publish=False, record=False, quiet=True, forward=Fp)["table"]
        then = then.set_index("engine_building_key")
        now = now.set_index("engine_building_key")
        k = now.index.intersection(then.index)
        n, p = now.loc[k], then.loc[k]
        rk = lambda s: s.map({r: i for i, r in enumerate(ORDER)})
        notch = rk(p.rating) - rk(n.rating)          # + = upgrade
        shown_n, shown_p = n.market_atlas.notna(), p.market_atlas.notna()
        def add(kind, mask, frm, to, sort=None):
            ks = n.index[mask.fillna(False).values]
            if sort is not None:
                ks = sort[ks].abs().sort_values(ascending=False).index
            for key in ks:
                items.append(dict(kind=kind, area=a["name"], engine_building_key=key, name=str(n.at[key, "name"]),
                                  dld_project_no=str(n.at[key, "dld_project_no"]), was=frm(key), now=to(key),
                                  market_atlas_was=_r(p.at[key, "market_atlas"]), market_atlas_now=_r(n.at[key, "market_atlas"]),
                                  verdict_en=V.get(key, ("", ""))[0], verdict_ar=V.get(key, ("", ""))[1]))
        r_was, r_now = (lambda c: (lambda key: p.at[key, c])), (lambda c: (lambda key: n.at[key, c]))
        add("rating_up", notch > 0, r_was("rating"), r_now("rating"), notch)
        add("rating_down", notch < 0, r_was("rating"), r_now("rating"), notch)
        add("new_buy", (n.timing == "Buy") & (p.timing != "Buy") & shown_p, r_was("timing"), r_now("timing"))
        add("buy_dropped", (p.timing == "Buy") & (n.timing != "Buy"), r_was("timing"), r_now("timing"))
        add("newly_severe", (n.risk == "Severe") & (p.risk != "Severe"), r_was("risk"), r_now("risk"))
        add("newly_scored", shown_n & ~shown_p, lambda key: "pending", r_now("rating"))
        by_area.append(dict(area=a["name"], scored_now=int(shown_n.sum()), scored_then=int(shown_p.sum()),
                            rating_up=int((notch > 0).sum()), rating_down=int((notch < 0).sum()),
                            buy_now=int((n.timing == "Buy").sum()), buy_then=int((p.timing == "Buy").sum()),
                            wait_now=int((n.timing == "Wait").sum()), wait_then=int((p.timing == "Wait").sum()),
                            severe_now=int((n.risk == "Severe").sum()), severe_then=int((p.risk == "Severe").sum()),
                            median_market_atlas_now=_r(n.market_atlas.median()), median_market_atlas_then=_r(p.market_atlas.median())))
    I = pd.DataFrame(items)
    counts = I.kind.value_counts().to_dict() if len(I) else {}
    shown = []
    for kind in ["rating_up", "rating_down", "new_buy", "buy_dropped", "newly_severe", "newly_scored"]:
        shown += [r for r in items if r["kind"] == kind][:LIMIT]
    return dict(compared_with=str(prev.date()),
                basis="Both dates are scored with today's engine settings and the same DLD data, so a change here comes from "
                      "the market, not from the engine. Handover inspections in the area packs may be newer than the earlier date.",
                by_area=by_area, counts=counts, items=shown, items_note=f"up to {LIMIT} per kind; counts give the full numbers")


# ------------------------------------------------------------------ Tomorrow
def tomorrow(B, cfg, areas):
    end = pd.Timestamp(cfg["data"]["complete_to"])
    F = pd.read_csv(f"{B}/out/forward_scores.csv")
    S = F[F.forward_conf_pct >= 20]
    keep = ["pn", "name", "area_l", "forward_score", "forward_vs_area_pct", "forward_low_pct", "forward_high_pct", "forward_conf_pct",
            "timing_learned", "verdict_en", "verdict_ar"]
    rec = lambda d: [{k: (None if pd.isna(v) else (int(v) if k == "pn" else v)) for k, v in r.items()} for r in d[keep].to_dict("records")]
    fwd = dict(projects=int(len(F)), shown=int(len(S)), buy=int((F.timing_learned == "Buy").sum()), wait=int((F.timing_learned == "Wait").sum()),
               leaders=rec(S.nlargest(LIMIT, "forward_score")), laggards=rec(S.nsmallest(LIMIT, "forward_score")),
               note="Forward Score: how likely a project is to beat its area's price change over the next 12 months. "
                    "Shown when confidence is 20% or more.")
    # handovers due in the next 6 months: engine areas (with the engine's late-handover risk)
    horizon = end + pd.DateOffset(months=6)
    due = []
    for aid, a in areas.items():
        act = pd.read_csv(f"{B}/{a['pack']}/full/Active projects.csv", dtype=str)
        act["pn"] = pd.to_numeric(act["DLD project number"], errors="coerce")
        act["filed"] = pd.to_datetime(act["Filed handover"], errors="coerce")
        sc = pd.read_csv(f"{B}/{a['out']}", dtype={"dld_project_no": str})
        sc["pn"] = pd.to_numeric(sc.dld_project_no, errors="coerce")
        risk = sc.dropna(subset=["pn"]).drop_duplicates("pn").set_index("pn")
        d = act[(act.filed > end) & (act.filed <= horizon)].drop_duplicates("pn")
        for _, r in d.iterrows():
            rk = risk.loc[r.pn] if r.pn in risk.index else None
            note = str(rk.risk_note) if rk is not None else ""
            m = re.search(r"(\d+)% chance of a late handover", note)
            due.append(dict(area=a["name"], dld_project_no=int(r.pn), name=r["Registered project"], filed_handover=str(r.filed.date()),
                            progress_pct=_r(pd.to_numeric(r["Progress pct"], errors="coerce"), 0), progress_date=r["Inspection date"],
                            risk=(str(rk.risk) if rk is not None and pd.notna(rk.risk) else None),
                            late_handover_chance_pct=int(m.group(1)) if m else None,
                            engine_building_key=(str(rk.engine_building_key) if rk is not None else None)))
    due.sort(key=lambda x: x["filed_handover"])
    reg = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False)
    reg["end"] = pd.to_datetime(reg.project_end_date, errors="coerce")
    reg["units"] = pd.to_numeric(reg.no_of_units, errors="coerce")
    rd = reg[(reg.end > end) & (reg.end <= horizon) & (reg.project_status.str.upper() == "ACTIVE")]
    dubai_due = dict(projects=int(len(rd)), units=int(rd.units.sum()),
                     by_month={str(k): int(v) for k, v in rd.groupby(rd.end.dt.to_period("M")).size().items()},
                     source="DLD project register, 6 Jul 2026 export: filed end dates as registered then")
    # new launches: first off-plan flat sale in the last 90 days
    t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "date", "sub", "reg", "area", "pn", "price"])
    t = t[(t.grp == "Sales") & t.pn.notna() & (t.date <= end)]
    first = t.groupby("pn").date.min()            # the project's first sale of any kind: a launch, not an old project's first flat
    lo = end - pd.Timedelta(days=90)
    new = first[first > lo].index
    w = t[t.pn.isin(new) & (t.date > lo) & (t["sub"] == "Flat") & (t.reg == "Off-Plan Properties")]
    from . import forward
    names = forward.project_names(B)
    g = w.groupby("pn").agg(area=("area", "first"), first_sale=("date", "min"), sales=("date", "size"), median_price=("price", "median"))
    g = g.sort_values("sales", ascending=False)
    eng_areas = {d: a["name"] for a in areas.values() for d in a["dld_areas"]}
    lst = [dict(dld_project_no=int(pn), name=names.get(pn, names.get(int(pn), "")), dld_area=str(r.area), engine_area=eng_areas.get(str(r.area)),
                first_sale=str(r.first_sale.date()), sales=int(r.sales), median_price_aed=_r(r.median_price, -3)) for pn, r in g.iterrows()]
    launches = dict(window=f"{(lo + pd.Timedelta(days=1)).date()} to {end.date()}", basis="projects whose first DLD sale of any kind falls in the window; their off-plan flat sales", projects=int(len(g)), sales=int(g.sales.sum()),
                    top=lst[:LIMIT], in_engine_areas=[x for x in lst if x["engine_area"]][:LIMIT])
    return dict(forward=fwd, handovers_engine_areas=due, handovers_dubai=dubai_due, launches=launches)


def build(B, cfg, areas, today_date=None):
    doc = dict(engine=str(cfg["version"]), data_as_of=str(cfg["data"]["complete_to"]),
               made=str((today_date or pd.Timestamp.today()).date()),
               note="Written by the Atlas Engine for the Desk. Every number comes from the engine's files or the DLD data behind them; "
                    "the Desk shows it as written.",
               yesterday=yesterday(B, cfg, areas), today=today(B, cfg, areas), tomorrow=tomorrow(B, cfg, areas))
    if cfg.get("life") and not os.path.exists(f"{B}/out/engine-life.json"):
        from . import life
        life.build(B, cfg)
    if cfg.get("phase"):
        from . import phase
        p = phase.build(B, cfg)
        doc["phase"] = {k: v for k, v in p.items() if k not in ("engine", "data_as_of")}
    if cfg.get("v3"):                         # Atlas Outlook, side by side with today's scores (decided 10 Dec 2026)
        from . import v3
        v3.forward_min5(B, cfg)
        v3.build(B, cfg, areas)
        o = v3.outlook_doc(B, cfg, areas)
        doc["outlook"] = {k: v for k, v in o.items() if k not in ("engine", "data_as_of")}
        od = f"{B}/out/v3/outlook-dubai.csv"
        if doc.get("phase") and os.path.exists(od):   # each area's Area score (phase reading, People, Life), for the Engine tab
            sc = pd.read_csv(od).dropna(subset=["area_score"]).groupby("area_l")["area_score"].first()
            for a in doc["phase"]["areas"]:
                v = sc.get(str(a["area"]).lower())
                a["area_score"] = None if v is None or pd.isna(v) else float(v)
        from . import money as _money_map
        _mm = _money_map.money_map(B, cfg["data"]["complete_to"], {x["area"].lower(): x["area"] for x in doc["phase"]["areas"]},
                                   {x["area"].lower() for x in doc["phase"]["areas"]})
        _mm.update(engine=str(cfg["version"]), data_as_of=str(cfg["data"]["complete_to"]))
        json.dump(_mm, open(f"{B}/out/engine-money.json", "w"), ensure_ascii=False, default=str, separators=(",", ":"))
        from . import graph, why
        graph.build(B, cfg, areas)
        why.build(B, cfg, areas)              # "why this score": each score's parts (out/engine-why.json)
        for a in doc["outlook"]["areas"]:          # the Desk shows each building's Life rank; its line stays in engine-outlook.json
            a["buildings"] = [{k: v for k, v in b.items() if k != "life_why"} for b in a["buildings"]]
    json.dump(doc, open(f"{B}/out/engine-today.json", "w"), ensure_ascii=False, default=str, separators=(",", ":"))
    return doc

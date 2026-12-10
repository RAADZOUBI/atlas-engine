"""Market phase and the phase reading (10 Dec 2026): out/engine-phase.json, and the `phase` block of engine-today.json

  python3 -m atlas_engine phase

Phase, Dubai-wide, for the calendar year to the data date (the rule tested on 10 Dec 2026):
  price  same-building change in median AED/m2 from last year to this year (all areas pooled; buildings with 5+ sales in both)
  sales  home sales this year to date against the same months last year
  Rising: price up, sales up | Peak: price up, sales down | Falling: price down, sales down | Bottom: price down, sales up
Phase reading, per DLD area with enough home sales this year: the 3-year price model learned on 2008-2020 and frozen
  (price level and momentum, one set of weights for rising years and one for falling years). Tested on 2021-2023: right in
  3 of 3 years, rank correlation +0.25; one model for all years was wrong (-0.41). See studies/gravity_layers_2026-12-10.
  Two readings are written: under the current phase, and if the phase turns.
Layers, as ranks among the same areas (0-100): People (holding, occupancy, renewals), holding, and yield (rent per m2 against
  price per m2). Labels come from single-signal tests: the People top third held up best in the 2015-2020 fall (4 of 5 years);
  the yield top third led the 2021-2023 rise and fell most in the 2015-2020 fall.
Each run is added to registry/phase_readings.csv, so the readings can be checked against what happens.
"""
import json, os
import numpy as np
import pandas as pd

RISING = ("Rising", "Peak")


def _r(x, n=1):
    return None if x is None or pd.isna(x) else round(float(x), n)


def _load(B, end):
    t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "date", "ptype", "usage", "reg", "area", "bname", "pn", "price", "size"])
    t = t[(t.date >= "2006-01-01") & (t.date <= end)].copy()
    t["year"] = t.date.dt.year
    names = t.groupby(t.area.str.strip().str.lower()).area.agg(lambda s: s.str.strip().value_counts().index[0])
    t["area"] = t.area.str.strip().str.lower()
    return t, names


def _phases(H, a1, end):
    """Dubai phase by calendar year; the current year runs to the data date and is compared with the same months."""
    dP = a1.groupby("year_k").apply(lambda d: np.average(d.lc, weights=d.w), include_groups=False)
    cnt = H.groupby("year").size().astype(float)
    ytd = H[H.date.dt.dayofyear <= end.dayofyear].groupby("year").size().astype(float)
    dV = np.log(cnt / cnt.shift(1))
    dV[end.year] = np.log(ytd[end.year] / ytd[end.year - 1])
    off = H.groupby("year").reg.apply(lambda s: (s == "Off-Plan Properties").mean())
    ph = pd.DataFrame({"dP": dP, "dV": dV, "offplan": off}).loc[2008:end.year]
    ph["phase"] = np.select([(ph.dP > 0) & (ph.dV > 0), ph.dP > 0, ph.dV <= 0], ["Rising", "Peak", "Falling"], "Bottom")
    return ph


def panel(B, end):
    """Area-year panel (the study's): signals for every DLD area and year to the data date, and the Dubai phases."""
    end = pd.Timestamp(end)
    t, names = _load(B, end)
    res = t[t.usage == "Residential"]
    H = res[(res.grp == "Sales") & res.ptype.isin(["Unit", "Villa"])].copy()
    S = H.copy()
    S["ppsm"] = S.price / S["size"]
    S = S[S.ppsm.between(1500, 150000) & S.pn.notna() & (S.bname.fillna("") != "")]
    S["bkey"] = S.pn.astype("Int64").astype(str) + "|" + S.bname.str.upper().str.strip()
    bm = S.groupby(["area", "bkey", "year"]).ppsm.agg(["median", "size"]).reset_index()
    bm = bm[bm["size"] >= 5]
    a1 = bm.merge(bm, on=["area", "bkey"], suffixes=("", "_k"))
    a1 = a1[a1.year_k == a1.year + 1].copy()
    a1["lc"] = np.log(a1["median_k"] / a1["median"]); a1["w"] = np.minimum(a1["size"], a1["size_k"])
    ph = _phases(H, a1, end)
    g = a1.groupby(["area", "year_k"]).apply(lambda d: pd.Series({"chg": np.average(d.lc, weights=d.w), "nb": len(d)}), include_groups=False)
    mom = g[g.nb >= 3].chg
    years = range(2008, end.year + 1)
    f = pd.DataFrame(index=pd.MultiIndex.from_product([sorted(S.area.unique()), years], names=["area", "year"]))
    ns = S.groupby(["area", "year"]).size()
    f["n_sales"] = ns
    f["price"] = S.groupby(["area", "year"]).ppsm.median()
    f["momentum"] = mom.reindex(f.index)
    p = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False)
    p["units"] = pd.to_numeric(p.no_of_units, errors="coerce")
    p["done"] = pd.to_datetime(p.completion_date.where(p.completion_date.notna(), p.project_end_date), errors="coerce")
    p["done"] = p.done.where(p.project_status.str.upper().isin(["FINISHED", "COMPLETED"]) | (p.done <= end))
    p["area"] = p.area_name_en.str.strip().str.lower()
    p = p[p.units > 0]
    cu = pd.concat({y: p[p.done <= pd.Timestamp(f"{y}-12-31")].groupby("area").units.sum() for y in years}, names=["year", "area"])
    cu = cu.swaplevel().reindex(f.index)
    r = pd.read_csv(f"{B}/data/dubai/rent_area_year.csv"); r["area"] = r.area.str.strip().str.lower()
    r = r.groupby(["area", "year"]).sum(numeric_only=True).reindex(f.index)
    f["completed_homes"] = cu
    f["renewal_share"] = r.renew / (r.new + r.renew)
    f["occupancy"] = (r.active_dec31 / cu).where(cu >= 200).clip(upper=1.5)
    ready = S[S.reg == "Existing Properties"].groupby(["area", "year"]).size().reindex(f.index).fillna(0)
    f["holding"] = -(ready / cu).where(cu >= 200)
    f["rent_ppsm"] = (r.rent_sum / r.area_sum).where((r.n_rent >= 100) & (r.area_sum > 0))
    f["yield"] = f.rent_ppsm / f.price
    return f, ph, names


def build(B, cfg, write=True):
    P = cfg["phase"]
    end = pd.Timestamp(cfg["data"]["complete_to"])
    f, ph, names = panel(B, end)
    y = end.year
    cur = f.xs(y, level="year")
    cur = cur[cur.n_sales >= P["min_sales"]].copy()
    lo, hi = P["yield_pct_range"]
    bad = cur["yield"].notna() & ~cur["yield"].between(lo / 100, hi / 100)
    cur.loc[bad, ["yield", "rent_ppsm"]] = np.nan          # the area rent table mixes in offices and warehouses: such areas get no yield
    rk = lambda c: cur[c].rank(pct=True)
    now = ph.loc[y]
    up = now.phase in RISING
    W = {True: P["weights_up"], False: P["weights_down"]}
    PR, MO = rk("price"), rk("momentum").fillna(0.5)
    fit = lambda w: w["const"] + w["price"] * PR + w["momentum"] * MO
    cur["reading_now"] = (fit(W[up]).rank(pct=True) * 100).round()
    cur["reading_if_turns"] = (fit(W[not up]).rank(pct=True) * 100).round()
    lay = {"holding": rk("holding"), "occupancy": rk("occupancy"), "renewals": rk("renewal_share")}
    cur["people"] = (pd.concat(lay, axis=1).mean(axis=1, skipna=True).rank(pct=True) * 100).round()
    cur["holding_rank"] = (lay["holding"] * 100).round()
    # the parts, kept for "why this score": the two ranks the reading is read from, and the other two People ranks
    cur["price_rank"], cur["momentum_rank"], cur["momentum_read"] = 100 * PR, 100 * MO, cur.momentum.notna()
    cur["occupancy_rank"], cur["renewals_rank"] = 100 * lay["occupancy"], 100 * lay["renewals"]
    cur["yield_rank"] = (rk("yield") * 100).round()
    cur = cur.sort_values("reading_now", ascending=False)
    SA = supply_ahead(B, end)
    cur["supply_pct"] = SA.supply_pct.reindex(cur.index)
    cur["units_due_5y"] = SA.due_5y.reindex(cur.index)
    cur["supply_rank"] = (cur.supply_pct.rank(pct=True) * 100).round()
    lf = {}
    if os.path.exists(f"{B}/out/engine-life.json"):          # Life Gravity per area (atlas_engine/life.py)
        lf = {r["area"]: r for r in json.load(open(f"{B}/out/engine-life.json"))["areas"]}
    rows = []
    for a, v in cur.iterrows():
        labels = []
        if v.people >= 67:
            labels.append("held_up_in_last_fall")
        L = lf.get(names.get(a, a), {})
        if L.get("life") is not None and L["life"] >= 67:
            labels.append("high_life")
        if pd.notna(v.supply_rank) and v.supply_rank >= 67:
            labels.append("heavy_supply_ahead")
        if v.yield_rank >= 67:
            labels.append("led_last_rise" if up else "fell_most_in_last_fall")
            if up:
                labels.append("fell_most_in_last_fall")
        rows.append(dict(area=names.get(a, a), home_sales_ytd=int(v.n_sales), price_aed_sqm=_r(v.price, 0),
                         momentum_pct=_r(100 * (np.exp(v.momentum) - 1)) if pd.notna(v.momentum) else None,
                         rent_aed_sqm=_r(v.rent_ppsm, 0), yield_pct=_r(100 * v["yield"], 2) if pd.notna(v["yield"]) else None,
                         reading_now=_r(v.reading_now, 0), reading_if_turns=_r(v.reading_if_turns, 0),
                         people=_r(v.people, 0), holding=_r(v.holding_rank, 0), yield_rank=_r(v.yield_rank, 0),
                         life=L.get("life"), arrivals=L.get("arrivals"), life_why=L.get("why"),
                         supply_pct=_r(v.supply_pct, 0), units_due_5y=None if pd.isna(v.units_due_5y) else int(v.units_due_5y),
                         supply_rank=_r(v.supply_rank, 0), labels=labels,
                         parts=dict(price_rank=_r(v.price_rank, 2), momentum_rank=_r(v.momentum_rank, 2), momentum_read=bool(v.momentum_read),
                                    occupancy_rank=_r(v.occupancy_rank, 0), renewals_rank=_r(v.renewals_rank, 0))))
    hist = [dict(year=int(i), phase=v.phase, price_change_pct=_r(100 * (np.exp(v.dP) - 1)), sales_change_pct=_r(100 * (np.exp(v.dV) - 1)),
                 offplan_share_pct=_r(100 * v.offplan, 0), to_date=str(end.date()) if i == y else None) for i, v in ph.iterrows()]
    H3 = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "date", "ptype", "usage"])
    H3 = H3[(H3.usage == "Residential") & (H3.grp == "Sales") & H3.ptype.isin(["Unit", "Villa"])]
    m0 = (end - pd.DateOffset(months=3)).normalize()
    last3 = ((H3.date > m0) & (H3.date <= end)).sum()
    prev3 = ((H3.date > m0 - pd.DateOffset(years=1)) & (H3.date <= end - pd.DateOffset(years=1))).sum()
    doc = dict(
        engine=str(cfg["version"]), data_as_of=str(end.date()),
        now=dict(phase=now.phase, side="rising" if up else "falling", year=y, to_date=str(end.date()),
                 price_change_pct=_r(100 * (np.exp(now.dP) - 1)), sales_change_pct=_r(100 * (np.exp(now.dV) - 1)),
                 offplan_share_pct=_r(100 * now.offplan, 0),
                 last_3_months=dict(months=f"{(m0 + pd.Timedelta(days=1)).date()} to {end.date()}", home_sales=int(last3),
                                    vs_last_year_pct=_r(100 * (last3 / prev3 - 1)) if prev3 else None),
                 if_turns="Falling" if up else "Rising"),
        rule=("Each year: price = same-building change in median AED/m2 against last year (Dubai, all areas); sales = home sales "
              "against the same months last year. Rising: both up. Peak: price up, sales down. Falling: both down. Bottom: price "
              "down, sales up. Rising and Peak use the rising-market reading; Falling and Bottom the falling-market one."),
        history=hist,
        model=dict(name=P["model"], horizon_years=3, weights_rising=P["weights_up"], weights_falling=P["weights_down"],
                   tested=P["tested"], study=P["study"]),
        reading=("Where the area should rank among these areas for price change over the next 3 years, 0 to 100 (100 = best), "
                 "from its price level and last year's same-building price change. In a rising market cheaper areas with momentum "
                 "led; in a falling market expensive, established areas held."),
        layers=("Ranks among the same areas, 0 to 100. People: holding (few resales of ready homes per finished home), occupancy "
                "(leases per finished home) and renewals. Yield: rent per m2 against sale price per m2."),
        life=("Life: what a resident can reach from home (shops, cafes, chain brands, parks, beach, metro, destinations, schools "
              "and clinics), ranked among these areas, 0-100. Arrivals: new places and chains against two years earlier. "
              "From OpenStreetMap; see engine-life.json."),
        supply=("Supply ahead: homes due within 5 years against homes already finished, from the DLD project register, "
                "weighted by how soon (years 1-2 in full, 3-4 at half, year 5 at a quarter). A warning, not part of the "
                "reading: it cannot be back-tested fairly, because the register keeps only projects that went ahead."),
        labels={"heavy_supply_ahead": "Supply ahead in the top third of these areas: more homes coming against homes built",
                "high_life": "Life in the top third: such areas held value best in the 2018-2020 falls (3 of 3 years)",
                "held_up_in_last_fall": "People in the top third: such areas lost least in the 2015-2020 fall (4 of 5 years)",
                "led_last_rise": "Yield in the top third: such areas led the 2021-2023 rise",
                "fell_most_in_last_fall": "Yield in the top third: such areas fell most in the 2015-2020 fall (0 of 5 years held)"},
        areas=rows,
        notes=[f"Areas with {P['min_sales']}+ home sales this year to {end.date()} ({len(rows)} areas). Momentum is the same-building "
               "change in median AED/m2 from last year; areas without enough repeat buildings are read as middling.",
               f"Rents come from the Dubai area rent table, which mixes in offices and warehouses; areas whose yield falls outside "
               f"{lo}-{hi}% get none ({int(bad.sum())} this run). This year's rents are a part year. A homes-only rent table from the "
               "Ejari export will replace it.",
               "Only one past fall (2015-2020) has enough data to test; 2008-2011 is too thin.",
               "The model is fixed. Each run is recorded in registry/phase_readings.csv and will be checked against what happens."])
    if write:
        os.makedirs(f"{B}/out", exist_ok=True)
        json.dump(doc, open(f"{B}/out/engine-phase.json", "w"), indent=1, ensure_ascii=False, default=str)
        record(B, doc)
    return doc


def record(B, doc):
    """Add this run's readings to the live record (one set per data date; a rerun on the same date replaces it)."""
    f = f"{B}/registry/phase_readings.csv"
    new = pd.DataFrame([dict(as_of=doc["data_as_of"], phase=doc["now"]["phase"], area=a["area"], reading_now=a["reading_now"],
                             reading_if_turns=a["reading_if_turns"], people=a["people"], holding=a["holding"], yield_rank=a["yield_rank"],
                             life=a.get("life"), arrivals=a.get("arrivals"), supply_pct=a.get("supply_pct"),
                             price_aed_sqm=a["price_aed_sqm"], momentum_pct=a["momentum_pct"]) for a in doc["areas"]])
    if os.path.exists(f):
        old = pd.read_csv(f)
        new = pd.concat([old[old.as_of != doc["data_as_of"]], new], ignore_index=True)
    new.to_csv(f, index=False)

def supply_ahead(B, end, weights=((2, 1.0), (4, 0.5), (5, 0.25))):
    """Homes due within 5 years per DLD area from the project register, weighted by how soon (years 1-2 in full, 3-4
    at half, year 5 at a quarter; overdue projects count as year 1; no due date as year 3), against homes finished."""
    p = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False)
    p["units"] = pd.to_numeric(p.no_of_units, errors="coerce")
    p = p[p.units > 0].copy()
    p["area"] = p.area_name_en.str.strip().str.lower()
    st = p.project_status.str.upper().fillna("")
    due = pd.to_datetime(p.project_end_date.where(p.project_end_date.notna(), p.completion_date), errors="coerce")
    done = st.isin(["FINISHED", "COMPLETED"])
    fin = done & (due.isna() | (due <= end)) | (done & due.notna())
    yrs = ((due - end).dt.days / 365.25).where(due.notna(), 2.5).clip(lower=0.5)
    w = np.select([yrs <= a for a, _ in weights], [b for _, b in weights], 0.0)
    w = np.where(st == "FRIEZED", 0.25 * w, w)
    p["due_w"] = np.where(~done, p.units * w, 0.0)
    p["due_5y"] = np.where(~done & (yrs <= 5), p.units, 0.0)
    p["finished"] = np.where(done, p.units, 0.0)
    g = p.groupby("area")[["due_w", "due_5y", "finished"]].sum()
    g["supply_pct"] = (100 * g.due_w / g.finished).where(g.finished >= 200)
    return g

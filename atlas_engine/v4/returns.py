"""Engine v4 Return: what an owner earns over 3 years, for every DLD project (building) in Dubai, as of the data date.

Tested in studies/return_buildings_2026-12-11 (2,587 projects; weights fitted 2010-2017, tested 2021-2023: Return net of
price level and momentum +0.15 a year, right in 3/3 years; the top fifth earned 67-82% over 3 years against 40-60%).

Tested score's weights and calibration are read from the study's outputs (frozen at the test).
For each project, the last 12 months to the data date:
  rent part   3 x gross yield (same-project new-lease rent per m2 / sale price per m2, pulled towards the area when thin),
              counting only the years after handover for projects not yet finished;
  score       the tested model: project yield, area yield, the area's phase reading, price discount against the area
              (ranks among projects, frozen weights);
  edge        the score's decile turned into the Return it has delivered against the year's middle project
              (median and the middle half of the outcomes, 2010-2023), so it reads in % and with a range;
  confidence  High: own yield with 20+ sales and 30+ new leases; Medium: own yield; Low: yield borrowed from the area.
Service charges: the building's OA budget (latest year), else its area's median, else Dubai's (flagged as estimated);
net yield = gross yield - charge per m2 / sale price per m2; rent_part_net = net yield x rent years. The score stays the
tested model (gross yield): in 2021-2023 the net-yield version was only slightly better on Return net of price level and
momentum (2 of 3 years) and worse on raw (studies/net_return_2026-12-11). Not a market forecast: edges are against Dubai's middle.
"""
import json, os, numpy as np, pandas as pd

STUDY = "studies/return_buildings_2026-12-11.json"
PANEL = "/home/claude/study/return_buildings_panel.parquet"


def build(B, cfg, out="out/v4"):
    end = pd.Timestamp(cfg["data"]["complete_to"])
    start = end - pd.DateOffset(years=1)
    W = json.load(open(f"{B}/{STUDY}"))["weights"]
    t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "ptype", "usage", "date", "price", "size", "pn", "area", "bname", "reg"])
    t = t[(t.date > start) & (t.date <= end)]
    S = t[(t.usage == "Residential") & (t.grp == "Sales") & t.ptype.isin(["Unit", "Villa"]) & t.pn.notna()].copy()
    S["ppsm"] = S.price / S["size"]
    S = S[S.ppsm.between(1500, 150000)]
    S["area"] = S.area.astype(str).str.strip().str.lower()
    S["pn"] = S.pn.astype("int64")
    R = pd.read_parquet(f"{B}/data/v4/store/rent_all.parquet", columns=["area", "start", "reg", "psm", "ok_rent", "project_no", "project"])
    R = R[R.ok_rent & (R.reg == 1) & R.project_no.notna() & (R.start > start) & (R.start <= end)].copy()
    R["area"] = R.area.astype(str).str.strip().str.lower()
    R["pn"] = R.project_no.astype("int64")
    sp = S.groupby("pn").agg(area=("area", "first"), building=("bname", lambda s: s.dropna().astype(str).str.strip().mode().iloc[0] if s.notna().any() else ""),
                             sp=("ppsm", "median"), ns=("ppsm", "size"), offplan_share=("reg", lambda s: float((s == "Off-Plan Properties").mean())))
    rp = R.groupby("pn").agg(rp=("psm", "median"), nr=("psm", "size"), rent_project=("project", "first"))
    p = sp.join(rp, how="outer")
    p["area"] = p.area.fillna(R.groupby("pn").area.first())
    ap = S.groupby("area").ppsm.median()
    p["area_sp"] = p.area.map(ap)
    own = (p.rp / p.sp).where((p.ns >= 5) & (p.nr >= 10) & (p.rp / p.sp).between(0.01, 0.2))
    p["y_own"] = own
    ay = p.dropna(subset=["y_own"]).groupby("area").apply(lambda d: np.average(d.y_own, weights=d.nr), include_groups=False)
    p["y_area"] = p.area.map(ay)
    n = np.minimum(p.ns.fillna(0), p.nr.fillna(0))
    p["yield"] = np.where(p.y_own.notna(), (n * p.y_own + 10 * p.y_area) / (n + 10), p.y_area)
    p["premium"] = p.sp / p.area_sp
    # handover: the DLD project register
    pr = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False)
    pr["pn"] = pd.to_numeric(pr.project_number, errors="coerce")
    pr = pr.dropna(subset=["pn"]).drop_duplicates("pn", keep="last").set_index(pr.dropna(subset=["pn"]).drop_duplicates("pn", keep="last").pn.astype("int64"))
    done = pd.to_datetime(pr.completion_date.where(pr.completion_date.notna(), pr.project_end_date), errors="coerce")
    finished = pr.project_status.str.upper().isin(["FINISHED", "COMPLETED"])
    p["status"] = pr.project_status.reindex(p.index)
    dn = pd.DataFrame(json.load(open(f"{B}/data/dld/developers_2026-12-01.json")))
    dn["num"] = pd.to_numeric(dn.developer_number, errors="coerce")
    en = dn.dropna(subset=["num"]).drop_duplicates("num").set_index("num").developer_name_en.str.title()
    p["developer"] = pd.to_numeric(pr.developer_number.reindex(p.index), errors="coerce").map(en).fillna(pr.developer_name.reindex(p.index))
    p["project_name"] = pr.project_name.reindex(p.index)
    p["handover"] = done.reindex(p.index)
    RA = pd.read_parquet(f"{B}/data/v4/store/rent_all.parquet", columns=["project_no", "home", "start"])
    leased = set(RA[RA.home & RA.project_no.notna() & (RA.start <= end)].project_no.astype("int64").unique())
    has_lease = pd.Series(p.index.isin(leased), index=p.index)
    fin = finished.reindex(p.index).fillna(False).astype(bool)
    yrs_to = ((p.handover - end).dt.days / 365.25).clip(lower=0)
    yrs_to = pd.Series(np.where(has_lease | fin, 0.0, yrs_to), index=p.index)
    p["years_to_handover"] = yrs_to
    p["rent_years"] = (3 - yrs_to).clip(0, 3).fillna(0.0)          # no lease, no handover date: no rent counted
    p["rent_part"] = p["yield"] * p.rent_years
    # service charges (OA budgets, latest year per building); buildings without their own: the area's median, then Dubai's
    C = pd.read_parquet(f"{B}/data/v4/store/charges.parquet").sort_values("budget_year").drop_duplicates("project_number", keep="last").set_index("project_number")
    p["charge_aed_m2"] = C.charge_aed_m2.reindex(p.index)
    p["charge_year"] = C.budget_year.reindex(p.index)
    area_ch = p.dropna(subset=["charge_aed_m2"]).groupby("area").charge_aed_m2.median()
    own_ch = p.charge_aed_m2.notna()
    p["charge_aed_m2"] = p.charge_aed_m2.fillna(p.area.map(area_ch)).fillna(float(C.charge_aed_m2.median()))
    p["charge_source"] = np.select([own_ch, p.area.isin(area_ch.index)], ["building's OA budget", "area median (estimated)"], "Dubai median (estimated)")
    price_for = p.sp.fillna(p.area_sp)
    p["charge_drag"] = p.charge_aed_m2 / price_for
    p["net_yield"] = p["yield"] - p.charge_drag
    p["rent_part_net"] = p.net_yield * p.rent_years
    # the area's phase reading now
    from .. import phase as PH
    fa, ph, _ = PH.panel(B, end)
    fa = fa.reset_index(); fa["area"] = fa.area.astype(str).str.strip().str.lower()
    cur = fa[(fa.year == end.year) & (fa.n_sales >= cfg["phase"]["min_sales"])].set_index("area")
    up = str(ph.loc[end.year].phase) in PH.RISING
    w = cfg["phase"]["weights_up" if up else "weights_down"]
    rkc = lambda c: cur[c].rank(pct=True)
    cur["reading"] = w["const"] + w["price"] * rkc("price") + w["momentum"] * rkc("momentum").fillna(0.5)
    p["reading_v"] = p.area.map(cur.reading)
    # score with the frozen weights, on ranks among the projects scored now
    q = p[p.ns.fillna(0) >= 5].copy() if (p.ns.fillna(0) >= 5).sum() >= 50 else p.copy()
    rk = lambda s: s.rank(pct=True)
    feats = dict(YIELD_P=rk(p["yield"]), YIELD_A=rk(p.y_area), READING=rk(p.reading_v), PREMIUM=1 - rk(p.premium))
    F = pd.DataFrame(feats).fillna(0.5)
    p["score_raw"] = W["const"] + sum(W[k] * F[k] for k in feats)
    p["return_score"] = (p.score_raw.rank(pct=True) * 100).round()
    # the score's decile -> Return delivered against the year's middle project (history: the study's panel)
    H = pd.read_parquet(f"{B}/{PANEL}" if not PANEL.startswith("/") else PANEL)
    H = H.dropna(subset=["MODEL", "R3"]).copy()
    H["dec"] = H.groupby(level=1).MODEL.transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    H["excess"] = H.R3 - H.groupby(level=1).R3.transform("median")
    cal = H.groupby("dec").excess.describe(percentiles=[.25, .5, .75])[["25%", "50%", "75%", "count"]]
    p["dec"] = np.minimum((p.return_score.fillna(50) / 10).astype(int), 9)
    p["edge_3y"] = p.dec.map(cal["50%"])
    p["edge_low"], p["edge_high"] = p.dec.map(cal["25%"]), p.dec.map(cal["75%"])
    p["confidence"] = np.select([p.y_own.notna() & (p.ns >= 20) & (p.nr >= 30), p.y_own.notna()], ["High", "Medium"], "Low")
    # off-plan projects get the off-plan model (tested on its own); ready buildings are ranked among ready buildings only
    from . import offplan
    O, cal_off = offplan.build(B, cfg)
    is_off = p.index.isin(O.index)
    p["model"] = np.where(is_off, "off-plan", "ready")
    rd = ~is_off
    p.loc[rd, "return_score"] = (p.loc[rd, "score_raw"].rank(pct=True) * 100).round()
    d_r = np.minimum((p.loc[rd, "return_score"].fillna(50) / 10).astype(int), 9)
    p.loc[rd, "edge_3y"], p.loc[rd, "edge_low"], p.loc[rd, "edge_high"] = d_r.map(cal["50%"]), d_r.map(cal["25%"]), d_r.map(cal["75%"])
    for c in ("return_score", "edge_3y", "edge_low", "edge_high", "confidence"):
        p.loc[is_off, c] = O[c].reindex(p.index[is_off]).values
    for c in ("dev_track", "dev_projects_handed_over", "discount", "pipeline", "off_aed_m2", "off_sales_12m", "area_ready_aed_m2"):
        p[c] = O[c].reindex(p.index)
    p.loc[is_off & p.developer.isna(), "developer"] = O.developer.reindex(p.index[is_off & p.developer.isna()]).values
    p["note"] = np.select([~has_lease & p.years_to_handover.isna(), ~has_lease, p.y_own.isna()],
                          ["off-plan, handover date not in the register: no rent counted; yield from the area",
                           "off-plan: rent counted from handover; yield from the area", "few sales or leases: yield mostly from the area"], "")
    keep = p[(p.ns.fillna(0) >= 3) | (p.nr.fillna(0) >= 10)].copy()
    keep = keep[keep["yield"].notna() | (keep.model == "off-plan")]
    cols = ["area", "building", "project_name", "developer", "status", "handover", "years_to_handover", "ns", "sp", "nr", "rp", "y_own", "y_area",
            "yield", "charge_aed_m2", "charge_year", "charge_source", "charge_drag", "net_yield", "rent_years", "rent_part", "rent_part_net", "premium", "reading_v", "model", "return_score", "edge_3y", "edge_low", "edge_high", "confidence", "note", "offplan_share", "dev_track", "dev_projects_handed_over", "discount", "pipeline", "off_aed_m2", "off_sales_12m", "area_ready_aed_m2"]
    keep = keep[cols].rename(columns=dict(ns="sales_12m", sp="sale_aed_m2", nr="new_leases_12m", rp="rent_aed_m2_yr", y_own="yield_own",
                                         y_area="yield_area", reading_v="area_reading"))
    keep.index.name = "project_number"
    os.makedirs(f"{B}/{out}", exist_ok=True)
    keep.sort_values("return_score", ascending=False).to_csv(f"{B}/{out}/return_projects.csv", float_format="%.4f")
    summ = dict(as_of=str(end.date()), projects=int(len(keep)), models=keep.model.value_counts().to_dict(),
                confidence={m: keep[keep.model == m].confidence.value_counts().to_dict() for m in ("ready", "off-plan")},
                offplan_calibration=cal_off,
                median_yield=round(float(keep["yield"].median()), 4), median_net_yield=round(float(keep["net_yield"].median()), 4),
                charges=keep.charge_source.value_counts().to_dict(), calibration={int(k): {c: round(float(v), 3) for c, v in r.items()} for k, r in cal.iterrows()},
                weights=W, phase=str(ph.loc[end.year].phase))
    json.dump(summ, open(f"{B}/{out}/return_summary.json", "w"), indent=1, default=str)
    return keep, summ

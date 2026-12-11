"""Engine v4 off-plan Return: what an off-plan buyer earns over 3 years, for every project selling off-plan now.

Tested in studies/offplan_return_2026-12-11 (2,439 projects; weights fitted 2010-2017, tested 2021-2023): Return net of the
area's price level +0.36 a year, right in 3/3 years; the top fifth earned 52-79% over 3 years against 27-49% for the rest.
The discount signal passed a split check (signal and starting price from different sales: +0.27 in the test years, not noise).

Per project with 5+ off-plan home sales in the last 12 months:
  dev_track   the developer's earlier handed-over projects: price 12 months after handover against the launch year's
              off-plan price (mean log uplift, pulled to Dubai's median 7% with 3 projects' weight)
  discount    off-plan price per m2 against the area's ready price (last 12 months)
  area_yield  the area's ready-home yield; reading: the area's phase reading; pipeline: homes under construction per
              completed home in the area; late: months since the project's first off-plan sale
  score       the tested model (frozen weights) on ranks among the projects scored now; edge_3y: the score's decile turned
              into the Return it delivered against the year's middle project (median, middle half), 2010-2023
  confidence  High: 20+ off-plan sales and a developer with 3+ handed-over projects; Medium: 5+ sales; Low otherwise
"""
import json, numpy as np, pandas as pd

STUDY = "studies/offplan_return_2026-12-11.json"
PANEL = "/home/claude/study/offplan_return_panel.parquet"
UPLIFT = "/home/claude/study/offplan_dev_uplift.parquet"


def build(B, cfg):
    end = pd.Timestamp(cfg["data"]["complete_to"]); start = end - pd.DateOffset(years=1)
    W = json.load(open(f"{B}/{STUDY}"))["weights"]
    t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "ptype", "usage", "date", "price", "size", "pn", "area", "reg", "bname"])
    t = t[t.date <= end]
    S = t[(t.usage == "Residential") & (t.grp == "Sales") & t.ptype.isin(["Unit", "Villa"]) & t.pn.notna()].copy()
    S["ppsm"] = S.price / S["size"]; S = S[S.ppsm.between(1500, 150000)]
    S["area"] = S.area.astype(str).str.strip().str.lower(); S["pn"] = S.pn.astype("int64")
    S["off"] = S.reg.astype(str) == "Off-Plan Properties"
    first_off = S[S.off].groupby("pn").date.min()
    handover = S[~S.off].groupby("pn").date.min()
    now = S[S.date > start]
    O = now[now.off].groupby("pn").agg(area=("area", "first"), off_aed_m2=("ppsm", "median"), off_sales_12m=("ppsm", "size"),
                                       building=("bname", lambda s: s.dropna().astype(str).str.strip().mode().iloc[0] if s.notna().any() else ""))
    O = O[O.off_sales_12m >= 5]
    O = O[~O.index.isin(handover[handover <= end - pd.DateOffset(months=6)].index)]      # still selling off-plan, not handed over long ago
    reg = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False)
    reg["pn"] = pd.to_numeric(reg.project_number, errors="coerce"); reg = reg.dropna(subset=["pn"]).drop_duplicates("pn")
    reg["pn"] = reg.pn.astype("int64"); reg = reg.set_index("pn")
    U = pd.read_parquet(UPLIFT)
    g_mean = float(U.uplift.median())
    dt = U.groupby("dev").uplift.agg(["mean", "size"])
    dn = pd.DataFrame(json.load(open(f"{B}/data/dld/developers_2026-12-01.json")))
    dn["num"] = pd.to_numeric(dn.developer_number, errors="coerce")
    en = dn.dropna(subset=["num"]).drop_duplicates("num").set_index("num").developer_name_en.str.title()
    O["developer"] = pd.to_numeric(reg.developer_number.reindex(O.index), errors="coerce").map(en).fillna(reg.developer_name.reindex(O.index))
    dv = reg.developer_number.reindex(O.index)
    O["dev_projects_handed_over"] = dv.map(dt["size"]).fillna(0).astype(int)
    O["dev_track"] = ((O.dev_projects_handed_over * dv.map(dt["mean"]).fillna(0) + 3 * g_mean) / (O.dev_projects_handed_over + 3))
    ready = now[~now.off].groupby("area").ppsm.agg(["median", "size"]); ready = ready[ready["size"] >= 20]["median"]
    O["area_ready_aed_m2"] = O.area.map(ready)
    O["discount"] = O.off_aed_m2 / O.area_ready_aed_m2
    R = pd.read_parquet(f"{B}/data/v4/store/rent_all.parquet", columns=["area", "start", "reg", "psm", "ok_rent"])
    R = R[R.ok_rent & (R.reg == 1) & (R.start > start) & (R.start <= end)]
    rent = R.assign(area=R.area.astype(str).str.strip().str.lower()).groupby("area").psm.median()
    O["area_yield"] = (O.area.map(rent) / O.area_ready_aed_m2).where(lambda s: s.between(0.02, 0.2))
    units = pd.to_numeric(reg.no_of_units, errors="coerce"); started = pd.to_datetime(reg.project_start_date, errors="coerce")
    area_of = S.groupby("pn").area.first()
    done = handover[handover <= end].index
    uc = units[(started <= end) & ~units.index.isin(done)].groupby(area_of.reindex(units.index)).sum()
    cu = units[units.index.isin(done)].groupby(area_of.reindex(units.index)).sum()
    O["pipeline"] = O.area.map((uc / cu.where(cu >= 200)).dropna())
    O["months_since_launch"] = (end - O.index.map(first_off)).days / 30.44
    from .. import phase as PH
    fa, ph, _ = PH.panel(B, end)
    fa = fa.reset_index(); fa["area"] = fa.area.astype(str).str.strip().str.lower()
    cur = fa[(fa.year == end.year) & (fa.n_sales >= cfg["phase"]["min_sales"])].set_index("area")
    w = cfg["phase"]["weights_up" if str(ph.loc[end.year].phase) in PH.RISING else "weights_down"]
    cur["reading"] = w["const"] + w["price"] * cur.price.rank(pct=True) + w["momentum"] * cur.momentum.rank(pct=True).fillna(0.5)
    O["area_reading"] = O.area.map(cur.reading)
    rk = lambda s: s.rank(pct=True)
    F = pd.DataFrame(dict(DEV_TRACK=rk(O.dev_track), DISCOUNT=1 - rk(O.discount), AREA_YIELD=rk(O.area_yield), READING=rk(O.area_reading),
                          PIPELINE=1 - rk(O.pipeline), LATE=1 - rk(O.months_since_launch))).fillna(0.5)
    O["score_raw"] = W["const"] + sum(W[k] * F[k] for k in F.columns)
    O["return_score"] = (O.score_raw.rank(pct=True) * 100).round()
    H = pd.read_parquet(PANEL).dropna(subset=["MODEL", "R3"]).copy()
    H["dec"] = H.groupby(level=1).MODEL.transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    H["excess"] = H.R3 - H.groupby(level=1).R3.transform("median")
    cal = H.groupby("dec").excess.describe(percentiles=[.25, .5, .75])[["25%", "50%", "75%"]]
    dec = np.minimum((O.return_score / 10).astype(int), 9)
    O["edge_3y"], O["edge_low"], O["edge_high"] = dec.map(cal["50%"]), dec.map(cal["25%"]), dec.map(cal["75%"])
    O["confidence"] = np.select([(O.off_sales_12m >= 20) & (O.dev_projects_handed_over >= 3), O.off_sales_12m >= 5], ["High", "Medium"], "Low")
    O.index.name = "project_number"
    return O, {int(k): {c: round(float(v), 3) for c, v in r.items()} for k, r in cal.iterrows()}

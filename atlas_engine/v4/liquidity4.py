"""Engine v4 Liquidity: how easily a building's homes sell, as of the data date; plus letting facts; and the combined file.

Tested in studies/liquidity_2026-12-11 (signs fixed before the run): a building's resale rate over the past 3 years ranked
its next 3 years at 0.57, 0.53 and 0.52 in 2021-2023 (its area alone: 0.39, 0.34, 0.28). In the 2014-2020 fall resales
dropped everywhere; the most liquid buildings kept about a quarter of their earlier rate and still sold more than the rest.
Liquidity did not go with Return in a steady direction, so it is shown on its own and not used in the Return score.

Per project:
  resale rate   ready resales ("Sell", existing homes; days with 10+ resales in one building left out as portfolio or
                stock transfers) per 100 homes a year, last 36 months (the tested measure) and last
                12 months; homes from the DLD project register. Measured only for buildings handed over 2+ years ago
                (before that the developer is still selling its own stock) and with 20+ homes in the register.
  level         High / Medium / Low: thirds of the measured buildings on the 36-month rate; liquidity_score 0-100.
  area rate     the area's ready resales per home (homes handed over 2+ years ago), for every project, off-plan included
                (off-plan resales cannot be told apart from developer sales).
  slow years    the building's rate in 2016-2019, the slowest years of the last fall (buildings handed over by 2014).
  letting facts share of tenants renewing and the number of leases, last 12 months, from the Ejari leases that name the
                building (about 28% of leases do; shown with 30+ leases). Days to let or to sell cannot be measured.
  confidence    High: 30+ resales in 36 months; Medium: 10+; Low: fewer.
combine() writes out/v4/projects_v4.csv: Return, Value, Liquidity, Risk facts and the rating, one row per project.
"""
import json, numpy as np, pandas as pd


def build(B, cfg, out="out/v4"):
    asof = pd.Timestamp(cfg["data"]["complete_to"])
    m36, m12, m24 = asof - pd.DateOffset(months=36), asof - pd.DateOffset(months=12), asof - pd.DateOffset(months=24)
    P = pd.read_csv(f"{B}/{out}/return_projects.csv", usecols=["project_number", "area", "model"])
    P["project_number"] = P.project_number.astype("int64")

    t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "proc", "date", "ptype", "usage", "reg", "pn", "area"])
    t = t[(t.date <= asof) & (t.usage == "Residential") & (t.grp == "Sales") & t.ptype.isin(["Unit", "Villa"])]
    t["area"] = t.area.astype(str).str.strip().str.lower()
    sell = t[(t.proc == "Sell") & (t.reg == "Existing Properties")]
    bulk = sell.groupby([sell.pn.fillna(-1), sell.date]).date.transform("size") >= 10   # portfolio / stock transfers
    sell = sell[~(bulk & sell.pn.notna())]
    reg = pd.read_csv(f"{B}/" + cfg["data"].get("projects_register_v4", "data/dld/projects.csv"), dtype=str, low_memory=False)
    reg["pn"] = pd.to_numeric(reg.project_number, errors="coerce")
    reg = reg.dropna(subset=["pn"]).drop_duplicates("pn")
    reg["pn"] = reg.pn.astype("int64")
    reg = reg.set_index("pn")
    units = pd.to_numeric(reg.no_of_units, errors="coerce").fillna(0) + pd.to_numeric(reg.no_of_villas, errors="coerce").fillna(0)
    reg_area = reg.area_name_en.astype(str).str.strip().str.lower()
    tp = t[t.pn.notna()].assign(pn=lambda d: d.pn.astype("int64"))
    first_ready = tp[tp.reg == "Existing Properties"].groupby("pn").date.min()

    sp = sell[sell.pn.notna()].assign(pn=lambda d: d.pn.astype("int64"))
    n36 = sp[sp.date > m36].groupby("pn").size()
    n12 = sp[sp.date > m12].groupby("pn").size()
    yr = sp.date.dt.year
    slow = sp[yr.between(2016, 2019)].groupby("pn").size() / 4

    pn = P.project_number
    u = pn.map(units)
    hv = pn.map(first_ready)
    measured = (u >= 20) & (hv <= m24) & (P.model == "ready")
    P["homes_in_register"] = u.astype("Int64")
    P["resales_36m"] = pn.map(n36).fillna(0).astype(int)
    P["resales_12m"] = pn.map(n12).fillna(0).astype(int)
    r36 = (P.resales_36m / 3 / u * 100)
    r12 = (P.resales_12m / u * 100)
    P["resale_rate_36m"] = r36.where(measured & (r36 <= 100)).round(2)
    P["resale_rate_12m"] = r12.where(P.resale_rate_36m.notna() & (r12 <= 100)).round(2)
    P["liquidity_score"] = (P.resale_rate_36m.rank(pct=True) * 100).round()
    P["liquidity_level"] = pd.cut(P.liquidity_score, [-1, 100 / 3, 200 / 3, 100], labels=["Low", "Medium", "High"]).astype(object).where(P.liquidity_score.notna(), "")
    P["liquidity_confidence"] = np.where(P.resale_rate_36m.isna(), "", np.where(P.resales_36m >= 30, "High", np.where(P.resales_36m >= 10, "Medium", "Low")))
    P["slow_years_rate_2016_19"] = (pn.map(slow).fillna(0) / u * 100).where(measured & (pn.map(first_ready) <= pd.Timestamp("2014-12-31"))).round(2)
    # area: resales in 12 months per home handed over 2+ years ago
    h = units[(first_ready.reindex(units.index) <= m24).values & (units >= 1).values]
    au = h.groupby(reg_area.reindex(h.index)).sum()
    au = au[au >= 500]
    a12 = sell[sell.date > m12].groupby("area").size()
    area_rate = (a12.reindex(au.index).fillna(0) / au * 100).where(lambda s: s <= 100)
    P["area_resale_rate_12m"] = P.area.map(area_rate).round(2)
    P["dubai_resale_rate_36m_median"] = round(float(P.resale_rate_36m.median()), 2)
    P["liquidity_note"] = np.where(P.resale_rate_36m.notna(), "",
                                   np.where(P.model == "off-plan", "off-plan: area figure only",
                                            np.where(u.isna() | (u < 20), "homes not in register: area figure only",
                                                     "handed over under 2 years ago: area figure only")))
    # letting facts from leases that name the building
    R = pd.read_parquet(f"{B}/data/v4/store/rent_all.parquet", columns=["start", "reg", "home", "project_no"])
    R = R[R.home & R.project_no.notna() & (R.start > m12) & (R.start <= asof)]
    lc = R.groupby(R.project_no.astype("int64")).reg.agg(leases="size", renew=lambda s: (s == 2).mean())
    P["leases_12m_named"] = pn.map(lc.leases).fillna(0).astype(int)
    P["renewal_share_12m"] = pn.map(lc.renew).where(P.leases_12m_named >= 30).round(3)

    cols = ["project_number", "homes_in_register", "resales_36m", "resales_12m", "resale_rate_36m", "resale_rate_12m",
            "liquidity_score", "liquidity_level", "liquidity_confidence", "slow_years_rate_2016_19", "area_resale_rate_12m",
            "dubai_resale_rate_36m_median", "liquidity_note", "leases_12m_named", "renewal_share_12m"]
    L = P[cols]
    L.to_csv(f"{B}/{out}/liquidity_projects.csv", index=False, float_format="%.4f")
    summ = dict(as_of=str(asof.date()), projects=len(L), measured=int(L.resale_rate_36m.notna().sum()),
                level=L.liquidity_level.replace("", "not measured").value_counts().to_dict(),
                confidence=L.liquidity_confidence.replace("", "not measured").value_counts().to_dict(),
                with_area_rate=int(L.area_resale_rate_12m.notna().sum()), with_slow_years=int(L.slow_years_rate_2016_19.notna().sum()),
                with_renewal_share=int(L.renewal_share_12m.notna().sum()),
                dubai_resale_rate_36m_median=float(L.dubai_resale_rate_36m_median.iloc[0]),
                study="studies/liquidity_2026-12-11.json")
    json.dump(summ, open(f"{B}/{out}/liquidity_summary.json", "w"), indent=1)
    return L, summ


def combine(B, out="out/v4"):
    R = pd.read_csv(f"{B}/{out}/rated_projects.csv")
    ret = pd.read_csv(f"{B}/{out}/return_projects.csv", usecols=["project_number", "yield", "net_yield", "rent_part_net", "charge_aed_m2", "charge_source", "sale_aed_m2", "sales_12m", "note"])
    V = pd.read_csv(f"{B}/{out}/value_projects.csv").rename(columns={c: f"value_{c}" for c in ["level", "basis", "confidence", "reading"]})
    V = V.drop(columns=["area"])
    L = pd.read_csv(f"{B}/{out}/liquidity_projects.csv")
    C = R.merge(ret, on="project_number", how="left").merge(V, on="project_number", how="left").merge(L, on="project_number", how="left")
    C.to_csv(f"{B}/{out}/projects_v4.csv", index=False, float_format="%.4f")
    return C


if __name__ == "__main__":
    import sys, yaml
    B = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/atlas-gps"
    L, s = build(B, yaml.safe_load(open(f"{B}/atlas_engine/config/engine.yaml")))
    C = combine(B)
    print(json.dumps(s, indent=1))
    print("combined", C.shape)

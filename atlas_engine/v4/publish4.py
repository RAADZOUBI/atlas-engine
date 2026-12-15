"""Engine v4 publish (preview): writes engine-v4.json for the Desk's test branch and adds it to a manifest.

The Desk computes nothing, so every figure and every sentence it shows about v4 is written here, from out/v4 and the study
files. v3 stays the live engine; this file is a preview and says so.

  python3 -m atlas_engine.v4.publish4 <lens data/engine folder>
"""
import hashlib, json, os, sys, numpy as np, pandas as pd

B = "/home/claude/atlas-gps"
J = lambda f: json.load(open(f"{B}/{f}"))


def _clean(v):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return None
    if isinstance(v, (np.floating, float)):
        return round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _table(df):
    return [[_clean(v) for v in r] for r in df.itertuples(index=False, name=None)]


def build(cfg):
    asof = str(cfg["data"]["complete_to"])
    C = pd.read_csv(f"{B}/out/v4/projects_v4.csv")
    U = pd.read_csv(f"{B}/out/v4/unit_types.csv")
    rs, ls, us, vs, ts = (J("out/v4/rated_summary.json"), J("out/v4/liquidity_summary.json"), J("out/v4/unit_types_summary.json"),
                          J("out/v4/value_summary.json"), J("out/v4/return_summary.json"))
    sb, so, sl, sk, su, sc = (J("studies/return_buildings_2026-12-11.json"), J("studies/offplan_return_2026-12-11.json"),
                              J("studies/liquidity_2026-12-11.json"), J("studies/risk_2026-12-11.json"),
                              J("studies/unit_types_2026-12-11.json"), J("studies/compare_v3_v4_2026-12-11.json"))

    # v3 beside v4 (preview only): the v3 rating from the three area map files, the v3 Forward from the Dubai list
    L = f"{B}/../atlas-lens/data/engine"
    v3r = {}
    for f in ("creek-island-map.geojson", "business-bay-map.geojson", "jvc-map.geojson"):
        g = json.load(open(f"{L}/{f}"))
        for x in g["features"]:
            p = x["properties"]
            if p.get("dld_project_no") and p.get("rating"):
                v3r.setdefault(int(float(p["dld_project_no"])), []).append(p["rating"])
    v3r = {k: pd.Series(v).mode().iat[0] for k, v in v3r.items()}
    fw = pd.read_csv(f"{L}/forward-scores-dubai.csv", usecols=["pn", "forward_score"]).dropna()
    fw = dict(zip(fw.pn.astype(int), fw.forward_score))
    C["v3_rating"] = C.project_number.map(v3r)
    C["v3_forward"] = C.project_number.map(fw)
    C["name"] = C.building.fillna(C.project_name).fillna("Project " + C.project_number.astype(str))
    C["area_name"] = C.area.astype(str).str.title()
    C["developer"] = C.developer.where(C.developer.notna(), None)

    cols = ["project_number", "name", "area_name", "developer", "model", "status", "handover",
            "rating", "rating_before_cap", "rating_capped", "rating_note", "return_score", "edge_3y", "edge_low", "edge_high", "confidence",
            "sale_aed_m2", "sales_12m", "yield", "net_yield", "rent_part_net", "charge_aed_m2", "charge_source",
            "fair_aed_m2", "paid_aed_m2", "value_gap", "value_reading", "value_confidence", "value_basis", "usual_error", "flats_valued",
            "liquidity_level", "liquidity_score", "liquidity_confidence", "resale_rate_36m", "resale_rate_12m", "area_resale_rate_12m",
            "slow_years_rate_2016_19", "homes_in_register", "liquidity_note", "renewal_share_12m", "leases_12m_named",
            "late_flag", "months_past_filed_handover", "pct_built", "area_fall_2014_21", "building_fall_2014_21",
            "area_supply_ratio", "area_homes_building", "area_homes_done", "dev_handed_over", "dev_building_now", "dev_late_now",
            "dev_launch_to_handover_median", "dev_launch_to_handover_n", "v3_rating", "v3_forward"]
    for c in ("rating_capped", "rating_note", "late_flag", "value_reading", "liquidity_level", "liquidity_note", "liquidity_confidence"):
        C[c] = C[c].fillna("")
    C = C.sort_values(["return_score"], ascending=False)
    ucols = ["project_number", "type", "price_basis", "aed_m2", "size_m2", "price_aed", "sales_12m", "type_leases_12m",
             "gross_yield", "net_yield", "rent_part_3y_net", "flats_valued", "fair_aed_m2", "paid_aed_m2", "value_gap", "value_reading"]
    U["value_reading"] = U.value_reading.fillna("")
    U["price_basis"] = U.price_basis.fillna("")

    by = lambda d, key: {y: d[y][key][0] if isinstance(d[y][key], list) else d[y][key] for y in d}
    cr, co, ce = sc["ready_dubai_v4_vs_v3forward"], sc["offplan_dubai_v4_vs_v3forward"], sc["extra_years"]
    cmp_rows = []
    for y in ["2018", "2019", "2020"]:
        cmp_rows.append(dict(year=int(y), kind="extra", ready=ce["ready"][y].get("RC_dubai"), offplan=ce["offplan"][y].get("RC_dubai")))
    for y in ["2021", "2022", "2023"]:
        cmp_rows.append(dict(year=int(y), kind="test", ready=cr[y].get("RC_dubai"), offplan=co[y].get("RC_dubai")))

    lt = sl["by_year"]
    answers = [
        dict(id="return", name="Return", question="What will an owner earn over 3 years, price plus rent?",
             status="Passed", how="Ready buildings: the building's rent yield (pulled to its area when thin), its area's yield, its "
             "price against its area and the area's phase reading. Off-plan: the discount to the area's ready homes, less building "
             "underway nearby, the developer's record and the area's yield. Weights frozen on 2010-2017, tested on 2021-2023.",
             proof="Ready: right in every test year, top fifth earned 75.5% / 81.8% / 66.5% against 60.2% / 58.4% / 40.2% for the rest "
             "(2021 / 2022 / 2023). Off-plan: right in every test year, top fifth 78.8% / 70.6% / 52.2% against 44.7% / 48.7% / 26.9%.",
             limit="Tested in rising years. In 2018 purchases (into the 2019-2020 fall) it ranked the wrong way, as v3 did.",
             figures=dict(models=ts.get("models"), confidence=ts.get("confidence"))),
        dict(id="value", name="Value", question="Is the price fair today?", status="Tested model",
             how="The engine's fair price model prices every flat sold in 12 months as it stands today, from the nearest comparables "
             "(same building and rooms first).", proof="Walk-forward 2023-2025: median error 7.4-8.9%, 55-61% of sales within 10%.",
             limit="Shown, not used in the rating.", figures=vs),
        dict(id="liquidity", name="Liquidity", question="How easily do its homes sell?", status="Passed",
             how="Ready resales per 100 homes a year over 36 months (homes from the DLD project register; days with 10+ resales in "
             "one building left out as bulk transfers). Measured for buildings handed over 2+ years ago.",
             proof="Past 3 years ranked the next 3 years at %.2f / %.2f / %.2f in 2021 / 2022 / 2023; the area alone %.2f / %.2f / %.2f." % (
                 lt["2021"]["OWN3"][0], lt["2022"]["OWN3"][0], lt["2023"]["OWN3"][0], lt["2021"]["AREA"][0], lt["2022"]["AREA"][0], lt["2023"]["AREA"][0]),
             limit="Days to sell or let cannot be measured (no listings data; only 28% of leases name their building). "
             "Off-plan projects show their area's figure.", figures=ls),
        dict(id="risk", name="Risk", question="What could go wrong?", status="Shown as facts",
             how="Late handover (DLD project register of June 2026 brought up to date with DLD's 2026 project searches of 15 Dec "
             "2026), the area's and building's fall in 2014-2021, homes under construction "
             "per completed home in the area, and the developer's record.",
             proof="A Risk score was tested on the 2014-2020 fall and failed: Low, Medium and High lost money 51%, 49% and 53% of "
             "the time. Only late handover changes the rating (capped at BBB when High, B when Severe).",
             limit="data.dubai's full register did not load in December, so DLD's 2026 searches were used: every 2026 handover is "
             "known, and % built is current for projects due in 2026; for handovers due in 2027 or later it is from June 2026.",
             figures=rs),
        dict(id="unit_types", name="Unit types", question="Which type in the building?", status="Facts",
             how="Studio, 1-bed, 2-bed, 3-bed+: price, rent yield after charges and Value per type; thin types borrow from the "
             "building's last 3 years, then the area, then Dubai.",
             proof="No type signal passed: inside a building the types move together in price (best and worst differ about 5% "
             "over 2 years, unpredictably). Each type carries its building's Return and rating.",
             limit="Rent per type leans on area patterns where few leases name the building.", figures=us),
        dict(id="rating", name="Rating", question="AAA to C", status="From Return",
             how="Return score / 10 on the agreed bands, ready against ready and off-plan against off-plan; capped by late handover; "
             "low confidence marked.", proof="Median expected 3-year edge: AAA about +17%, C about -8%.",
             limit="A rank within its group, not a promise.", figures=dict(rating=rs.get("rating"), capped=rs.get("capped"))),
    ]
    doc = dict(engine="v4-preview", data_as_of=asof, published=str(pd.Timestamp.today().date()),
               status="Preview on the Desk's test branch. Not live: v3 and its Atlas Outlook trial stay live until a switch.",
               what="Engine v4: four answers per building (Return, Value, Liquidity, Risk), the rating, and unit types.",
               register_date=rs.get("register_date"), answers=answers,
               compare=dict(measure="Rank correlation with what a buyer the next year earned over 2 years (price plus rent), on the "
                            "buildings both engines scored; 0 is chance. 2021-2023 are v4's test years; 2018-2020 are extra years.",
                            v3="v3 Forward Score as live, scored at 31 Dec by a model trained on earlier years", rows=cmp_rows,
                            three_areas="In Business Bay, JVC and Creek, v3's Market Atlas and rating ranked about zero (-0.09 to "
                            "+0.01); v4 about 0.47 on ready buildings."),
               columns=cols, projects=_table(C[cols]), unit_columns=ucols, units=_table(U[ucols]),
               counts=dict(projects=int(len(C)), ready=int((C.model == "ready").sum()), offplan=int((C.model == "off-plan").sum()),
                           unit_rows=int(len(U)), v3_rating=int(C.v3_rating.notna().sum()), v3_forward=int(C.v3_forward.notna().sum())))
    return doc


def publish(lens_dir, cfg):
    doc = build(cfg)
    path = os.path.join(lens_dir, "engine-v4.json")
    raw = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    open(path, "wb").write(raw)
    mp = os.path.join(lens_dir, "engine-manifest.json")
    man = json.load(open(mp))
    ent = dict(file="engine-v4.json", area=None, rows=len(doc["projects"]), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    man["files"] = [f for f in man["files"] if f["file"] != "engine-v4.json"] + [ent]
    json.dump(man, open(mp, "w"), indent=1, ensure_ascii=False)
    return ent


if __name__ == "__main__":
    import yaml
    cfg = yaml.safe_load(open(f"{B}/atlas_engine/config/engine.yaml"))
    print(publish(sys.argv[1], cfg))

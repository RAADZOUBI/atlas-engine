"""Engine v3, side by side (10 Dec 2026): the four questions per building, next to today's scores, which stay as they are.

  python3 -m atlas_engine v3        -> out/v3/<area>-v3.csv, out/engine-v3.json

What is likely next   Outlook: the building's rank in its area on the Forward Score (tested +0.17 / +0.25 over 1 / 3
                      years inside areas, 2014-2025). Odds: how often projects in the same fifth of their area beat the
                      area's median in that back-test (registry/outlook_calibration.json). Buildings without a Forward Score
                      get no Outlook (pending); a value signal is shown instead (Alpha, else cheapness against the area),
                      because in the back-test those cases had no reliable edge. Forward plus Alpha at equal weight was not
                      better over 3 years (studies/outlook_test_2026-12-10).
                      Rating v3: bands of the Outlook rank, capped by Risk; Buy/Hold/Wait: the learned rule (top or bottom
                      30% of Forward with the price path), else the Outlook rank alone.
What is it            Quality: today's Asset (price level and 3-year growth). Shown, not a forecast.
Who is it for         Liquidity: today's Pulse (sales activity). Value and yield: Alpha. Shown.
Where is the market   The area layer: Dubai phase, the area's phase reading now and if it turns, People, Life, Arrivals,
                      and the building's own Life inside its area with what it can reach.
"""
import json, os
import numpy as np
import pandas as pd

BANDS = [(95, "AAA"), (85, "AA"), (70, "A"), (50, "BBB"), (30, "BB"), (15, "B"), (0, "C")]
ORDER = ["AAA", "AA", "A", "BBB", "BB", "B", "C"]
FIFTHS = [(80, "top fifth"), (60, "2nd fifth"), (40, "middle fifth"), (20, "4th fifth"), (0, "bottom fifth")]


def _band(x, table):
    for lo, name in table:
        if x >= lo:
            return name
    return table[-1][1]


def _cap(r, risk, caps):
    c = caps.get(risk)
    return ORDER[max(ORDER.index(r), ORDER.index(c))] if c and r in ORDER else r


def build(B, cfg, areas, write=True):
    cal = json.load(open(f"{B}/registry/outlook_calibration.json"))
    ph = json.load(open(f"{B}/out/engine-phase.json")) if os.path.exists(f"{B}/out/engine-phase.json") else {}
    PA = {a["area"]: a for a in ph.get("areas", [])}
    LA = {a["area"]: a for a in json.load(open(f"{B}/out/engine-life.json"))["areas"]} if os.path.exists(f"{B}/out/engine-life.json") else {}
    LB = pd.read_csv(f"{B}/out/life_buildings.csv", dtype={"dld_project_no": str}).set_index("engine_building_key") \
        if os.path.exists(f"{B}/out/life_buildings.csv") else pd.DataFrame()
    caps = cfg["rating"]["cap"]
    D = dubai_outlook(B, cfg).set_index("pn")
    summary = []
    os.makedirs(f"{B}/out/v3", exist_ok=True)
    for aid, A in areas.items():
        T = pd.read_csv(f"{B}/{A['out']}", dtype={"dld_project_no": str})
        T = T[T.market_atlas.notna()].copy()
        dld = A["dld_areas"][0]
        # Forward read from projects with 5+ flat sales in 6 months (out/v3/forward_scores_min5.csv, 10 Dec coverage test);
        # today's live Forward reads 10+. Projects with 5-9 sales carry their own, weaker odds.
        f5 = f"{B}/out/v3/forward_scores_min5.csv"
        if os.path.exists(f5):
            F5 = pd.read_csv(f5).set_index("pn")
            pn = pd.to_numeric(T.dld_project_no, errors="coerce")
            T["forward_score"], T["forward_vs_area_pct"] = pn.map(F5.forward_score), pn.map(F5.forward_vs_area_pct)
            T["timing_learned"], T["n6"] = pn.map(F5.timing_learned), pn.map(F5.n6)
        else:
            T["n6"] = np.nan
        T["outlook"] = (100 * T.forward_score.rank(pct=True)).round()       # Forward only: the tested source of odds
        T["outlook_source"] = np.where(T.forward_score.isna(), "", np.where(T.n6.fillna(10) >= 10, "forward", "forward (5-9 sales)"))
        # buildings without a Forward Score: a value signal is shown (Alpha's yield and cheapness, else cheapness against
        # the area), but no Outlook, odds or rating v3: in the back-test those cases had no reliable edge.
        v_a, v_q = T.alpha.rank(pct=True), 1 - T.asset.rank(pct=True)
        T["value_signal"] = (100 * np.where(T.alpha.notna(), v_a, v_q)).round()
        T["value_signal_source"] = np.where(T.alpha.notna(), "alpha", np.where(T.asset.notna(), "cheap_vs_area", ""))
        T["outlook_fifth"] = T.outlook.map(lambda x: _band(x, FIFTHS) if pd.notna(x) else "")
        pn_ = pd.to_numeric(T.dld_project_no, errors="coerce")
        T["outlook_dubai"] = pn_.map(D.outlook_dubai)
        T["odds_beat_dubai_1y_pct"], T["odds_beat_dubai_3y_pct"] = pn_.map(D.odds_beat_dubai_1y_pct), pn_.map(D.odds_beat_dubai_3y_pct)
        thin = T.outlook_source == "forward (5-9 sales)"
        T["odds_beat_area_1y_pct"] = [cal["bands_5_9_sales"]["1c"].get(b, {}).get("beat_area_pct") if t else cal["bands"]["1c"].get(b, {}).get("beat_area_pct")
                                      for b, t in zip(T.outlook_fifth, thin)]
        T["odds_beat_area_3y_pct"] = np.where(thin, np.nan, T.outlook_fifth.map(lambda b: cal["bands"]["3c"].get(b, {}).get("beat_area_pct")))
        T["rating_v3_uncapped"] = T.outlook.map(lambda x: _band(x, BANDS) if pd.notna(x) else "")
        T["rating_v3"] = [_cap(r, k, caps) if r else "" for r, k in zip(T.rating_v3_uncapped, T.risk)]
        tl = T.get("timing_learned", pd.Series("", index=T.index)).fillna("")
        rule = np.where(T.outlook >= 70, "Buy", np.where(T.outlook <= 30, "Wait", np.where(T.outlook.notna(), "Hold", "")))
        T["timing_v3"] = np.where(tl != "", tl, rule)
        T["timing_v3_basis"] = np.where(tl != "", "Forward and price path (learned)", np.where(rule != "", "Outlook rank", "pending: no Forward Score yet"))
        T["quality"], T["liquidity"], T["value_yield"] = T.asset, T.pulse, T.alpha
        P_, L_ = PA.get(dld, {}), LA.get(dld, {})
        T["area"], T["area_phase"] = dld, ph.get("now", {}).get("phase", "")
        for c, v in (("area_reading_now", P_.get("reading_now")), ("area_reading_if_turns", P_.get("reading_if_turns")),
                     ("area_people", P_.get("people")), ("area_life", L_.get("life")), ("area_arrivals", L_.get("arrivals")),
                     ("area_labels", ",".join(P_.get("labels", []))), ("area_life_why", L_.get("why")),
                     ("area_supply_pct", P_.get("supply_pct")), ("area_units_due_5y", P_.get("units_due_5y"))):
            T[c] = v
        if len(LB):
            T["life_in_area"] = T.engine_building_key.map(LB.life_in_area)
            T["life_why"] = T.engine_building_key.map(LB.why)
        T["data_as_of"], T["engine_version"] = str(cfg["data"]["complete_to"]), str(cfg["version"]) + "+v3-shadow"
        cols = ["engine_building_key", "name", "dld_project_no", "area", "outlook", "outlook_source", "outlook_fifth",
                "odds_beat_area_1y_pct", "odds_beat_area_3y_pct", "outlook_dubai", "odds_beat_dubai_1y_pct", "odds_beat_dubai_3y_pct", "forward_vs_area_pct", "value_signal", "value_signal_source", "rating_v3", "rating_v3_uncapped", "rating",
                "timing_v3", "timing_v3_basis", "risk", "quality", "liquidity", "pulse_zone", "value_yield", "life_in_area", "life_why",
                "area_phase", "area_reading_now", "area_reading_if_turns", "area_people", "area_life", "area_arrivals", "area_labels",
                "area_life_why", "area_supply_pct", "area_units_due_5y", "market_atlas", "data_as_of", "engine_version"]
        cols.insert(cols.index("outlook_fifth"), "n6")
        V = T[[c for c in cols if c in T.columns]].sort_values("outlook", ascending=False)
        if write:
            V.to_csv(f"{B}/out/v3/{aid}-v3.csv", index=False)
        moved = (V.rating_v3 != "") & (V.rating != "") & (V.rating_v3.map(lambda r: ORDER.index(r) if r in ORDER else 9) !=
                                                          V.rating.map(lambda r: ORDER.index(r) if r in ORDER else 9))
        summary.append(dict(area=A["name"], dld_area=dld, buildings=int(len(V)), with_outlook=int(V.outlook.notna().sum()),
                            from_forward=int((V.outlook_source == "forward").sum()), pending=int(V.outlook.isna().sum()),
                            rating_v3=V.rating_v3.value_counts().to_dict(), timing_v3=V.timing_v3.value_counts().to_dict(),
                            rating_differs_from_today=int(moved.sum()),
                            area_layer=dict(phase=ph.get("now", {}).get("phase"), reading_now=P_.get("reading_now"),
                                            reading_if_turns=P_.get("reading_if_turns"), people=P_.get("people"),
                                            life=L_.get("life"), arrivals=L_.get("arrivals"), why=L_.get("why"),
                                            supply_pct=P_.get("supply_pct"), units_due_5y=P_.get("units_due_5y"))))
    doc = dict(engine=str(cfg["version"]) + "+v3-shadow", data_as_of=str(cfg["data"]["complete_to"]),
               note="Engine v3 side by side: nothing here replaces today's scores until Raed decides (spec: Atlas Engine v3, score structure).",
               dubai_outlook=dict(projects=int(len(D)), tested=cal.get("dubai", {}), file="out/v3/outlook-dubai.csv",
                                  top=D.head(10)[["name", "area_l", "outlook_dubai", "odds_beat_dubai_3y_pct"]].reset_index().to_dict("records")),
               odds=cal, rating_bands={n: f"Outlook rank {lo}+" for lo, n in BANDS}, rating_cap=caps, areas=summary)
    if write:
        json.dump(doc, open(f"{B}/out/engine-v3.json", "w"), indent=1, ensure_ascii=False, default=str)
    return doc

def dubai_outlook(B, cfg):
    """Dubai-wide Outlook for every project with a Forward Score: half its area's score (phase reading, People and Life
    ranks) and half its Forward rank inside its area, ranked across Dubai. Tested 10 Dec 2026 (studies/outlook_dubai):
    +0.13 over 1 year (7 of 8 years) and +0.26 over 3 (6 of 6), against +0.08 and +0.15 for Forward alone."""
    cal = json.load(open(f"{B}/registry/outlook_calibration.json"))["dubai"]
    f5 = f"{B}/out/v3/forward_scores_min5.csv"
    F = pd.read_csv(f5 if os.path.exists(f5) else f"{B}/out/forward_scores.csv")
    ph = json.load(open(f"{B}/out/engine-phase.json")) if os.path.exists(f"{B}/out/engine-phase.json") else {"areas": []}
    lf = json.load(open(f"{B}/out/engine-life.json")) if os.path.exists(f"{B}/out/engine-life.json") else {"areas": []}
    PA = {a["area"].strip().lower(): a for a in ph["areas"]}
    LA = {a["area"].strip().lower(): a for a in lf["areas"]}
    F["reading"] = F.area_l.map(lambda a: PA.get(a, {}).get("reading_now"))
    F["people"] = F.area_l.map(lambda a: PA.get(a, {}).get("people"))
    F["life"] = F.area_l.map(lambda a: LA.get(a, {}).get("life"))
    r = lambda c: pd.to_numeric(F[c], errors="coerce").rank(pct=True)
    F["area_score"] = pd.concat([r("reading"), r("people"), r("life")], axis=1).mean(axis=1, skipna=True)
    F["fwd_in_area"] = F.groupby("area_l").forward_score.rank(pct=True)
    comb = 0.5 * F.area_score.rank(pct=True) + 0.5 * F.fwd_in_area
    comb = comb.where(F.area_score.notna(), F.forward_score.rank(pct=True))
    F["outlook_dubai"] = (100 * comb.rank(pct=True)).round()
    F["outlook_dubai_basis"] = np.where(F.area_score.notna(), "area and project", "project only (area not read)")
    fifth = F.outlook_dubai.map(lambda x: _band(x, FIFTHS) if pd.notna(x) else "")
    F["odds_beat_dubai_1y_pct"] = fifth.map(lambda b: cal["1c"].get(b, {}).get("beat_dubai_pct"))
    F["odds_beat_dubai_3y_pct"] = fifth.map(lambda b: cal["3c"].get(b, {}).get("beat_dubai_pct"))
    F["area_score"] = (100 * F.area_score).round()
    cols = ["pn", "name", "area_l", "outlook_dubai", "outlook_dubai_basis", "odds_beat_dubai_1y_pct", "odds_beat_dubai_3y_pct",
            "area_score", "reading", "people", "life", "forward_score", "forward_vs_area_pct", "timing_learned"]
    out = F[[c for c in cols if c in F.columns]].sort_values("outlook_dubai", ascending=False)
    os.makedirs(f"{B}/out/v3", exist_ok=True)
    out.to_csv(f"{B}/out/v3/outlook-dubai.csv", index=False)
    return out

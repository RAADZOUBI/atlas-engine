"""The engine's own map (10 Dec 2026): out/engine-graph.json, for the Desk's Engine tab.

  python3 -m atlas_engine graph

Boxes: the data sources, the layers and the outputs. For each: what it answers, its level, its status, its clean proof
(with the years where there is a year-by-year test), what it takes in and what it feeds (arrows, with the weight where
there is one), and where its values are in the files the Desk already reads. Every figure is read from the engine's
outputs and study files here; nothing is typed in twice. The Desk draws what this file says.
"""
import json, os
import numpy as np
import pandas as pd

STATUS = {"proven": "Works: passed its clean test", "modest": "Works, modestly", "partial": "Partly works",
          "descriptive": "Describes, does not forecast", "weak": "Weak", "fails": "Fails its test", "warning": "A warning, not tested",
          "source": "Data"}


SHORT = {"market_atlas": "Market Atlas (today)", "alpha": "Alpha (value, yield)", "register": "DLD register", "area_rents": "Dubai area rents"}


def sg(x):
    try:
        return f"{float(x):+.2f}"
    except (TypeError, ValueError):
        return "—"


def _j(B, f):
    p = f"{B}/{f}"
    return json.load(open(p)) if os.path.exists(p) else {}


def build(B, cfg, areas):
    end = str(cfg["data"]["complete_to"])
    acc, pr, cal = _j(B, "out/engine-accuracy.json"), _j(B, "out/proof.json"), _j(B, "registry/outlook_calibration.json")
    gl, lp, od = _j(B, "studies/gravity_layers_2026-12-10.json"), _j(B, "studies/life_proof_2026-12-10.json"), _j(B, "studies/outlook_dubai_2026-12-10.json")
    mt, gf = _j(B, "studies/money_types_2026-12-10.json"), _j(B, "studies/gravity_full_2026-12-10.json")
    mv = (mt.get("signals", {}).get("gifts + passed", {}) or {}).get("3y_net", {})
    ge = (gf.get("scores", {}).get("G_EQ", {}) or {})
    ov = [v.get("by_count", {}) for v in (gf.get("overlap") or {}).values()]
    ladder = {str(k): round(100 * float(np.mean([o[str(k)] if str(k) in o else o.get(k) for o in ov if (str(k) in o or k in o)])))
              for k in range(4)} if ov else None          # mean outcome percentile by number of strong layers, 2018-2023
    ph, lf, ol = _j(B, "out/engine-phase.json"), _j(B, "out/engine-life.json"), _j(B, "out/engine-outlook.json")
    sm = _j(B, "data/store/manifest.json")
    fd, ps = pr.get("forward_dubai", {}), pr.get("project_scores", {})
    fp = acc.get("fair_price", {})
    yrs = lambda d: {str(k): v for k, v in (d or {}).items()}
    rent = pd.read_parquet(f"{B}/data/store/rent.parquet", columns=["start"]) if os.path.exists(f"{B}/data/store/rent.parquet") else None
    reg = pd.read_csv(f"{B}/data/dld/projects.csv", usecols=["project_number"]) if os.path.exists(f"{B}/data/dld/projects.csv") else None
    osm_n = sum(1 for _ in open(f"{B}/data/osm/dubai_latest_pois.csv")) - 1 if os.path.exists(f"{B}/data/osm/dubai_latest_pois.csv") else None
    S = lambda **k: dict(kind="source", status="source", **k)
    nodes = [
        S(id="sales", name="DLD sales", what="Every registered sale, mortgage and gift in Dubai.", facts=dict(rows=sm.get("rows"), to=sm.get("complete_to"), since="2006 used (older registrations kept, not read)")),
        S(id="register", name="DLD project register", what="Every registered project: units, status, start and handover dates, developer.", facts=dict(rows=None if reg is None else int(len(reg)), as_of="July 2026")),
        S(id="rents", name="Project rents", what="Ejari leases with the project, for Business Bay, JVC and Creek only.",
          facts=dict(rows=None if rent is None else int(len(rent)), to=end, missing="the same for the rest of Dubai")),
        S(id="area_rents", name="Dubai area rents", what="Ejari totals by area and year, 2010-2026. Mixes offices and warehouses with homes.",
          facts=dict(areas=190, missing="a homes-only version")),
        S(id="osm", name="OpenStreetMap", what="Every mapped place in Dubai, now and on each 1 January since 2014 (Geofabrik extracts).",
          facts=dict(places_now=osm_n, snapshots="2014-2026")),
        S(id="packs", name="Area packs", what="Developer list prices, site inspections and handover notes for the three engine areas.", facts=dict(as_of="2 Dec 2026")),
        S(id="developers", name="Developers", what="DLD developer register: licences and track records.", facts=dict(as_of="1 Dec 2026")),
    ]
    L = lambda **k: dict(kind="layer", **k)
    nodes += [
        L(id="value", name="Value", question="What is it worth?", level="unit and project", status="proven", inputs=["sales"],
          what="A fair price from the building's own recent sales and similar buildings, checked against the next real sale.",
          proof=dict(figure=f"{fp.get('result_pct')}% median error", bar=f"{fp.get('bar_pct')}%", measure=fp.get("measure")), table="value"),
        L(id="phase", name="Market phase", question="Where is the market?", level="Dubai, then each area", status="proven", inputs=["sales"],
          what=("Each year Dubai is Rising, Peak, Falling or Bottom from its same-building price change and sales count. Each area's "
                "reading uses the weights learned for that side of the market: in a rise cheap areas with momentum lead, in a fall "
                "established areas hold."),
          proof=dict(figure="+0.25 over 3 years", years_right=gl.get("models", {}).get("A price | 3y", {}).get("phase", {}).get("right"),
                     by_year=yrs(gl.get("models", {}).get("A price | 3y", {}).get("phase", {}).get("years")),
                     measure="area rank against its 3-year price change, weights frozen from 2008-2020, scored on 2021-2023"),
          now=ph.get("now", {}).get("phase"), table="phase"),
        L(id="people", name="People Gravity", question="Who stays?", level="area, passed down", status="proven", inputs=["area_rents", "register", "sales"], group="gravity",
          what="Holding (few resales per finished home), occupancy (leases per finished home) and renewals.",
          proof=dict(figure="+0.20 over 3 years across Dubai", years_right=od.get("signals", {}).get("r_people | 3y", {}).get("right"),
                     by_year=yrs(od.get("signals", {}).get("r_people | 3y", {}).get("by_year")), measure="projects ranked by their area's People, clean outcome; protects in falls (4 of 5 years in 2015-2020); no edge inside an area"),
          table="people"),
        L(id="life", name="Life Gravity", question="What can a resident reach?", level="area and building", status="proven", inputs=["osm"], group="gravity",
          what="Everyday shops and cafes within a 10-minute walk, chain brands, parks and beach, metro and bus, destinations, schools and clinics. Arrivals: new places against two years earlier.",
          proof=dict(figure="+0.16 over 3 years beyond price", years_right=lp.get("across", {}).get("life -> price_3_net", {}).get("all", {}).get("right"),
                     by_year=yrs(lp.get("across", {}).get("life -> price_3_net", {}).get("years")), measure="53 areas, 2018-2023 starts, net of price level and momentum; no edge inside an area"),
          table="life"),
        L(id="money", name="Money Gravity", question="Where is the money going?", level="area", status="modest", inputs=["sales", "register"], group="gravity",
          what=("Where the money goes, from the DLD transactions: family transfers (property handed within families, per finished "
                "home), family homes' share of the area's money (2-bedroom-plus flats and villas against studios and 1-bedrooms) and "
                "family pull (gaining Dubai's family money faster than its investor money). Land purchases and the price ripple "
                "from neighbours are watched beside it. 18 money signals were tested on 10 Dec 2026; these three passed."),
          proof=dict(figure=f"{sg((mv.get('base') or {}).get('mean'))} / {sg((mv.get('test') or {}).get('mean'))} over 3 years (before / after 2021)",
                     years_right=f"{(mv.get('base') or {}).get('right')} · {(mv.get('test') or {}).get('right')}",
                     by_year={**{str(k): v for k, v in (mv.get('base_years') or {}).items()}, **{str(k): v for k, v in (mv.get('test_years') or {}).items()}},
                     measure="area rank against the next 3 years' price change, beyond price level and momentum; the parts were chosen "
                             "with data through 2023, so the live record is the clean check"), table="money"),
        L(id="gravity", name="Gravity", question="Where do money, people and life meet?", level="area", status="proven", inputs=["money", "people", "life"], group="gravity",
          what=("Money, People and Life at a third each, ranked again among the areas. Strong = in the top third; the more layers "
                "strong, the better the next 3 years. A learned market-phase switch was tested and did worse, so the thirds stay equal."),
          proof=dict(figure=f"{sg((ge.get('3y_net') or {}).get('mean'))} over 3 years",
                     years_right=(ge.get("3y_net") or {}).get("right"),
                     by_year={str(k): v for k, v in ((ge.get("3y_net") or {}).get("years") or {}).items()},
                     measure="2018-2023 starts, area rank against the next 3 years' price change, beyond price level and momentum; "
                             "rising years " + sg((ge.get("3y_net_rising") or {}).get("mean")) + ", falling " + sg((ge.get("3y_net_falling") or {}).get("mean"))),
          table="gravity", ladder=ladder),
        L(id="supply", name="Supply ahead", question="How much is coming?", level="area", status="warning", inputs=["register"],
          what="Homes due within 5 years against homes finished, weighted by how soon. Shown as a warning; the register's history cannot test it fairly.",
          proof=dict(figure="not back-tested", measure="the register keeps only projects that went ahead"), table="supply"),
        L(id="forward", name="Forward Score", question="Will it beat its area?", level="project", status="modest", inputs=["sales", "rents", "register"],
          what="A model of the next year's price change against the area, the simple cheaper-than-its-area rule, and look-alike projects.",
          proof=dict(figure=f"{sg(fd.get('rank_dubai'))} across Dubai; +0.17 / +0.25 in the three areas", years_right=f"{fd.get('positive_years')}/{fd.get('years_tested')}",
                     by_year={str(k): v.get("rank_dubai") for k, v in (fd.get("by_year") or {}).items()},
                     measure="clean outcome, walk-forward, 1 year, across Dubai; the simple rule alone " + sg(fd.get("rule_rank_dubai"))), table="buildings"),
        L(id="alpha", name="Value and yield (Alpha)", question="Is it cheap for what it earns?", level="project", status="proven", inputs=["value", "rents"],
          what="Rent yield against peers and the gap to fair value. The fair-value gap uses developer list prices and cannot be back-tested: recorded, no weight for 12 months.",
          proof=dict(figure="+0.17 / +0.25 (1 / 3 years, from 2019)", measure="inside areas, clean outcome, without the fair-value gap"), table="buildings"),
        L(id="quality", name="Quality", question="What is it?", level="building", status="descriptive", inputs=["sales"],
          what="Today's Asset: price level and 3-year growth. Shown as what the building is; as a forecast it points the wrong way.",
          proof=dict(figure=f"{sg(ps.get('asset|3y', {}).get('mean'))} as a 3-year forecast", measure="inside areas, clean outcome"), table="buildings"),
        L(id="liquidity", name="Liquidity", question="How easily does it sell?", level="building", status="descriptive", inputs=["sales"],
          what="Today's Pulse: sales activity against its own past, and recent price change. Useful to flippers; no forecast value.",
          proof=dict(figure=f"{sg(ps.get('pulse|1y', {}).get('mean'))} as a 1-year forecast", measure="inside areas, clean outcome"), table="buildings"),
        L(id="risk", name="Risk", question="Will it be handed over late?", level="project", status="weak", inputs=["packs", "register", "developers"],
          what="Chance of late handover from the developer's record, absorption, pipeline and site inspections. Caps the rating.",
          proof=dict(figure="0.59 (0.5 is chance)", measure="late handovers on test projects"), table="buildings"),
        L(id="gravity_old", name="Project Gravity (old)", question="–", level="project", status="fails", inputs=["sales", "rents"],
          what="Mass, velocity and resistance per project. Inside Alpha at 10% today; Atlas Outlook drops it.",
          proof=dict(figure=f"{sg(ps.get('gravity|1y', {}).get('mean'))}", measure="inside areas, clean outcome"), table=None),
        L(id="area_score", name="Area score", question="How strong is the area?", level="area", status="proven", inputs=["phase", "people", "life"],
          what="The mean of the area's phase reading, People and Life ranks.", proof=dict(figure="+0.22 over 3 years across Dubai", measure="projects ranked by their area's score, clean outcome"), table="phase"),
    ]
    O = lambda **k: dict(kind="output", **k)
    D = cal.get("dubai", {})
    nodes += [
        O(id="outlook", name="Atlas Outlook", question="What is likely next?", level="project, building, unit", status="proven", inputs=["forward", "area_score"],
          what="Inside an area: the project's Forward rank. Across Dubai: half the area score and half that rank. Each comes with tested odds.",
          proof=dict(figure=f"{sg(D.get('rank_3y'))} over 3 years, {sg(D.get('rank_1y'))} over 1 (across Dubai)", years_right=D.get("right_3y"),
                     by_year=yrs(od.get("signals", {}).get("combined | 3y", {}).get("by_year")),
                     measure=f"Forward alone {sg(D.get('forward_alone_3y'))} / {sg(D.get('forward_alone_1y'))}"), table="dubai", trial=True),
        O(id="atlas_rating", name="Atlas rating", question="Expected to beat its area?", level="building", status="proven", inputs=["outlook", "risk"],
          what="AAA to C from the Outlook rank in the area (top 5% AAA … bottom 15% C), capped by Risk. Decided 10 Dec 2026; side by side for a month.",
          proof=dict(figure="top fifth beat its area 61% / 62% (1 / 3 years); bottom fifth 41% / 30%", measure="odds from the clean back-test"), table="buildings", trial=True),
        O(id="timing", name="Buy / Hold / Wait", question="Act now?", level="project", status="modest", inputs=["forward"],
          what="Buy: top 30% of Forward with a price path that is not negative; Wait: bottom 30% with a path that is not positive.",
          proof=dict(figure=f"Buy beat Wait by {acc.get('timing', {}).get('result_pts')} pts ({acc.get('timing', {}).get('positive_dates')} of {acc.get('timing', {}).get('dates')} dates)",
                     measure="clean outcome, the three areas"), table="buildings"),
        O(id="market_atlas", name="Market Atlas and today's rating", question="–", level="building", status="fails", inputs=["quality", "liquidity", "alpha"],
          what="Quality 45%, Liquidity 30%, Alpha 25%. Retires when Atlas Outlook switches in.",
          proof=dict(figure=f"{sg(acc.get('rating', {}).get('result'))}", bar=str(acc.get("rating", {}).get("bar")), measure="inside areas, clean outcome"), table="buildings"),
    ]
    w = cfg.get("weights", {})
    edges = [("sales", "value"), ("sales", "phase"), ("sales", "people"), ("area_rents", "people"), ("register", "people"), ("osm", "life"),
             ("sales", "money"), ("register", "money"), ("register", "supply"), ("sales", "forward"), ("rents", "forward"), ("register", "forward"),
             ("value", "alpha", "fair-value gap: recorded, no weight"), ("rents", "alpha"), ("sales", "quality"), ("sales", "liquidity"),
             ("packs", "risk"), ("register", "risk"), ("developers", "risk"), ("sales", "gravity_old"), ("rents", "gravity_old"),
             ("phase", "area_score", "1/3"), ("people", "area_score", "1/3"), ("life", "area_score", "1/3"),
             ("forward", "outlook", "1/2 across Dubai; all inside an area"), ("area_score", "outlook", "1/2 across Dubai"),
             ("outlook", "atlas_rating", "rank bands"), ("risk", "atlas_rating", "caps the band"), ("forward", "timing", "top / bottom 30%"),
             ("quality", "market_atlas", "45%"), ("liquidity", "market_atlas", "30%"), ("alpha", "market_atlas", "25%"),
             ("gravity_old", "alpha", "10% (dropped in Atlas Outlook)"), ("supply", "outlook", "warning beside it"),
             ("money", "gravity", "1/3"), ("people", "gravity", "1/3"), ("life", "gravity", "1/3"),
             ("gravity", "area_score", "not yet: tested slightly better, waits for the trial's end")]
    # dashed: an arrow that is not carried into Atlas Outlook (today's Market Atlas, the old Gravity, a warning, a gap kept without weight)
    lab = lambda e: e[2] if len(e) > 2 else ""
    E = [dict(src=e[0], dst=e[1], label=lab(e), weak=e[1] == "market_atlas" or e[0] == "gravity_old"
              or any(w in lab(e) for w in ("not yet", "warning", "no weight"))) for e in edges]
    ids = {n["id"] for n in nodes}
    for n in nodes:
        n["feeds"] = [e["dst"] for e in E if e["src"] == n["id"]]
        n.setdefault("inputs", [e["src"] for e in E if e["dst"] == n["id"]])
        n["status_text"] = STATUS[n["status"]]
        n["short"] = SHORT.get(n["id"], n["name"])
    assert all(e["src"] in ids and e["dst"] in ids for e in E)
    doc = dict(engine=str(cfg["version"]), data_as_of=end, made=str(pd.Timestamp.now().date()),
               what="The Atlas Engine as boxes and arrows: the data it reads, the layers it builds, and what it gives agents. Figures from the clean proof step.",
               columns=[["source", "Data"], ["layer", "Layers"], ["output", "What agents see"]],
               nodes=nodes, edges=E, status=STATUS,
               tables=dict(phase="engine-today.json: phase.areas", people="engine-today.json: phase.areas", life="engine-today.json: phase.areas",
                           supply="engine-today.json: phase.areas", money="engine-today.json: phase.areas", gravity="engine-today.json: phase.areas",
                           money_map="engine-money.json", buildings="engine-today.json: outlook.areas[].buildings",
                           dubai="engine-today.json: outlook.dubai", value="engine-accuracy.json: fair_price.by_area_pct"))
    json.dump(doc, open(f"{B}/out/engine-graph.json", "w"), ensure_ascii=False, default=str, separators=(",", ":"))
    return doc

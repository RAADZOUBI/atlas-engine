"""Map files for the Atlas Lens and the 3D map: one GeoJSON per area, one point per key at its key point (the 3D map
joins on engine_building_key to its own building geometry). Scores, Rating, Risk and Customer Success in one place."""
import json, os
import numpy as np
import pandas as pd
from . import registry, notes

FIELDS = {
    "engine_building_key": "ATL-B- building key or ATL-P- pin key (GPS geohash); join key for the 3D map",
    "key_kind": "building (outline) or pin (project point, no outline yet)", "name": "building or project name",
    "dld_project_no": "DLD project number", "market_atlas": "Market Atlas 0–10 (0.45 Asset + 0.30 Pulse + 0.25 Alpha); null = pending",
    "market_atlas_conf_pct": "confidence %; under 40 = low confidence, under 20 = pending",
    "asset": "Asset 0–10: price level and 3-year value growth vs peers", "pulse": "Pulse 0–10: sales activity (70%) and price change (30%)",
    "pulse_zone": "Dead, Cold, Warm, Hot, On Fire", "alpha": "Alpha 0–10: fair-value gap, rent yield, Gravity Gap (10%)",
    "gravity": "Gravity 0–10 (failed its backtest: shown, 10% of Alpha)", "timing": "Buy, Hold, Wait or pending",
    "risk": "Low, Medium, High or Severe (late-handover risk)", "risk_note": "why",
    "rating": "Atlas Rating AAA–C (opinion built from data, not investment advice)", "rating_capped": "set when Risk capped the rating",
    "outlook": "Positive, Stable, Negative (Market Atlas vs 6 months earlier) or new", "rating_watch": "why the rating is on watch",
    "forward_score": "Forward Score 0–10: how likely the project is to beat its area's price change over the next 12 months (Dubai-wide rank; model + cheaper-than-area rule + look-alikes)",
    "forward_vs_area_pct": "expected 12-month price change vs its area, % points (what this score level did in 2015–2025 tests)",
    "forward_low_pct / forward_high_pct": "this project's own likely range (held about 57% of the time in 2017–2025 tests; wider when its sales are thin or uneven)",
    "forward_conf_pct": "confidence: how often bands held in testing x the project's sample of recent sales",
    "lookalike_vs_area_pct": "the 20 most similar past projects (same stage, price position, pace, mix): median 12-month change vs their areas",
    "lookalike_beat_area_pct": "share of those look-alikes that beat their area", "lookalike_projects": "the 5 closest look-alikes, year and result",
    "path_stage": "stage: off-plan year 1–3+, handed over year 1 to 8+", "path_next_12m_pct": "what projects at this stage and price position usually did next year vs their area",
    "path_vs_usual_pts": "how far ahead (+) or behind (−) the usual path since launch the project is; ahead tends to lag next",
    "timing_learned": "learned Timing: Buy = top 30% Forward Score and its stage path not negative; Wait = bottom 30% and path not positive",
    "timing_rule": "the old rule's Timing (Alpha and Pulse thresholds), kept for comparison", "timing_basis": "learned or rule (no Forward Score)",
    "note_en / note_ar": "short note in English and Arabic, written only from these fields",
    "verdict_en / verdict_ar": "one line (25 words at most): the call and how sure the engine is (Forward confidence under 20% = pending, 20–40% = low confidence), the main reason, and any clash between the signals; only this key's own values",
    "developer_name": "the project's developer (DLD developers list, 1 Dec 2026; the project register's name where missing)",
    "developer_registered": "the date the developer was registered with DLD", "developer_licence_expiry": "the developer's trade licence expiry date as DLD lists it (shown, not scored: many renewals are not yet in the list)",
    "verdict_flags": "the clashes the verdict names: pending, low_conf, buy_vs_history (Buy or Hold, under 35% of 30+ past deals in profit), wait_vs_history (Wait, 80%+ in profit), rating_vs_forward (rated A or above, expected to trail its area), thin_deals (under 30 past deals), rule_timing (Timing from the rule, no Forward Score)", "note_facts": "the facts behind the note (JSON), for Claude in the Lens",
    "area_trend_12m_pct": "the area's own price change over the last 12 months (context, not a forecast)",
    "forward_reasons": "what drove the Forward Score most",
    "basis": "own building, project, or inherited (new project scored from a parent)", "notes": "plain-language notes",
    "cs_deals": "Customer Success: flat sales (deals) on this key", "cs_successful_pct": "share of deals worth more today than they cost",
    "cs_median_multiple": "median value today ÷ cost (price + 4% DLD fee)", "cs_median_roi_pct": "median ROI %",
    "cs_median_annual_pct": "median ROI per year, deals held 1+ year", "cs_rating_A..E": "deal ratings vs same-area, same-quarter buyers",
    "cs_value_increase_pct": "value today vs launch prices (first year of off-plan sales)",
    "cs_area_median_change_same_years_pct": "the area's median price change over the same years (mix-sensitive)",
    "cs_resales_ready": "ready (post-handover) sales",
    "cs_recent_paid_vs_fair_pct": "last 6 months' buyers: median price paid vs the trained fair price known when they bought (− = under fair)",
    "cs_recent_under_fair_pct": "share of the last 6 months' buyers who paid under the fair price", "data_as_of": "last complete DLD day behind the scores",
}
SCORE_COLS = ["engine_building_key", "key_kind", "name", "dld_project_no", "market_atlas", "market_atlas_conf_pct", "asset", "asset_conf_pct",
              "pulse", "pulse_conf_pct", "pulse_zone", "alpha", "alpha_conf_pct", "gravity", "gravity_conf_pct", "timing", "risk", "risk_note",
              "rating", "rating_capped", "outlook", "outlook_change", "rating_watch", "rating_note", "forward_score", "forward_vs_area_pct",
              "forward_low_pct", "forward_high_pct", "forward_conf_pct", "area_trend_12m_pct", "lookalike_vs_area_pct", "lookalike_beat_area_pct",
              "lookalike_projects", "path_stage", "path_next_12m_pct", "path_vs_usual_pts", "timing_rule", "timing_basis", "forward_reasons",
              "developer_name", "developer_registered", "developer_licence_expiry", "basis", "notes", "data_as_of", "engine_version"]
CS_COLS = ["deals", "successful_pct", "median_multiple", "median_roi_pct", "median_annual_pct", "rating_A", "rating_B", "rating_C", "rating_D",
           "rating_E", "best_deal_multiple", "best_deal_date", "best_deal_price_aed", "launch_date", "launch_aed_sqm", "value_now_aed_sqm",
           "value_increase_pct", "value_increase_x", "years_since_launch", "area_median_change_same_years_pct", "resales_ready",
           "resales_ready_12m", "resale_vs_launch_x", "value_conf_pct", "recent_sales_6m", "recent_paid_vs_fair_pct", "recent_under_fair_pct"]

def _clean(v):
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return round(float(v), 3)
    return v if v != "" else None

def build(B, area_id, areas):
    A = areas[area_id]; base = A["out"].replace("-scores.csv", "")
    K = registry.load(B, area_id)
    S = pd.read_csv(f"{B}/{A['out']}", dtype={"dld_project_no": str}).fillna({"rating": "", "outlook": ""})
    C = pd.read_csv(f"{B}/{base}-success.csv", dtype={"dld_project_no": str})
    keep = K if area_id == "creek" else K[K.dld_project_no != ""]
    S = S[S.engine_building_key.isin(keep.engine_key)]
    S = S[[c for c in SCORE_COLS if c in S.columns]].merge(C[["engine_building_key"] + [c for c in CS_COLS if c in C.columns]].rename(
        columns={c: f"cs_{c}" for c in CS_COLS}), on="engine_building_key", how="left")
    S = notes.add(S)
    pos = keep.set_index("engine_key")[["lat", "lon"]].astype(float)
    feats = []
    for _, r in S.iterrows():
        la, lo = pos.loc[r.engine_building_key]
        feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(lo, 7), round(la, 7)]},
                      "properties": {k: (([x for x in str(v).split(",") if x] if isinstance(v, str) else []) if k == "verdict_flags" else _clean(v))
                                     for k, v in r.items()}})
    meta = {"area": A["name"], "dld_areas": A["dld_areas"], "features": len(feats), "engine_version": str(S.engine_version.iat[0]),
            "data_as_of": str(S.data_as_of.iat[0]), "generated": str(pd.Timestamp.now().date()),
            "scope": "every key on Creek Island" if area_id == "creek" else "every key linked to a DLD project (outlines with no DLD link are left out)",
            "disclaimer": "Atlas Ratings are opinions built from data, not investment advice."}
    fc = {"type": "FeatureCollection", "atlas": meta, "fields": FIELDS, "features": feats}
    f = f"{B}/{base}-map.geojson"
    json.dump(fc, open(f, "w"), ensure_ascii=False, separators=(",", ":"))
    return f, meta

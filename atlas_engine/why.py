"""Why this score (10 Dec 2026): out/engine-why.json, each published number broken into the parts it is made of.

  python3 -m atlas_engine why        (also run by `today`)

Areas (every area with a phase reading)
  Phase reading  constant + price-level rank x weight + momentum rank x weight (the weights for the market's side now),
                 then ranked among the areas; the same with the other side's weights gives "if it turns".
  People         the mean of the holding, occupancy and renewal ranks it has, ranked again.
  Life           the mean of its six part ranks, ranked again; with what a resident can reach.
  Area score     the mean of its phase reading, People and Life, each ranked across Dubai's projects with a Forward Score.
Projects (every engine building's project, and the Dubai lists)
  Forward Score  the model's figure, the cheaper-than-its-area rule and the look-alike projects, each as a push in standard
                 deviations across Dubai's projects; they add up to the score exactly (the blend's tiny centring is in the
                 model's part). Inside the model: each input's own push in points of 12-month price change against the
                 area, against the average Dubai project (LightGBM's own contributions; they add up to the model's figure).
  Buy/Hold/Wait  the learned rule: where the Forward Score sits in Dubai and the usual next 12 months at its stage.
  Dubai Outlook  half the area's score (ranked across projects) and half the Forward rank inside its area, ranked across Dubai.
Buildings (the three engine areas)
  Outlook        the Forward rank among the area's buildings; its fifth and the tested odds.
  Atlas rating   the Outlook's band, then the Risk cap.

Everything here is read from what the engine wrote when it made the scores (phase, life, v3); nothing is re-fitted.
"""
import json, os
import numpy as np
import pandas as pd

from .forward import FEATURES, LABELS
from .v3 import BANDS, ORDER

LIFE = [("everyday", "Everyday shops, cafes and services"), ("brands", "Chain brands nearby"), ("leisure", "Parks, beach and leisure"),
        ("access", "Metro, tram and bus"), ("destinations", "Destinations within reach"), ("family", "Schools and clinics")]


def _n(x, d=None):
    if x is None or (isinstance(x, float) and np.isnan(x)) or (not isinstance(x, str) and pd.isna(x)):
        return None
    return round(float(x), d) if d is not None else float(x)


def _pc(v, sign=True):
    return None if pd.isna(v) else (f"{100 * v:+.1f}%" if sign else f"{100 * v:.0f}%")


def _vs(v, what):
    if pd.isna(v):
        return None
    d = 100 * (v - 1)
    return f"{abs(d):.0f}% {'below' if d < 0 else 'above'} {what}" if abs(d) >= 0.5 else f"level with {what}"


FMT = {"log_ppsm": lambda v: f"AED {np.exp(v):,.0f}/m²", "rel_area": lambda v: _vs(v, "its area"), "rel_dubai": lambda v: _vs(v, "Dubai"),
       "mom_12m": _pc, "mom_6m": _pc, "area_mom_12m": _pc, "dubai_mom_12m": _pc,
       "n_90": lambda v: f"{v:.0f} sales", "n_365": lambda v: f"{v:.0f} sales",
       "activity": lambda v: f"{v:.2f}× its usual pace", "area_activity": lambda v: f"{v:.2f}× the area's usual pace",
       "offplan_share": lambda v: _pc(v, False), "yrs_since_launch": lambda v: f"{v:.1f} years", "handed_over": lambda v: "yes" if v > 0 else "no",
       "yrs_since_handover": lambda v: f"{v:.1f} years", "sell_through": lambda v: _pc(v, False), "units": lambda v: f"{v:,.0f} units",
       "dev_done": lambda v: f"{v:.0f} handed over", "dev_rel_price": lambda v: _vs(v, "their areas"), "area_pipeline": lambda v: f"{v:.0f} launches",
       "mortgage_share": lambda v: _pc(v, False), "median_size": lambda v: f"{v:.0f} m²", "studio_share": lambda v: _pc(v, False),
       "area_yield": lambda v: f"{100 * v:.1f}%", "area_renew_share": lambda v: _pc(v, False), "area_n_projects": lambda v: f"{v:.0f} projects"}


def _show(f, v, row=None):
    if pd.isna(v):
        if f == "yrs_since_handover" and row is not None and not (row.get("handed_over", 0) > 0):
            return "not handed over yet"
        return "not known"
    try:
        return FMT[f](v)
    except Exception:
        return f"{v:.3g}"


def _money(a):
    m = a.get("money_parts") or {}
    if a.get("money") is None:
        return None
    pct = lambda v: None if v is None else (f"×{1 + v / 100:.1f}" if v >= 100 else f"{v:+.0f}%")
    return dict(value=a.get("money"), parts=[
        ["gifts", m.get("r_gifts"), f"{m['gifts_2y']} gifts in 2 years · {m['gifts_per_1000_homes']} per 1,000 finished homes"
         if m.get("gifts_per_1000_homes") is not None else (f"{m['gifts_2y']} gifts in 2 years · finished homes not known" if m.get("gifts_2y") is not None else None)],
        ["family_share", m.get("r_family_share"), f"{m['family_share_pct']}% of AED {m['family_aed_m_2y'] + m['investor_aed_m_2y']:,.0f}m into family homes, 2 years"
         if m.get("family_share_pct") is not None else None],
        ["family_pull", m.get("r_family_pull"), f"its share of Dubai's family-home money {pct(m.get('family_growth_pct'))}, of investor-unit money {pct(m.get('investor_growth_pct'))}, 2 years on the 2 before"
         if m.get("family_growth_pct") is not None else None]],
        watch=[["land", (a.get("watch") or {}).get("land"), f"AED {m['land_aed_m_2y']:,.0f}m of land in 2 years, {pct(m.get('land_growth_pct'))} on the 2 before"
                if m.get("land_aed_m_2y") is not None else None],
               ["ripple", (a.get("watch") or {}).get("ripple"), f"neighbours' prices {m['ripple_pct']:+.1f}% last year" if m.get("ripple_pct") is not None else None]])


def _areas(B, cfg, D):
    ph = json.load(open(f"{B}/out/engine-phase.json"))
    lf = {a["area"]: a for a in json.load(open(f"{B}/out/engine-life.json"))["areas"]} if os.path.exists(f"{B}/out/engine-life.json") else {}
    P = cfg["phase"]
    up = ph["now"]["side"] == "rising"
    W = {True: P["weights_up"], False: P["weights_down"]}
    DA = D.dropna(subset=["area_l"]).groupby("area_l").first()
    n = len(ph["areas"])
    out = {}
    for a in ph["areas"]:
        p = a.get("parts") or {}
        pr, mo = p.get("price_rank"), p.get("momentum_rank")

        def reading(w, value):
            if pr is None or mo is None:
                return None
            push = [w["price"] * pr / 100, w["momentum"] * mo / 100]
            return dict(value=value, const=w["const"], raw=round(w["const"] + sum(push), 4), of=n, parts=[
                dict(key="price", label="Price level", shown=f"AED {a['price_aed_sqm']:,.0f}/m²" if a.get("price_aed_sqm") else None,
                     rank=round(pr), weight=w["price"], push=round(push[0], 4)),
                dict(key="momentum", label="Same-building price change, last year",
                     shown=(f"{a['momentum_pct']:+.1f}%" if a.get("momentum_pct") is not None else None) if p.get("momentum_read") else
                     "not enough repeat buildings: read as middling", rank=round(mo), weight=w["momentum"], push=round(push[1], 4))])
        L = lf.get(a["area"], {})
        cnt = L.get("counts") or {}
        life_shown = {"everyday": f"{cnt['everyday']:.0f} within a 10-minute walk" if "everyday" in cnt else None,
                      "brands": f"{cnt['chains']:.0f} chains within 1.5 km" if "chains" in cnt else None,
                      "access": f"metro or tram {cnt['rail_km']:.1f} km" if cnt.get("rail_km") is not None else None,
                      "leisure": f"beach {cnt['beach_km']:.1f} km" if cnt.get("beach_km") is not None else None,
                      "family": f"{cnt['schools_clinics']:.0f} within 2 km" if "schools_clinics" in cnt else None}
        lp = [[k, L.get(k), life_shown.get(k)] for k, l in LIFE if L.get(k) is not None]          # [part, rank, what it counts]
        d = DA.loc[a["area"].lower()] if a["area"].lower() in DA.index else None
        asc = None
        if d is not None and pd.notna(d.get("area_score")):
            ap = [dict(key="phase", label="Phase reading", value=a.get("reading_now"), rank=_n(100 * d.r_reading, 0) if pd.notna(d.r_reading) else None),
                  dict(key="people", label="People Gravity", value=a.get("people"), rank=_n(100 * d.r_people, 0) if pd.notna(d.r_people) else None),
                  dict(key="life", label="Life Gravity", value=L.get("life"), rank=_n(100 * d.r_life, 0) if pd.notna(d.r_life) else None)]
            asc = dict(value=_n(d.area_score, 0), mean=_n(100 * np.nanmean([x for x in (d.r_reading, d.r_people, d.r_life) if pd.notna(x)]), 1),
                       projects=int((D.area_l == a["area"].lower()).sum()), parts=ap)
        out[a["area"]] = dict(
            area=a["area"], home_sales_ytd=a.get("home_sales_ytd"),
            reading=reading(W[up], a.get("reading_now")), if_turns=reading(W[not up], a.get("reading_if_turns")),
            people=dict(value=a.get("people"), parts=[["holding", a.get("holding")], ["occupancy", p.get("occupancy_rank")], ["renewals", p.get("renewals_rank")]]),
            life=dict(value=L.get("life"), arrivals=L.get("arrivals"), parts=lp) if L else None,
            area_score=asc,
            supply=dict(pct=a.get("supply_pct"), units_due_5y=a.get("units_due_5y"), rank=a.get("supply_rank")),
            money=_money(a),
            gravity=dict(value=a.get("gravity"), strong=a.get("gravity_strong") or [],
                         parts=[[k, (a.get("gravity_parts") or {}).get(k)] for k in ("money", "people", "life")]) if a.get("money") is not None else None,
            labels=a.get("labels", []))
    return out, dict(phase=ph["now"]["phase"], side=ph["now"]["side"], if_turns=ph["now"]["if_turns"], areas=n)


def _projects(B, cfg, FP, D, want):
    Fq = FP.set_index("pn")
    avg_pred = FP.pred.mean()
    cmean = {f: FP[f"c_{f}"].mean() for f in FEATURES}
    Dq = D.set_index("pn")
    out = {}
    for pn in want:
        if pn not in Fq.index:
            continue
        r = Fq.loc[pn]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        ins = sorted(([f, 100 * (r[f"c_{f}"] - cmean[f])] for f in FEATURES), key=lambda x: -abs(x[1]))
        top, rest = ins[:10], ins[10:]
        model = dict(pred_pts=_n(100 * r.pred, 1), avg_pts=_n(100 * avg_pred, 1),
                     inputs=[[f, _show(f, r[f], r), round(v, 2)] for f, v in top],          # [input, its value, push in pts]
                     other=dict(n=len(rest), pts=round(sum(v for _, v in rest), 2)))
        an = f"median {100 * r.an_median:+.0f} pts against their areas · {r.an_beat * 100:.0f}% beat theirs ({int(r.an_n)} projects)" if pd.notna(r.an_median) else None
        parts = [["model", f"expects {100 * r.pred:+.1f} pts against its area in 12 months", _n(r.part_model + r.part_centre, 3)],
                 ["cheap", _vs(r.rel_area, "its area"), _n(r.part_cheap, 3)],
                 ["lookalike", an, _n(r.part_lookalike, 3)]]          # [part, what it is, push]
        sp = r.s_pct
        pn_ = r.get("path_next")
        d = Dq.loc[pn] if pn in Dq.index else None
        if isinstance(d, pd.DataFrame):
            d = d.iloc[0]
        dub = None
        if d is not None and pd.notna(d.outlook_dubai):
            dub = dict(value=_n(d.outlook_dubai, 0), basis=d.get("outlook_dubai_basis"), area_score=_n(d.area_score, 0),
                       area_part=_n(d.area_part, 4), project_part=_n(d.project_part, 4), combined=_n(d.combined, 4),
                       fwd_in_area=_n(100 * d.fwd_in_area, 0) if pd.notna(d.fwd_in_area) else None,
                       odds_beat_dubai_1y_pct=_n(d.odds_beat_dubai_1y_pct, 0), odds_beat_dubai_3y_pct=_n(d.odds_beat_dubai_3y_pct, 0),
                       of=int(D.outlook_dubai.notna().sum()), in_area_of=int((D.area_l == r.area_l).sum()))
        out[str(int(pn))] = dict(
            pn=int(pn), name=r["name"], area_l=r.area_l, n6=_n(r.n6, 0),
            forward=dict(score=_n(r.forward_score, 1), dubai_pct=_n(100 * sp, 1), total=_n(r.s, 3), parts=parts, of=int(len(FP)),
                         lookalikes=r.an_list if isinstance(r.an_list, str) and r.an_list else None),
            model=model,
            timing=dict(value=r.timing_learned, dubai_pct=_n(100 * sp, 1), stage=r.path_stage if isinstance(r.path_stage, str) else None,
                        price_pos=r.price_pos if isinstance(r.price_pos, str) else None,
                        path_next_pct=_n(100 * pn_, 1) if pd.notna(pn_) else None),
            dubai=dub)
    return out


def _buildings(B, cfg, areas):
    caps = cfg["rating"]["cap"]
    bands = {n: (lo, ([100] + [l for l, _ in BANDS])[i] - 1 if i else 100) for i, (lo, n) in enumerate(BANDS)}
    out, pns = {}, set()
    for aid, A in areas.items():
        f = f"{B}/out/v3/{aid}-v3.csv"
        if not os.path.exists(f):
            continue
        V = pd.read_csv(f, dtype={"dld_project_no": str})
        nrank = int(V.outlook.notna().sum())
        for r in V.itertuples(index=False):
            pn = pd.to_numeric(r.dld_project_no, errors="coerce")
            if pd.notna(pn):
                pns.add(int(pn))
            un, fin = (r.rating_v3_uncapped if isinstance(r.rating_v3_uncapped, str) else ""), (r.rating_v3 if isinstance(r.rating_v3, str) else "")
            cap = caps.get(r.risk) if isinstance(r.risk, str) else None
            capped = bool(un and fin and fin != un)
            out[r.engine_building_key] = dict(
                name=r.name if isinstance(r.name, str) else r.engine_building_key, area_id=aid, pn=None if pd.isna(pn) else int(pn),
                outlook=dict(value=_n(r.outlook, 0), of=nrank, source=r.outlook_source if isinstance(r.outlook_source, str) else "",
                             n6=_n(r.n6, 0), fifth=r.outlook_fifth if isinstance(r.outlook_fifth, str) else None,
                             odds_beat_area_1y_pct=_n(r.odds_beat_area_1y_pct, 0), odds_beat_area_3y_pct=_n(r.odds_beat_area_3y_pct, 0)),
                rating=dict(value=fin or None, uncapped=un or None, band=dict(zip(("from", "to"), bands[un])) if un in bands else None,
                            risk=r.risk if isinstance(r.risk, str) else None, cap=cap, capped=capped,
                            today=r.rating if isinstance(r.rating, str) else None),
                timing=dict(value=r.timing_v3 if isinstance(r.timing_v3, str) else None, basis=r.timing_v3_basis if isinstance(r.timing_v3_basis, str) else None),
                value_signal=dict(value=_n(r.value_signal, 0), source=r.value_signal_source) if pd.isna(r.outlook) and pd.notna(r.value_signal) else None,
                life_in_area=_n(r.life_in_area, 0))
    return out, pns


def _clean(x):
    """no NaN in the published file: a missing value is null"""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    return x


def build(B, cfg, areas, top=60):
    D = pd.read_csv(f"{B}/out/v3/outlook-dubai.csv")
    FP = pd.read_csv(f"{B}/out/v3/forward_parts_min5.csv")
    chk = (FP.part_model + FP.part_cheap + FP.part_centre + FP.part_lookalike - FP.s).abs().max()
    assert chk < 1e-6, f"Forward parts do not add up to the score ({chk})"
    A, now = _areas(B, cfg, D)
    Bd, pns = _buildings(B, cfg, areas)
    Dn = D.dropna(subset=["outlook_dubai"])
    pns |= set(Dn.head(top).pn.astype(int)) | set(Dn.sort_values("outlook_dubai").head(top).pn.astype(int))
    Pj = _projects(B, cfg, FP, D, sorted(pns))
    doc = dict(engine=str(cfg["version"]), data_as_of=str(cfg["data"]["complete_to"]), made=str(pd.Timestamp.now().date()),
               what="Each published score broken into the parts it is made of, read from what the engine wrote when it made them.",
               market=now, timing_rule=(f"Buy: top {cfg['forward']['timing']['buy_top']:.0%} of Dubai on the Forward Score and the usual next 12 months "
                                         f"at its stage not negative. Wait: bottom {cfg['forward']['timing']['wait_bottom']:.0%} and that path not positive. Hold: the rest."),
               labels=dict(inputs=LABELS, forward={"model": "The model", "cheap": "Cheaper than its area", "lookalike": "Look-alike projects"},
                           people={"holding": "Holding: few resales of ready homes per finished home", "occupancy": "Occupancy: leases per finished home",
                                   "renewals": "Renewals: share of leases renewed"}, life=dict(LIFE),
                           money={"gifts": "Family transfers: property handed within families", "family_share": "Family homes' share of the money",
                                  "family_pull": "Family pull: gaining Dubai's family money", "land": "Land purchases (watched)",
                                  "ripple": "Price ripple from neighbours (watched)"},
                           gravity={"money": "Money Gravity", "people": "People Gravity", "life": "Life Gravity"}),
               rating_bands={n: dict(zip(("from", "to"), v)) for n, v in
                                         {n: (lo, ([100] + [l for l, _ in BANDS])[i] - 1 if i else 100) for i, (lo, n) in enumerate(BANDS)}.items()},
               rating_cap=cfg["rating"]["cap"], forward_weights=dict(model=cfg["forward"]["w_model"], lookalike=cfg["forward"]["w_analog"]),
               how=dict(
                   reading="constant + price-level rank × weight + momentum rank × weight, with the weights learned for the market's side; "
                           "the total is then ranked among the areas (0-100).",
                   people="the mean of the three ranks the area has, ranked again among the areas.",
                   money="the mean of its three part ranks (at least two), ranked again among the areas. Land purchases and the price "
                         "ripple are watched beside it, not in it.",
                   gravity="Money, People and Life, each ranked among the areas, at a third each; the mean ranked again. Strong = top third.",
                   life="the mean of its six part ranks, ranked again among the areas.",
                   area_score="the mean of its phase reading, People and Life, each first ranked across Dubai's projects with a Forward Score, "
                              "so busier areas weigh more.",
                   forward="three pushes in standard deviations across Dubai's projects, which add up to the score: the model, the "
                           "cheaper-than-its-area rule (equal weight inside a blend) and the look-alike projects (added at half weight). "
                           "The score is then ranked across Dubai.",
                   model="each input's own push on the model's figure, in points of 12-month price change against the area, compared with "
                         "the average Dubai project; the pushes add up to the model's figure less the average.",
                   outlook="the Forward Score's rank among the area's buildings that have one; the odds are how often projects in the "
                           "same fifth of their area beat its median in the clean back-test.",
                   rating="the Outlook's band (AAA 95+, AA 85-94, A 70-84, BBB 50-69, BB 30-49, B 15-29, C below 15), then capped by Risk.",
                   dubai="half the area's score and half the Forward rank inside its area, the sum ranked across Dubai."),
               engine_areas={aid: dict(name=a["name"], dld_area=a["dld_areas"][0]) for aid, a in areas.items()},
               areas=A, buildings=Bd, projects=Pj)
    json.dump(_clean(doc), open(f"{B}/out/engine-why.json", "w"), ensure_ascii=False, default=str, separators=(",", ":"), allow_nan=False)
    return doc

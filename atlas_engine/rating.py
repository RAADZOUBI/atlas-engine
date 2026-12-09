"""Atlas Rating: AAA to C from Market Atlas, capped by Risk, with an outlook and a watch flag.

Band     Market Atlas 9.0+ AAA, 8.0+ AA, 7.0+ A, 6.0+ BBB, 5.0+ BB, 4.0+ B, under 4.0 C (rounded score, one decimal).
Hold     a rating keeps its last published band until the score clears that band's edge by `hold_margin` (0.3):
         a third of each quarter's score move reverses the next quarter, so small moves near an edge do not change
         the rating. The last published band is in registry/ratings.csv (band before the Risk cap, so caps act at once).
Cap      High Risk caps the rating at BBB, Severe at B.
Outlook  Market Atlas now vs 6 months earlier (same engine, same key, only the data known then): +0.3 or more Positive,
         -0.3 or less Negative, else Stable; "new" when there was no score 6 months earlier.
Watch    an open Health watch flag on the key, or two sources disagreeing on the project (DLD off-plan sales vs the area
         pack's registrations over the last year, outside the Health range).
Shown    only where Market Atlas is shown (confidence 20%+); under 40% it is marked low confidence.
An Atlas Rating is an opinion built from data, not investment advice.
"""
import hashlib, os, pickle
import numpy as np
import pandas as pd
from . import engine

ORDER = ["AAA", "AA", "A", "BBB", "BB", "B", "C"]

def band(x, bands):
    if pd.isna(x):
        return ""
    for b in ORDER:
        if x >= bands[b] - 1e-9:
            return b
    return "C"

def ctx_at(B, cfg, as_of):
    d = f"{B}/data/cache"; os.makedirs(d, exist_ok=True)
    f = f"{d}/ctx-{as_of.date()}-{cfg['risk']['model_file'].split('/')[-1]}.pkl"
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    c = engine.dubai_context(B, cfg, as_of); pickle.dump(c, open(f, "wb")); return c

def market_before(B, area_id, cfg, areas, keys, as_of):
    """Market Atlas for the same keys, from only the data known at the earlier date (cached per date, settings and keys)"""
    h = hashlib.sha256((open(f"{B}/atlas_engine/config/engine.yaml").read() + keys.engine_key.str.cat() +
                        str(areas[area_id])).encode()).hexdigest()[:10]
    f = f"{B}/data/cache/market-{area_id}-{as_of.date()}-{h}.csv"
    if os.path.exists(f):
        return pd.read_csv(f)
    R = engine.score_area(B, area_id, cfg, areas, as_of, as_of=as_of, keys=keys, ctx=ctx_at(B, cfg, as_of))
    o = R["out"][["engine_building_key", "_market_raw", "market_atlas", "market_atlas_conf_pct"]]
    o.to_csv(f, index=False)
    return o

def source_disagreement(B, A, tx, as_of, cfg):
    """projects where DLD's off-plan sales and the area pack's registrations over the last year disagree"""
    f = f"{B}/{A['pack']}/hist/Off-plan registrations.csv"
    if not os.path.exists(f):
        return {}
    h = pd.read_csv(f, dtype=str)
    h = h[h["Registration type"] == "Sale"].copy()
    h["date"] = pd.to_datetime(h["Registration date"], errors="coerce")
    h["pn"] = pd.to_numeric(h["DLD project number if exact unique area and name"], errors="coerce")
    lo_d = as_of - pd.Timedelta(days=365)
    hp = h[(h.date > lo_d) & (h.date <= as_of)].groupby("pn").size()
    t = tx[(tx.grp == "Sales") & (tx.reg == "Off-Plan Properties") & (tx.date > lo_d) & (tx.date <= as_of)]
    dp = t.groupby("pn").size()
    lo, hi = cfg["checks"]["pack_ratio"]
    out = {}
    for pn, n_pack in hp[hp >= 20].items():
        r = dp.get(pn, 0) / n_pack
        if not lo <= r <= hi:
            out[int(pn)] = f"DLD shows {int(dp.get(pn, 0))} off-plan sales in the last year, the area pack {int(n_pack)}"
    return out

HIST = "registry/ratings.csv"

def history(B):
    f = f"{B}/{HIST}"
    return pd.read_csv(f, dtype=str) if os.path.exists(f) else pd.DataFrame(columns=["engine_building_key", "as_of", "band", "score"])

def last_bands(B, area_id, as_of):
    """each key's latest published band (before the Risk cap) dated before as_of"""
    h = history(B)
    h = h[(h.get("area", area_id) == area_id) & (pd.to_datetime(h.as_of) < as_of)]
    return h.sort_values("as_of").groupby("engine_building_key").band.last().to_dict()

def held_band(score, prev, rc):
    """the band for a score, keeping the previous band while the score is within hold_margin of its edges"""
    b = band(score, rc["bands"])
    m = rc.get("hold_margin", 0)
    if not prev or prev not in ORDER or not m or pd.isna(score):
        return b
    lo = rc["bands"][prev]; hi = rc["bands"][ORDER[ORDER.index(prev) - 1]] if prev != "AAA" else 99
    return prev if lo - m - 1e-9 <= round(score, 1) < hi + m else b

def save_bands(B, area_id, out, as_of):
    """keep the published bands (before the cap) as the history the next run holds against"""
    rc_rows = out[out.market_atlas.notna()][["engine_building_key", "_band"]].rename(columns={"_band": "band"})
    rc_rows = rc_rows.assign(area=area_id, as_of=str(pd.Timestamp(as_of).date()), score=out.loc[rc_rows.index, "market_atlas"].astype(str))
    h = history(B)
    if "area" not in h:
        h["area"] = ""
    h = h[~((h.area == area_id) & (h.as_of == str(pd.Timestamp(as_of).date())))]
    pd.concat([h, rc_rows], ignore_index=True)[["area", "engine_building_key", "as_of", "band", "score"]].to_csv(f"{B}/{HIST}", index=False)

def rate(B, area_id, cfg, areas, R, run_watch=None):
    """adds rating, rating_capped, outlook, outlook_change, rating_watch, rating_note to R['out']"""
    rc = cfg["rating"]; out = R["out"]; as_of = R["as_of"]; pend, low = cfg["confidence"]["pending_below"], cfg["confidence"]["low_below"]
    prev = market_before(B, area_id, cfg, areas, R["keys"], as_of - pd.DateOffset(months=rc["outlook_months"]))
    prev = prev.set_index("engine_building_key")
    dis = source_disagreement(B, areas[area_id], R["tx"], as_of, cfg)
    wf = f"{B}/health/watch.csv"
    open_flags = set()
    if os.path.exists(wf):
        W = pd.read_csv(wf)
        open_flags = set(W[(W.area == area_id) & (W.status == "open")].engine_building_key)
    last = last_bands(B, area_id, as_of)
    rows = []
    for _, r in out.iterrows():
        shown = pd.notna(r.market_atlas)
        prev_b = last.get(r.engine_building_key)
        b = held_band(r.market_atlas, prev_b, rc) if shown else ""
        held = shown and b != band(r.market_atlas, rc["bands"])
        b0 = b
        capped = ""
        cap = rc["cap"].get(r.risk) if shown else None
        if cap and ORDER.index(b) < ORDER.index(cap):
            capped, b = f"{b} capped at {cap} by {r.risk} Risk", cap
        p = prev.loc[r.engine_building_key] if r.engine_building_key in prev.index else None
        if not shown:
            outlook, chg = "", np.nan
        elif p is None or pd.isna(p.market_atlas) or pd.isna(p._market_raw):
            outlook, chg = "new", np.nan
        else:
            chg = float(r._market_raw - p._market_raw)
            outlook = "Positive" if chg >= rc["outlook_threshold"] else ("Negative" if chg <= -rc["outlook_threshold"] else "Stable")
        why = []
        if r.engine_building_key in open_flags:
            why.append("open Health watch flag")
        pn = pd.to_numeric(r.dld_project_no, errors="coerce")
        if shown and pd.notna(pn) and int(pn) in dis:
            why.append(dis[int(pn)])
        note = ""
        if shown:
            note = (("low confidence; " if r.market_atlas_conf_pct < low else "") +
                    (f"held at {b0}: Market Atlas {r.market_atlas:.1f} has not cleared the band edge by {rc['hold_margin']}; " if held else "") +
                    rc["disclaimer"])
        rows.append(dict(_band=b0, rating=b, rating_capped=capped, outlook=outlook, outlook_change=round(chg, 2) if pd.notna(chg) else np.nan,
                         rating_watch="; ".join(why), rating_note=note))
    for k, v in pd.DataFrame(rows, index=out.index).items():
        out[k] = v
    return out

def check(out, cfg):
    """the rating follows its own rules: band (or a held band within the margin), then the Risk cap"""
    rc = cfg["rating"]; bad = 0
    for _, r in out.iterrows():
        if pd.isna(r.market_atlas):
            bad += int(r.rating != "")
            continue
        b = r.get("_band", band(r.market_atlas, rc["bands"]))
        if b != band(r.market_atlas, rc["bands"]) and held_band(r.market_atlas, b, rc) != b:
            bad += 1
            continue
        cap = rc["cap"].get(r.risk)
        if cap and ORDER.index(b) < ORDER.index(cap):
            b = cap
        bad += int(b != r.rating)
    return dict(id="O9 rating", level="fail" if bad else "ok", message=f"{bad} ratings that break the band and Risk-cap rules")

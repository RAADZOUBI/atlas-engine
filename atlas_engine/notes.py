"""Project notes v1: a short note per key in English and Arabic, written only from the engine's own fields.

The engine writes the note from a fixed template (so every word traces to a number), plus `note_facts`: the same facts as
JSON. The Lens can show the template note as is, or pass `note_facts` with prompts/project_note.md to Claude for a more
natural note in the agent's own words; the prompt forbids anything not in the facts.
"""
import json
import numpy as np
import pandas as pd

AR_TIMING = {"Buy": "شراء", "Hold": "احتفاظ", "Wait": "انتظار", "pending": "قيد الانتظار"}
AR_OUTLOOK = {"Positive": "إيجابية", "Stable": "مستقرة", "Negative": "سلبية", "new": "جديد"}
AR_RISK = {"Low": "منخفضة", "Medium": "متوسطة", "High": "مرتفعة", "Severe": "شديدة"}
AR_STAGE = {"off-plan, year 1": "على الخريطة، السنة الأولى", "off-plan, year 2": "على الخريطة، السنة الثانية",
            "off-plan, year 3": "على الخريطة، السنة الثالثة", "off-plan, 3+ years": "على الخريطة، أكثر من 3 سنوات",
            "handed over, year 1": "تم التسليم، السنة الأولى", "handed over, years 2-3": "تم التسليم، السنة 2–3",
            "handed over, years 4-7": "تم التسليم، السنة 4–7", "handed over, 8+ years": "تم التسليم، 8 سنوات فأكثر"}

def _num(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v

def _pts(v):
    return "0.0" if abs(v) < 0.05 else f"{'+' if v > 0 else '−'}{abs(v):.1f}"

def facts(r):
    g = lambda k: _num(r.get(k))
    f = dict(name=r.get("name"), market_atlas=g("market_atlas"), confidence_pct=g("market_atlas_conf_pct"), rating=r.get("rating") or None,
             outlook=r.get("outlook") or None, risk=r.get("risk") or None, timing=r.get("timing") or None, timing_basis=r.get("timing_basis") or None,
             forward_score=g("forward_score"), expected_vs_area_pts=g("forward_vs_area_pct"), band_low_pts=g("forward_low_pct"),
             band_high_pts=g("forward_high_pct"), forward_confidence_pct=g("forward_conf_pct"), area_last_12m_pct=g("area_trend_12m_pct"),
             lookalikes_vs_area_pts=g("lookalike_vs_area_pct"), lookalikes_beat_area_pct=g("lookalike_beat_area_pct"),
             stage=r.get("path_stage") or None, usual_path_next_12m_pts=g("path_next_12m_pct"), vs_usual_path_pts=g("path_vs_usual_pts"),
             deals=g("cs_deals"), deals_in_profit_pct=g("cs_successful_pct"), median_roi_pct=g("cs_median_roi_pct"),
             recent_paid_vs_fair_pct=g("cs_recent_paid_vs_fair_pct"), data_as_of=r.get("data_as_of"))
    return {k: v for k, v in f.items() if v is not None}

def note_en(f):
    s = []
    if "market_atlas" in f:
        s.append(f"Market Atlas {f['market_atlas']:.1f}/10 ({f.get('confidence_pct', 0):.0f}% confidence)"
                 + (f", rated {f['rating']}" + (f", {f['outlook'].lower()} outlook" if f.get("outlook") and f["outlook"] != "new" else "") if f.get("rating") else "") + ".")
    if "expected_vs_area_pts" in f:
        e = f["expected_vs_area_pts"]
        s.append(f"Next 12 months: expected {_pts(e)} pts vs its area (likely range {_pts(f['band_low_pts'])} to {_pts(f['band_high_pts'])}).")
    if f.get("timing"):
        s.append(f"Timing: {f['timing']}.")
    if "lookalikes_vs_area_pts" in f:
        s.append(f"Similar projects did {_pts(f['lookalikes_vs_area_pts'])} pts vs their areas; {f.get('lookalikes_beat_area_pct', 0):.0f}% beat their area.")
    if f.get("stage"):
        s.append(f"Stage: {f['stage']}" + (f" (usually {_pts(f['usual_path_next_12m_pts'])} pts vs area next year)" if "usual_path_next_12m_pts" in f else "") + ".")
    if "deals" in f and "deals_in_profit_pct" in f:
        s.append(f"{f['deals']:.0f} deals so far, {f['deals_in_profit_pct']:.0f}% worth more today than they cost.")
    if "recent_paid_vs_fair_pct" in f:
        v = f["recent_paid_vs_fair_pct"]
        s.append(f"Recent buyers paid {abs(v):.1f}% {'under' if v < 0 else 'over'} the fair price.")
    if f.get("risk") and f["risk"] != "Low":
        s.append(f"Handover risk: {f['risk']}.")
    return " ".join(s)

def note_ar(f):
    s = []
    if "market_atlas" in f:
        t = f"مؤشر أطلس للسوق {f['market_atlas']:.1f} من 10 (ثقة {f.get('confidence_pct', 0):.0f}%)"
        if f.get("rating"):
            t += f"، التصنيف {f['rating']}"
            if f.get("outlook") and f["outlook"] != "new":
                t += f" بنظرة {AR_OUTLOOK.get(f['outlook'], f['outlook'])}"
        s.append(t + ".")
    if "expected_vs_area_pts" in f:
        s.append(f"خلال الأشهر الاثني عشر القادمة: المتوقع {_pts(f['expected_vs_area_pts'])} نقطة مقارنة بمنطقته "
                 f"(النطاق المرجح من {_pts(f['band_low_pts'])} إلى {_pts(f['band_high_pts'])}).")
    if f.get("timing"):
        s.append(f"التوقيت: {AR_TIMING.get(f['timing'], f['timing'])}.")
    if "lookalikes_vs_area_pts" in f:
        s.append(f"المشاريع المشابهة حققت {_pts(f['lookalikes_vs_area_pts'])} نقطة مقارنة بمناطقها، وتفوق {f.get('lookalikes_beat_area_pct', 0):.0f}% منها على مناطقها.")
    if f.get("stage"):
        t = f"المرحلة: {AR_STAGE.get(f['stage'], f['stage'])}"
        if "usual_path_next_12m_pts" in f:
            t += f" (عادةً {_pts(f['usual_path_next_12m_pts'])} نقطة مقارنة بالمنطقة في السنة التالية)"
        s.append(t + ".")
    if "deals" in f and "deals_in_profit_pct" in f:
        s.append(f"{f['deals']:.0f} صفقة حتى الآن، {f['deals_in_profit_pct']:.0f}% منها تساوي اليوم أكثر من تكلفتها.")
    if "recent_paid_vs_fair_pct" in f:
        v = f["recent_paid_vs_fair_pct"]
        s.append(f"دفع المشترون مؤخراً {abs(v):.1f}% {'أقل من' if v < 0 else 'أكثر من'} السعر العادل.")
    if f.get("risk") and f["risk"] != "Low":
        s.append(f"مخاطر التسليم: {AR_RISK.get(f['risk'], f['risk'])}.")
    return " ".join(s)

def add(df):
    F = [facts(r) for r in df.to_dict("records")]
    df = df.copy()
    df["note_en"] = [note_en(f) if "market_atlas" in f else "" for f in F]
    df["note_ar"] = [note_ar(f) if "market_atlas" in f else "" for f in F]
    df["note_facts"] = [json.dumps(f, ensure_ascii=False) for f in F]
    return add_verdicts(df)


# ------------------------------------------------------------------ verdict: one line per key (Lens ask, 7 Dec 2026)
# Leads with the call and how sure the engine is (Forward confidence: under 20 = pending, 20–40 = low confidence),
# names the main reason, and says so when the signals disagree. Uses only the key's own fields; at most 25 words.
AR_CALL = {"Buy": "شراء", "Hold": "احتفاظ", "Wait": "انتظار"}
PATH_EN = [(-1e9, -20, "far behind its usual path"), (-20, -8, "behind its usual path"), (8, 20, "ahead of its usual path"),
           (20, 1e9, "far ahead of its usual path")]
PATH_AR = {"far behind its usual path": "متأخر كثيراً عن مساره المعتاد", "behind its usual path": "متأخر عن مساره المعتاد",
           "ahead of its usual path": "متقدم على مساره المعتاد", "far ahead of its usual path": "متقدم كثيراً على مساره المعتاد"}
RULE_EN = {"Buy": "strong value and sales signals", "Hold": "mixed signals", "Wait": "sales slowing"}
RULE_AR = {"Buy": "مؤشرات قيمة ومبيعات قوية", "Hold": "مؤشرات متباينة", "Wait": "المبيعات تتباطأ"}
PENDING_AR = {"fewer than 10 flat sales in the last 6 months": "أقل من 10 مبيعات شقق في آخر 6 أشهر",
              "too little recent data to call it": "البيانات الحديثة لا تكفي للحكم"}

def _g(r, k):
    v = r.get(k)
    try:
        return None if v is None or v == "" or (isinstance(v, float) and np.isnan(v)) else v
    except TypeError:
        return v

def _area_gap(reasons):
    """'cheaper than its area by 46%' -> ('cheaper', 46) from the key's own forward_reasons"""
    import re
    m = re.match(r"\s*(cheaper|dearer) than its area by (\d+)%", reasons or "")
    return (m.group(1), int(m.group(2))) if m else (None, None)

def verdict(r):
    """r: a key's fields (map row, or a Dubai Forward row with timing_learned). Returns (en, ar, flags)."""
    has_fwd = _g(r, "forward_score") is not None
    call = _g(r, "timing") or _g(r, "timing_learned")
    basis = _g(r, "timing_basis") or ("learned" if has_fwd else None)
    if _g(r, "market_atlas") is None and not has_fwd:
        return "", "", []
    conf = _g(r, "forward_conf_pct") if has_fwd else _g(r, "market_atlas_conf_pct")
    deals, win = _g(r, "cs_deals"), _g(r, "cs_successful_pct")
    rating = _g(r, "rating")
    reasons = _g(r, "forward_reasons") or ""
    flags = []
    # pending
    if call not in AR_CALL or conf is None or conf < 20:
        why = reasons[len("pending: "):] if reasons.startswith("pending: ") else "too little recent data to call it"
        en, ar = [f"Pending: {why}"], [f"قيد الانتظار: {PENDING_AR.get(why, why)}"]
        flags.append("pending")
        if deals is not None and deals >= 30 and win is not None:
            en.append(f"{win:.0f}% of {deals:.0f} past deals are in profit")
            ar.append(f"{win:.0f}% من {deals:.0f} صفقة سابقة رابحة")
        elif deals is not None and deals < 30:
            flags.append("thin_deals")
        return "; ".join(en) + ".", "؛ ".join(ar) + ".", flags
    low = conf < 40
    if low:
        flags.append("low_conf")
    catch_up = call == "Buy" and deals is not None and deals >= 30 and win is not None and win < 35
    head_en = f"{call}{' as a catch-up' if catch_up else ''}{', low confidence' if low else ''}"
    head_ar = f"{AR_CALL[call]}{' كرهان على اللحاق' if catch_up else ''}{'، بثقة منخفضة' if low else ''}"
    # main reason
    side, gap = _area_gap(reasons)
    if basis == "learned" and side:
        if gap < 5:
            r_en, r_ar = "priced near its area", "بسعر قريب من منطقته"
        else:
            r_en = f"{gap}% {side} than its area"
            r_ar = f"{'أرخص' if side == 'cheaper' else 'أغلى'} من منطقته بنسبة {gap}%"
    else:
        r_en, r_ar = RULE_EN[call], RULE_AR[call]
        if basis == "rule":
            flags.append("rule_timing")
    path = _g(r, "path_vs_usual_pts")
    p_en = next((t for lo, hi, t in PATH_EN if path is not None and lo < path <= hi), None) if basis == "learned" else None
    # clashes
    c_en, c_ar = [], []
    if call in ("Buy", "Hold") and deals is not None and deals >= 30 and win is not None and win < 35:
        flags.append("buy_vs_history")
        c_en.append(f"but only {win:.0f}% of past deals are in profit"); c_ar.append(f"لكن {win:.0f}% فقط من الصفقات السابقة رابحة")
    if call == "Wait" and deals is not None and deals >= 30 and win is not None and win >= 80:
        flags.append("wait_vs_history")
        c_en.append(f"though {win:.0f}% of past deals are in profit"); c_ar.append(f"رغم أن {win:.0f}% من الصفقات السابقة رابحة")
    fv = _g(r, "forward_vs_area_pct")
    if rating in ("AAA", "AA", "A") and fv is not None and fv < 0:
        flags.append("rating_vs_forward")
        c_en.append(f"though rated {rating}, it is expected to trail its area"); c_ar.append(f"ورغم تصنيفه {rating} يُتوقع أن يتأخر عن منطقته")
    if deals is not None and deals < 30:
        flags.append("thin_deals")
        c_en.append(f"only {deals:.0f} past deals, too few to judge its history")
        c_ar.append(f"وصفقاته السابقة ({deals:.0f}) أقل من أن يُحكم على سجله")
    def build(use_path, n_clash):
        e = f"{head_en}: {r_en}" + (f" and {p_en}" if use_path and p_en else "")
        a = f"{head_ar}: {r_ar}" + (f" و{PATH_AR[p_en]}" if use_path and p_en else "")
        if n_clash:
            e += ", " + "; ".join(c_en[:n_clash]); a += "، " + "؛ ".join(c_ar[:n_clash])
        return e + ".", a + "."
    for use_path, n in [(True, len(c_en)), (False, len(c_en)), (False, 1), (False, 0)]:
        en, ar = build(use_path, n)
        if len(en.split()) <= 25 and len(ar.split()) <= 25:
            break
    return en, ar, flags

def add_verdicts(df):
    V = [verdict(r) for r in df.to_dict("records")]
    df = df.copy()
    df["verdict_en"], df["verdict_ar"] = [v[0] for v in V], [v[1] for v in V]
    df["verdict_flags"] = [",".join(v[2]) for v in V]
    return df

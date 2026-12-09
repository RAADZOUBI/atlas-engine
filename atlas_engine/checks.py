"""Health engine v0: the checks every run must pass.

Each check returns dict(id, level, message[, detail]). level: ok | warn | fail.
fail = the run is not published (its files stay in runs/ for inspection); warn = published, and listed in the run report.
"""
import numpy as np
import pandas as pd

def _c(cid, level, message, **detail):
    return dict(id=cid, level=level, message=message, **({"detail": detail} if detail else {}))

# ---------------------------------------------------------------- store (all sources)
def check_store(man, min_cov=0.90):
    out = []
    stray = sum(s["stray_header_rows"] for s in man["sources"])
    out.append(_c("S1 stray rows", "warn" if stray else "ok", f"{stray} header rows found inside data files and removed"))
    rep = {s["source"]: s["repeated_rows"] for s in man["sources"] if s["repeated_rows"]}
    out.append(_c("S2 repeated rows", "ok", "repeated transactions removed (same transaction id)", **rep))
    bad = sum(s["bad_dates"] for s in man["sources"])
    out.append(_c("S3 dates", "warn" if bad else "ok", f"{bad} rows with an unreadable date"))
    cf = man["conflicting_duplicates"]
    out.append(_c("S4 corrections", "warn" if cf["total"] else "ok",
                  f"{cf['total']} transactions differ between snapshots (DLD corrections); the newest snapshot's values are used",
                  **cf["by_area"]))
    low = [c for c in man["coverage"] if c["coverage"] < min_cov]
    for c in man["coverage"]:
        lvl = "warn" if c["coverage"] < min_cov else "ok"
        out.append(_c(f"S5 coverage {c['source']}", lvl,
                      f"{c['source']} holds {c['coverage']:.1%} of all known transactions in its scope ({c['scope']})"
                      + (" — a partial file; its rows are kept but it must not be used alone" if lvl == "warn" else "")))
    rm = man.get("removed_by_newest_export", {"total": 0})
    if rm.get("total"):
        share = rm["total"] / max(man["rows"] + rm["total"], 1)
        out.append(_c("S7 removed by DLD", "warn" if share > 0.01 else "ok",
                      f"{rm['total']} older transactions are not in the newest export ({rm['newest_export']}) and were dropped "
                      f"({share:.2%} of all; mostly cancelled off-plan contracts)", **rm.get("by_source", {})))
    out.append(_c("S6 after complete-to", "ok", f"{man['rows_after_complete_to']} transactions dated after {man['complete_to']} "
                  "come from partial files and are never scored"))
    return out

# ---------------------------------------------------------------- one area's inputs
def check_area_inputs(S_all, tx_area, as_of, cfg, pack_hist=None):
    """S_all: the area's residential flat sales before price filters; tx_area: all its transactions."""
    out, d = [], cfg["data"]
    if len(S_all) == 0:
        return [_c("A0 data", "fail", "no residential sales in this area")]
    size, price = S_all["size"], S_all["price"]
    ppsm = price / size
    bad = ~(size.between(*d["size_sqm"]) & (price >= d["min_price_aed"]) & ppsm.between(*d["ppsm_aed"]))
    share = bad.mean()
    out.append(_c("A1 prices", "fail" if share > cfg["checks"]["max_bad_price_share"] else "ok",
                  f"{share:.1%} of residential sales have an impossible size, price or price per sq m and are left out",
                  left_out=int(bad.sum())))
    m = S_all[S_all.date <= as_of].groupby(S_all.date.dt.to_period("M")).size()
    rng = pd.period_range(as_of.to_period("M") - 35, as_of.to_period("M") - 1, freq="M")
    m = m.reindex(rng, fill_value=0)
    trail = m.rolling(12, min_periods=6).median().shift(1)
    gaps = [str(p) for p, v in m.items() if pd.notna(trail[p]) and trail[p] > 20 and v < cfg["checks"]["month_min_share"] * trail[p]]
    last12_empty = [str(p) for p in rng[-12:] if m[p] == 0]
    out.append(_c("A2 months", "fail" if last12_empty else ("warn" if gaps else "ok"),
                  ("no gaps in the last 36 months" if not gaps else f"months far below their usual sales: {', '.join(gaps)}")
                  + (f"; empty months in the last year: {', '.join(last12_empty)}" if last12_empty else "")))
    if pack_hist is not None and len(pack_hist):
        dl = tx_area[(tx_area.grp == "Sales") & (tx_area.reg == "Off-Plan Properties") & (tx_area.date <= as_of)]
        q_dld = dl.groupby(dl.date.dt.to_period("Q")).size()
        ph = pack_hist[(pack_hist.date <= as_of)]
        q_pack = ph.groupby(ph.date.dt.to_period("Q")).size()
        qs = [q for q in pd.period_range(as_of.to_period("Q") - 8, as_of.to_period("Q") - 1, freq="Q") if q_pack.get(q, 0) >= 50]
        ratios = {str(q): round(q_dld.get(q, 0) / q_pack[q], 2) for q in qs}
        lo, hi = cfg["checks"]["pack_ratio"]
        off = {q: r for q, r in ratios.items() if not lo <= r <= hi}
        out.append(_c("A3 DLD vs pack", "fail" if len(off) >= 2 else ("warn" if off else "ok"),
                      "DLD off-plan sales per quarter vs the area pack's registrations: "
                      + ("all within range" if not off else "out of range in " + ", ".join(f"{q} ({r})" for q, r in off.items())),
                      ratios=ratios))
    return out

# ---------------------------------------------------------------- outputs
SCORES = ["market_atlas", "asset", "pulse", "alpha", "gravity"]

def check_outputs(out, cfg, keys):
    res, pend = [], cfg["confidence"]["pending_below"]
    t = cfg["timing"]
    # O1 ranges
    bad = {s: int(((out[s] < 0) | (out[s] > 10)).sum()) for s in SCORES}
    badc = {s: int(((out[f"{s}_conf_pct"] < 0) | (out[f"{s}_conf_pct"] > 100)).sum()) for s in SCORES}
    n = sum(bad.values()) + sum(badc.values())
    res.append(_c("O1 ranges", "fail" if n else "ok", f"{n} scores or confidences outside 0–10 / 0–100"))
    # O2 no score without data
    shown_low = sum(int((out[s].notna() & (out[f"{s}_conf_pct"] < pend)).sum()) for s in SCORES)
    unscored_with_numbers = int((out.notes.str.startswith("not scored") & out[SCORES].notna().any(axis=1)).sum())
    scored_no_project = int((out.market_atlas_conf_pct.notna() & (out.dld_project_no.fillna("").astype(str) == "")).sum())
    n = shown_low + unscored_with_numbers + scored_no_project
    res.append(_c("O2 no score without data", "fail" if n else "ok",
                  f"{shown_low} scores shown under {pend}% confidence, {unscored_with_numbers} unscored rows with numbers, "
                  f"{scored_no_project} scored rows without a DLD project"))
    # O3 timing agrees with its rule
    s = out[out.timing.isin(["Buy", "Hold", "Wait"])]
    learned = s.timing_basis.eq("learned") if "timing_basis" in s else pd.Series(False, index=s.index)
    r, l = s[~learned], s[learned]
    buy_bad = r[(r.timing == "Buy") & ~((r.alpha >= t["buy_alpha_min"]) & (r._pulse_raw >= t["buy_pulse_min"]))]
    wait_bad = r[(r.timing == "Wait") & ~((r._pulse_raw < t["wait_pulse_below"]) & (r._mom < 0))]
    if len(l):   # learned Timing: Buy = top 30% Forward Score and path not negative; Wait = bottom 30% and path not positive
        path = l.path_next_12m_pct.fillna(0)
        ft = cfg.get("forward", {}).get("timing", {})
        top, bot = ft.get("buy_top", 0.3), ft.get("wait_bottom", 0.3)
        buy_bad = pd.concat([buy_bad, l[(l.timing == "Buy") & ~((l.forward_score >= 10 * (1 - top) - 0.1) & (path >= 0))]])
        wait_bad = pd.concat([wait_bad, l[(l.timing == "Wait") & ~((l.forward_score <= 10 * bot) & (path <= 0))]])
    pend_bad = out[(out.timing == "pending") & ~((out.market_atlas_conf_pct < pend) | (out.pulse_conf_pct < pend))]
    blank_bad = out[(out.timing.fillna("") == "") & out.market_atlas_conf_pct.notna()]
    n = len(buy_bad) + len(wait_bad) + len(pend_bad) + len(blank_bad)
    res.append(_c("O3 timing", "fail" if n else "ok", f"{n} Timing calls that break the Buy / Wait / pending rules"))
    # O4 keys: one row per key, every key present
    dup = int(out.engine_building_key.duplicated().sum())
    missing = len(set(keys.engine_key) - set(out.engine_building_key))
    res.append(_c("O4 keys", "fail" if dup or missing else "ok", f"{dup} duplicate keys, {missing} keys missing from the output"))
    # O5 project scores identical on each of the project's buildings
    sc = out[out.market_atlas_conf_pct.notna()]
    var = sc.groupby("dld_project_no").agg(a=("alpha", lambda v: v.nunique(dropna=False)), g=("gravity", lambda v: v.nunique(dropna=False)),
                                           r=("risk", "nunique"))
    n = int(((var.a > 1) | (var.g > 1) | (var.r > 1)).sum())
    res.append(_c("O5 project scores", "fail" if n else "ok", f"{n} projects whose Alpha, Gravity or Risk differs between its buildings"))
    # O6 composite recomputes from its parts
    mw = cfg["composites"]["market_atlas"]
    P = np.vstack([out._asset_raw, out._pulse_raw, out._alpha_raw]).T.astype(float); w = np.array([mw["asset"], mw["pulse"], mw["alpha"]])
    h = ~np.isnan(P)
    re = (np.nan_to_num(P) * w * h).sum(1) / np.where((w * h).sum(1) > 0, (w * h).sum(1), np.nan)
    diff = np.nanmax(np.abs(re - out._market_raw.astype(float).values)) if np.isfinite(re).any() else 0
    res.append(_c("O6 composite", "fail" if diff > 1e-6 else "ok", f"Market Atlas recomputed from its parts: largest difference {diff:.2e}"))
    # O7 inherited scores carry inferred trust
    inh = out[out.basis.fillna("").str.startswith("inherited")]
    lowb = cfg["confidence"]["low_below"]
    over = int((inh[[f"{s}_conf_pct" for s in SCORES]] >= lowb).any(axis=1).sum())
    res.append(_c("O7 inherited", "fail" if over else "ok",
                  f"{len(inh)} rows scored from a parent (new projects); {over} of them claim {lowb}%+ confidence"))
    return res

def diff_runs(new, old, jump):
    """watch flags for big moves since the previous published run (same area)"""
    if old is None:
        return {}, _c("O8 changes", "ok", "first run for this area: nothing to compare")
    o = old.set_index("engine_building_key"); n = new.set_index("engine_building_key")
    common = n.index.intersection(o.index)
    flags = {}
    for s in SCORES:
        if s not in o.columns:
            continue
        a, b = pd.to_numeric(o.loc[common, s], errors="coerce"), pd.to_numeric(n.loc[common, s], errors="coerce")
        moved = (b - a).abs() > jump
        for k in common[moved.values]:
            flags.setdefault(k, []).append(f"{s.replace('_', ' ')} {a[k]:.1f} → {b[k]:.1f}")
        appeared = a.isna() & b.notna(); gone = a.notna() & b.isna()
        for k in common[gone.values]:
            flags.setdefault(k, []).append(f"{s.replace('_', ' ')} {a[k]:.1f} → pending")
    new_keys = len(n.index.difference(o.index)); dropped = len(o.index.difference(n.index))
    lvl = "warn" if flags or dropped else "ok"
    return flags, _c("O8 changes", lvl, f"{len(flags)} buildings with a score moving over {jump} points or turning pending since the "
                     f"last run; {new_keys} new keys, {dropped} keys gone")

# ---------------------------------------------------------------- Customer Success outputs
def check_success(M, deals, acc, keys, cfg):
    res = []
    v = deals.multiple.notna()
    valued = v[~deals.odd_price].mean()
    res.append(_c("C1 valued", "fail" if valued < 0.95 else "ok", f"{valued:.1%} of deals have a value today"))
    odd = deals.odd_price.mean()
    res.append(_c("C2 odd prices", "warn" if odd > 0.01 else "ok", f"{odd:.2%} of deals priced far from their area and month: kept, not valued"))
    e = acc["median_abs_error_pct"]
    res.append(_c("C3 value accuracy", "fail" if e > 15 else ("warn" if e > 12 else "ok"),
                  f"value today vs the next real sale (0–6 months ahead): median error {e}%, {acc['within_20_pct']}% within 20%"))
    out_rng = int(((deals.multiple < 0.2) | (deals.multiple > 10)).sum())
    res.append(_c("C4 ROI range", "fail" if out_rng else "ok", f"{out_rng} deals with a multiple under 0.2x or over 10x"))
    r = deals.rating[deals.rating != ""].value_counts(normalize=True)
    bal = bool(len(r) == 5 and (r.sub(0.2).abs() <= 0.02).all())
    res.append(_c("C5 ratings", "ok" if bal else "fail", "rating classes A–E each hold a fifth of rated deals" if bal else f"rating mix off: {r.round(3).to_dict()}"))
    miss = len(set(keys.engine_key) - set(M.engine_building_key)); dup = int(M.engine_building_key.duplicated().sum())
    res.append(_c("C6 keys", "fail" if miss or dup else "ok", f"{miss} keys missing, {dup} duplicated in the map layer"))
    return res

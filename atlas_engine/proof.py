"""The proof step (10 Dec 2026): every score re-tested on the clean outcome, with each data update -> out/proof.json,
and the published accuracy figures (engine-accuracy.json) taken from it.

  python3 -m atlas_engine proof

Clean outcome: only sales after the score date. A project's median AED/m2 in the 6 months after the date against the
6 months starting 1 (or 3) years later, 3+ flat sales in each, against its area's median of the same. Earlier tests
compared with the 6-12 months the score itself read, so noise in those months (a cheap-looking median that later
'recovers') counted as a correct call; those figures were too high.

1. Project scores at past dates: Business Bay, JVC and Creek scored at the end of every March and September from 2014
   with today's settings (data/cache/proof/, scored once per date; new dates are added as they pass). The fair-value
   gap is left out at those dates (engine.py: list prices count only within 90 days of their date).
2. Forward Dubai-wide: the walk-forward (each year scored by a model trained on earlier years) on the clean outcome,
   against the simple rule (cheaper than its area first) on the same outcome, and the share of outcomes inside each
   project's range.
3. Live records: readings saved since 9-10 Dec 2026 (ratings, phase, Life) wait for their outcomes.
"""
import glob, json, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

KEEP = ["engine_building_key", "dld_project_no", "market_atlas", "asset", "pulse", "alpha", "gravity", "timing", "risk", "rating",
        "forward_score", "forward_vs_area_pct", "timing_learned", "timing_rule", "pulse_zone"]
RK = {r: i for i, r in enumerate(["AAA", "AA", "A", "BBB", "BB", "B", "C"])}


def _dates(end):
    out = []
    for y in range(2014, end.year + 1):
        for md in ("03-31", "09-30"):
            d = pd.Timestamp(f"{y}-{md}")
            if d + pd.Timedelta(days=365 + 182) <= end:        # the 1-year clean outcome must have arrived
                out.append(d)
    return out


def score_dates(B, areas, end, quiet=True):
    """score every area at every proof date not yet in the cache"""
    from .run import score
    from .today import forward_at
    C = f"{B}/data/cache/proof"
    os.makedirs(C, exist_ok=True)
    for d in _dates(end):
        ds = str(d.date())
        todo = [a for a in areas if not os.path.exists(f"{C}/{a}_{ds}.parquet")]
        if not todo:
            continue
        F = forward_at(B, d)
        for a in todo:
            try:
                T = score(B, a, as_of=ds, publish=False, record=False, quiet=True, forward=F)["table"]
                T = T[T.market_atlas.notna()][[c for c in KEEP if c in T.columns]].copy()
            except Exception as e:                            # an area with no sales yet at that date
                if not quiet:
                    print(ds, a, "not scored:", repr(e)[:120])
                T = pd.DataFrame(columns=KEEP)
            T["area_id"], T["as_of"] = a, ds
            for c in T.columns:
                if T[c].dtype == object:
                    T[c] = T[c].astype(str)
            T.to_parquet(f"{C}/{a}_{ds}.parquet", index=False)


def _flats(B, cfg, areas=None):
    from . import store
    dc = cfg["data"]
    t = store.load_tx(B, areas=areas, columns=["grp", "proc", "ptype", "sub", "area", "pn", "date", "price", "size"]) if areas else \
        store.load_tx(B, columns=["grp", "proc", "ptype", "sub", "area", "pn", "date", "price", "size"])
    for c in ("grp", "proc", "ptype", "sub"):
        t[c] = t[c].astype(str)
    S = t[(t.grp == "Sales") & t.proc.isin(dc["sales_procedures"]) & (t.ptype == "Unit") & t["sub"].isin(dc["residential_sub_types"])]
    S = S.dropna(subset=["date", "size", "price", "pn"]).copy()
    S["ppsm"] = S.price / S["size"]
    S = S[S["size"].between(*dc["size_sqm"]) & (S.price >= dc["min_price_aed"]) & S.ppsm.between(*dc["ppsm_aed"]) &
          (S.date <= pd.Timestamp(dc["complete_to"]))]
    S["pn"] = S.pn.astype(int)
    return S


def clean_outcome(S, pns, T, years, end):
    """log change of each project's median AED/m2: 6 months after T against the 6 months starting `years` later"""
    a, b = T + pd.Timedelta(days=365 * years), T + pd.Timedelta(days=365 * years + 182)
    if b > end:
        return pd.Series(np.nan, index=pns.index)
    med = lambda d0, d1: (lambda w: w["median"].where(w["size"] >= 3))(S[(S.date > d0) & (S.date <= d1)].groupby("pn").ppsm.agg(["median", "size"]))
    return np.log(pns.map(med(a, b)) / pns.map(med(T, T + pd.Timedelta(days=182))))


def project_scores(B, cfg, areas, end):
    S = _flats(B, cfg, [x for a in areas.values() for x in a["dld_areas"]])
    fs = [f for f in glob.glob(f"{B}/data/cache/proof/*.parquet")]
    T = pd.concat([pd.read_parquet(f) for f in fs if os.path.getsize(f) > 0], ignore_index=True)
    T = T[T.market_atlas.notna()] if "market_atlas" in T else T
    T["pn"] = pd.to_numeric(T.dld_project_no, errors="coerce")
    T = T.dropna(subset=["pn"])
    num = ["market_atlas", "asset", "pulse", "alpha", "gravity", "forward_score"]
    for c in num:
        T[c] = pd.to_numeric(T[c], errors="coerce")
    mode = lambda s: s.mode().iat[0] if s.notna().any() and len(s.mode()) else np.nan
    P = T.groupby(["area_id", "as_of", "pn"]).agg({**{c: "median" for c in num},
                                                    **{c: mode for c in ("rating", "timing", "timing_learned", "timing_rule", "risk")}}).reset_index()
    P["rating_rank"] = -P.rating.map(RK)
    P["pn"] = P.pn.astype(int)
    for k in (1, 3):
        P[f"out_{k}"] = np.nan
        for d, g in P.groupby("as_of"):
            P.loc[g.index, f"out_{k}"] = clean_outcome(S, g.pn, pd.Timestamp(d), k, end).values
        P[f"rel_{k}"] = P[f"out_{k}"] - P.groupby(["area_id", "as_of"])[f"out_{k}"].transform("median")
    res = {}
    for k in (1, 3):
        for s in ("forward_score", "alpha", "timing", "market_atlas", "rating_rank", "asset", "pulse", "gravity"):
            per = {}
            for d, g in P.groupby("as_of"):
                if s == "timing":
                    a, b = g[g.timing == "Buy"][f"rel_{k}"].dropna(), g[g.timing == "Wait"][f"rel_{k}"].dropna()
                    if len(a) >= 5 and len(b) >= 5:
                        per[d] = round(100 * (a.median() - b.median()), 1)
                    continue
                q = g[[s, f"out_{k}", "area_id"]].dropna()
                if len(q) >= 15:
                    per[d] = round(spearmanr(q.groupby("area_id")[s].rank(pct=True), q.groupby("area_id")[f"out_{k}"].rank(pct=True)).statistic, 3)
            v = list(per.values())
            res[f"{s}|{k}y"] = dict(mean=round(float(np.mean(v)), 3) if v else None, right=int(sum(x > 0 for x in v)), dates=len(v), by_date=per,
                                    unit="pts Buy minus Wait" if s == "timing" else "rank correlation inside the area")
        # Timing by the rule alone, for the bar
        per = {}
        for d, g in P.groupby("as_of"):
            a, b = g[g.timing_rule == "Buy"][f"rel_{k}"].dropna(), g[g.timing_rule == "Wait"][f"rel_{k}"].dropna()
            if len(a) >= 5 and len(b) >= 5:
                per[d] = round(100 * (a.median() - b.median()), 1)
        res[f"timing_rule|{k}y"] = dict(mean=round(float(np.mean(list(per.values()))), 1) if per else None, dates=len(per), by_date=per)
    return res, P


def forward_dubai(B, cfg, end):
    from . import forward
    forward.configure(B)
    Pn = pd.read_parquet(f"{B}/data/cache/forward_panel.parquet")
    H = forward.history(Pn, years=range(2017, end.year))
    S = _flats(B, cfg)
    H["clean"] = np.nan
    for T, g in H.groupby("T"):
        H.loc[g.index, "clean"] = clean_outcome(S, g.pn.astype(int), T, 1, end).values
    H["clean_rel"] = H.clean - H.groupby(["T", "area_l"]).clean.transform("median")
    q = H[H.clean_rel.notna()].copy()
    q["rule"] = -q.rel_area
    by = {}
    for Y, g in q.groupby(q["T"].dt.year):
        f_ = [gg[["s", "clean_rel"]].corr("spearman").iloc[0, 1] for _, gg in g.groupby("T") if len(gg) >= 15]
        r_ = [gg[["rule", "clean_rel"]].corr("spearman").iloc[0, 1] for _, gg in g.groupby("T") if len(gg) >= 15]
        w_ = [gg[["s", "clean_rel"]].corr("spearman").iloc[0, 1] for _, gg in g.groupby(["T", "area_l"]) if len(gg) >= 8]
        by[int(Y)] = dict(rank_dubai=round(float(np.nanmean(f_)), 3), rule=round(float(np.nanmean(r_)), 3), within_area=round(float(np.nanmean(w_)), 3))
    sp = q.groupby("T").s.rank(pct=True)
    top, bot = q[sp > 0.9].clean_rel.median(), q[sp <= 0.1].clean_rel.median()
    fifth = pd.cut(sp, [0, .2, .4, .6, .8, 1.0], labels=["bottom", "4th", "middle", "2nd", "top"], include_lowest=True)
    beat = (100 * (q.clean_rel > 0).groupby(fifth, observed=True).mean()).round().to_dict()
    # each project's range, fitted on earlier years only (as in forward.test_v2), checked on the clean outcome
    held = []
    for Y in sorted(q["T"].dt.year.unique()):
        past, te = H[(H["T"].dt.year < Y) & H.rel_t.notna()], q[q["T"].dt.year == Y].copy()
        if len(past) < 500:
            continue
        cur = forward.center_curve(past); a = forward.band_scale(past, cur)
        ctr = np.interp(te.s_pct, *cur)
        held.append(((te.clean_rel >= ctr - a * te.down ** forward.BAND_POW) & (te.clean_rel <= ctr + a * te.up ** forward.BAND_POW)).mean())
    vals = [v["rank_dubai"] for v in by.values()]
    return dict(years=f"{min(by)}–{max(by)}", by_year=by, rank_dubai=round(float(np.mean(vals)), 3), positive_years=int(sum(v > 0 for v in vals)),
                years_tested=len(vals), rule_rank_dubai=round(float(np.mean([v["rule"] for v in by.values()])), 3),
                within_area=round(float(np.mean([v["within_area"] for v in by.values()])), 3),
                top_vs_bottom_tenth_pts=round(100 * (top - bot), 1), beat_area_by_fifth_pct=beat,
                band_held_pct=round(100 * float(np.mean(held))) if held else None, cases=int(len(q)))


def live_records(B):
    out = {}
    for name, f in (("ratings", "registry/ratings.csv"), ("phase readings", "registry/phase_readings.csv"), ("Life readings", "registry/life_readings.csv")):
        if os.path.exists(f"{B}/{f}"):
            r = pd.read_csv(f"{B}/{f}")
            out[name] = dict(rows=int(len(r)), first=str(r.as_of.min()), last=str(r.as_of.max()),
                             note="waiting for outcomes: the first 12-month check is due a year after the first date")
    return out


def run(B, cfg, areas, score_missing=True):
    end = pd.Timestamp(cfg["data"]["complete_to"])
    if score_missing:
        score_dates(B, areas, end)
    proj, P = project_scores(B, cfg, areas, end)
    fwd = forward_dubai(B, cfg, end)
    doc = dict(engine=str(cfg["version"]), data_as_of=str(end.date()), report=str(pd.Timestamp.now().date()),
               outcome=("Clean: only sales after the score date (the 6 months after it against the 6 months starting 1 or 3 years "
                        "later, 3+ flat sales each), against the area's median of the same."),
               forward_dubai=fwd, project_scores=proj, live=live_records(B),
               dates=sorted(P.as_of.unique().tolist()), project_dates=int(len(P)))
    json.dump(doc, open(f"{B}/out/proof.json", "w"), indent=1, default=str)
    return doc

"""Health engine v1: makes sure the data behind every score is right, and that anyone can open it and fix it.

  1. Source grades     each data source graded A-E on completeness, freshness, cleanliness and trust
  2. Score inputs      for every key and score: the value, its confidence parts and the raw signals and counts behind it
  3. Scoring log       one row per run (data, settings and engine versions, counts, checks), plus every published score
  4. Watch flags       raised on big moves, then the cause is checked: new data, new settings, or unexplained (review)
  5. Accuracy tracker  the backtest results each score stands on, against the bar it must keep
  6. Health report     one page: sources, last runs, checks, open flags, accuracy
Files: health/ (sources.csv, scoring_log.csv, score_history.parquet, watch.csv, accuracy.csv, report.md, <area>/score_inputs.csv)
"""
import hashlib, json, os
import numpy as np
import pandas as pd
from . import store

GRADES = [(0.90, "A"), (0.75, "B"), (0.60, "C"), (0.40, "D"), (0.0, "E")]
SCORES = ["market_atlas", "asset", "pulse", "alpha", "gravity"]

def _grade(x):
    return next(g for lo, g in GRADES if x >= lo) if pd.notna(x) else ""

def _hash(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:12] if os.path.exists(path) else ""

def _dir(B, *p):
    d = os.path.join(B, "health", *p); os.makedirs(d, exist_ok=True); return d

# ------------------------------------------------------------------ 1. source grades
def source_grades(B, cfg, today, areas):
    man = store.manifest(B)
    hl, trust = cfg["confidence"]["half_life_days"], cfg["confidence"]["source_trust"]
    cov = {c["source"]: c for c in man["coverage"]}
    rows = []
    def add(name, kind, n, completeness, last, half_life, clean, tr, issues, scope=""):
        age = (today - pd.Timestamp(last)).days if last else np.nan
        fresh = 0.5 ** (age / half_life) if pd.notna(age) else np.nan
        score = np.prod([v for v in (completeness, fresh, clean, tr) if pd.notna(v)])
        rows.append(dict(source=name, kind=kind, scope=scope, rows=n, completeness=round(completeness, 3) if pd.notna(completeness) else np.nan,
                         last_data=str(last)[:10] if last else "", age_days=age, freshness=round(fresh, 3) if pd.notna(fresh) else np.nan,
                         cleanliness=round(clean, 4), trust=tr, score=round(score, 3), grade=_grade(score), issues="; ".join(i for i in issues if i)))
    tx = store.load_tx(B, columns=["src", "date", "price", "size"])
    for s in man["sources"]:
        d = tx[tx.src == s["source"]]
        c = cov[s["source"]]
        bad = (d.price.isna() | d["size"].isna() | (d.price <= 0)).mean() if len(d) else 0
        clean = 1 - bad - s["stray_header_rows"] / max(s["rows_read"], 1)
        issues = [f"{s['repeated_rows']:,} repeated rows removed" if s["repeated_rows"] else "",
                  f"{s['stray_header_rows']} stray header rows" if s["stray_header_rows"] else "",
                  "partial file: holds only part of its scope" if c["coverage"] < cfg["checks"]["source_min_coverage"] else ""]
        # rows kept in the store from this source (the newest snapshot wins on duplicates)
        add(s["source"], "DLD transactions", s["rows"], min(c["coverage"], 1.0), s["last"], hl["dld"], clean, trust["dld"], issues, c["scope"])
    cf = man["conflicting_duplicates"]
    R = store.load_rent(B)
    rb = man["rents"]
    re_ = cfg["data"].get("rent_export", {"name": "Ejari rent contracts, 8 Jul 2026 export", "date": "2026-07-08"})
    add(re_["name"], "Ejari rents", rb["rows"], 1.0, str(re_["date"]),
        hl["ejari"], 1 - (R.annual.isna() | R.sqm.isna() | (R.sqm <= 0)).mean(), trust["ejari"],
        [f"{rb['repeated_contracts']:,} repeated rows removed (one contract, several lines)", "areas extracted: " + ", ".join(rb["by_area"])])
    p = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False)
    keys = pd.read_csv(f"{B}/registry/keys.csv", dtype=str).fillna("")
    kp = set(keys[(keys.scope == "scored")].dld_project_no) - {""}
    have = len(kp & set(p.project_number.astype(str)))
    add("dld_projects (6 Jul 2026 export)", "DLD projects", len(p), have / max(len(kp), 1), "2026-07-06", 365, 1.0, trust["dld"],
        [f"{len(kp) - have} keyed projects missing (registered after the export)"])
    for aid, A in areas.items():
        pk = A["pack"]
        for f, kind, col in [("full/Active projects.csv", "area pack: projects", "Inspection date"),
                             ("full/Inspections.csv", "area pack: inspections", "inspection_date"),
                             ("hist/Off-plan registrations.csv", "area pack: registrations", "Registration date")]:
            fp = f"{B}/{pk}/{f}"
            if not os.path.exists(fp):
                continue
            d = pd.read_csv(fp, dtype=str)
            last = pd.to_datetime(d[col], errors="coerce").max()
            # registrations: compare with DLD off-plan sales per quarter (health check A3); others: assume complete
            add(f"{aid}: {f.split('/')[-1]}", kind, len(d), 1.0, str(last)[:10], 90, 1 - d.isna().all(axis=1).mean(), trust["area_pack"],
                ["single source (continentalclub.ae)"], A["name"])
    for f, nm in [("data/osm/bb_osm_all.geojson", "OSM outlines: Business Bay"), ("data/creek/island_outline.geojson", "OSM outlines: Creek Island")]:
        if os.path.exists(f"{B}/{f}"):
            add(nm, "outlines", np.nan, np.nan, None, 730, 1.0, 0.9, ["OpenStreetMap (ODbL)"])
    # keys: share of the area's flat sales in the last 12 months whose project has a key
    act = keys[keys.status == "active"]
    complete_to = pd.Timestamp(cfg["data"]["complete_to"])
    for aid, g in act.groupby("area_id"):
        t = store.load_tx(B, areas=areas[aid]["dld_areas"], columns=["grp", "ptype", "sub", "date", "pn"])
        t = t[(t.grp == "Sales") & (t.ptype == "Unit") & t["sub"].isin(["Flat", "Hotel Apartment"]) & (t.date > complete_to - pd.Timedelta(days=365)) & (t.date <= complete_to)]
        keyed = set(pd.to_numeric(g.dld_project_nos.str.split().explode(), errors="coerce").dropna())
        share = t.pn.isin(keyed).mean() if len(t) else np.nan
        add(f"registry: {aid}", "keys", len(g), share, None, 3650, 1.0, 1.0,
            [f"keys cover {share:.0%} of the DLD area's flat sales in the last 12 months" + (" (Creek Island is part of Al Khairan First)" if aid == "creek" else ""),
             f"{(g.kind == 'pin').sum()} pin keys", f"{(g.dld_project_no == '').sum()} keys with no DLD project (not residential or not linked)"],
            ", ".join(areas[aid]["dld_areas"]))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(_dir(B), "sources.csv"), index=False)
    return S, cf

# ------------------------------------------------------------------ 2. score inputs (drill-down)
def score_inputs(B, area_id, out, proj, cfg):
    o = out[out.market_atlas_conf_pct.notna()].copy()
    P = proj.copy(); P.index = P.index.astype(int)
    rows = []
    for _, r in o.iterrows():
        pn = int(float(r.dld_project_no)); p = P.loc[pn] if pn in P.index else None
        inh = str(r.basis).startswith("inherited")
        common = dict(engine_building_key=r.engine_building_key, dld_project_no=pn, name=r.get("name", ""), basis=r.basis)
        sig = {
            "asset": dict(value=r.asset, conf=r.asset_conf_pct, coverage=r._cov_asset, sample_n=r._n12, trust=r._trust,
                          signals=f"price level {r._price:,.0f} AED/sq m; 3-year growth " + (f"{r._growth:+.1%}/yr" if pd.notna(r._growth) else "none"),
                          sources="DLD sales" + (" (parent)" if inh else "")),
            "pulse": dict(value=r.pulse, conf=r.pulse_conf_pct, coverage=r._cov_pulse, sample_n=r._n12, trust=r._trust,
                          signals=(f"activity {r._act:.2f} (90-day sales vs a quarter of the year); price change {r._mom:+.1%}" if pd.notna(r._act) else "waits for own sales"),
                          sources="DLD sales"),
            "alpha": dict(value=r.alpha, conf=r.alpha_conf_pct, coverage=p.cov_alpha if p is not None else np.nan,
                          sample_n=p.n_alpha if p is not None else np.nan, trust=1.0,
                          signals=(f"yield {p['yield']:.2%}" if p is not None and pd.notna(p["yield"]) else "yield none") + "; " +
                                  (f"fair-value gap {p.fv_gap:+.1f}%" if p is not None and pd.notna(p.fv_gap) else "fair-value gap none") + "; " +
                                  ("gravity gap " + ("yes" if p is not None and pd.notna(p.gravity) else "none")),
                          sources="DLD sales, Ejari rents, area pack list prices"),
            "gravity": dict(value=r.gravity, conf=r.gravity_conf_pct, coverage=p.cov_gravity if p is not None else np.nan,
                            sample_n=p.n24 if p is not None else np.nan, trust=1.0,
                            signals=("; ".join(f"{k} {p[k]:.3f}" for k in ["gift_rate", "renewal", "formation", "mortgage_share", "resist_2020"]
                                               if p is not None and pd.notna(p[k])) or "none"),
                            sources="DLD sales, gifts, mortgages; Ejari renewals"),
            "market_atlas": dict(value=r.market_atlas, conf=r.market_atlas_conf_pct, coverage=np.nan, sample_n=np.nan, trust=np.nan,
                                 signals="0.45 Asset + 0.30 Pulse + 0.25 Alpha (present parts)", sources="engine scores"),
        }
        for s, d in sig.items():
            rows.append(dict(common, score=s, value=d["value"], conf_pct=d["conf"], shown=pd.notna(d["value"]),
                             coverage=round(float(d["coverage"]), 3) if pd.notna(d["coverage"]) else np.nan,
                             sample_n=d["sample_n"], freshness=round(float(r._fresh_dld), 3), trust=d["trust"],
                             signals=d["signals"], sources=d["sources"]))
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(_dir(B, area_id), "score_inputs.csv"), index=False)
    return D

# ------------------------------------------------------------------ 3-4. scoring log, history, watch flags
def record_run(B, area_id, stamp, out, summ, checks, flags, prev_run, cfg):
    log_f = os.path.join(_dir(B), "scoring_log.csv")
    st = summ
    row = dict(run_id=stamp, area=area_id, run_date=out.run_date.iat[0], as_of=st["as_of"], engine_version=out.engine_version.iat[0],
               config_hash=_hash(f"{B}/atlas_engine/config/engine.yaml"), data_hash=_hash(f"{B}/{store.STORE}/manifest.json"),
               keys_hash=_hash(f"{B}/registry/keys.csv"),
               keys=st["rows"], scored=st["scored"], market_shown=st["market_atlas_shown"], new_projects=st["new_projects_inherited"],
               timing=json.dumps(st["timing"]), fails=";".join(c["id"] for c in checks if c["level"] == "fail"),
               warnings=";".join(c["id"] for c in checks if c["level"] == "warn"), published=st["published"], watch_flags=len(flags))
    L = pd.concat([pd.read_csv(log_f), pd.DataFrame([row])], ignore_index=True) if os.path.exists(log_f) else pd.DataFrame([row])
    L.to_csv(log_f, index=False)
    if st["published"]:
        h_f = os.path.join(_dir(B), "score_history.parquet")
        keep = ["engine_building_key", "dld_project_no"] + [c for s in SCORES for c in (s, f"{s}_conf_pct")] + ["timing", "risk", "basis"]
        H = out[keep].copy(); H["area"] = area_id; H["run_id"] = stamp; H["as_of"] = st["as_of"]; H["engine_version"] = row["engine_version"]
        H["dld_project_no"] = H.dld_project_no.astype(str)
        for c in [c for s in SCORES for c in (s, f"{s}_conf_pct")]:
            H[c] = pd.to_numeric(H[c], errors="coerce").astype(float)
        if os.path.exists(h_f):
            H = pd.concat([pd.read_parquet(h_f), H], ignore_index=True)
        H.to_parquet(h_f, index=False)
    # watch flags: raise, then check the cause
    w_f = os.path.join(_dir(B), "watch.csv")
    W = pd.read_csv(w_f) if os.path.exists(w_f) else pd.DataFrame(columns=["flag_id", "area", "engine_building_key", "raised_run", "what", "cause", "status"])
    prev_cfg = prev_data = prev_keys = prev_log = None
    if prev_run:
        prev_log = L[(L.run_id.astype(str) == str(prev_run)) & (L.area == area_id)]
        if len(prev_log):
            prev_cfg, prev_data = prev_log.config_hash.iat[0], prev_log.data_hash.iat[0]
            prev_keys = prev_log.keys_hash.iat[0] if "keys_hash" in prev_log else None
    new = []
    changed = []
    if prev_data and prev_data != row["data_hash"]:
        changed.append("data (new or corrected transactions)")
    if prev_cfg and prev_cfg != row["config_hash"]:
        changed.append("engine settings")
    if prev_keys is not None and pd.notna(prev_keys) and prev_keys != row["keys_hash"]:
        changed.append(f"keys ({int(row['keys']) - int(prev_log['keys'].iat[0]):+d})")
    if prev_log is not None and len(prev_log) and str(prev_log.engine_version.iat[0]) != str(row["engine_version"]):
        changed.append("engine version")
    for k, what in flags.items():
        if prev_run is None:
            cause, status = "no earlier run to compare", "explained"
        elif changed:
            cause, status = "changed since the last run: " + ", ".join(changed), "explained"
        else:
            cause, status = "same data, settings and keys, yet the score moved: review the engine code", "open"
        new.append(dict(flag_id=f"{stamp}-{k}", area=area_id, engine_building_key=k, raised_run=stamp, what="; ".join(what), cause=cause, status=status))
    if new:
        W = pd.concat([W, pd.DataFrame(new)], ignore_index=True)
    W.to_csv(w_f, index=False)
    return row

# ------------------------------------------------------------------ 5. accuracy tracker
def _last_challenge(B):
    f = f"{B}/health/challenges.json"
    if not os.path.exists(f):
        return ""
    c = json.load(open(f))[-1]
    return f"; last challenge {c['date']}: {len(c['tested']) - 1} set-ups tested, promoted: {c['promoted'] or 'none'}"

def accuracy(B):
    rows = []
    def add(score, metric, value, bar, better, source, note=""):
        ok = (value <= bar) if better == "lower" else (value >= bar)
        rows.append(dict(score=score, metric=metric, value=value, bar=bar, status="ok" if ok else "below the bar", source=source, note=note))
    a = json.load(open(f"{B}/out/backtest_asset_v1.json"))["v1 = dev+recent+reg"]["all"]
    add("Asset", "fair value: median error vs the next real sale (%)", a["median_abs_error_pct"], 12.0, "lower", "out/backtest_asset_v1.json",
        f"{a['sales']:,} sales from 2010; {a['within_20pct']}% within 20%")
    add("Pulse", "rank correlation with next-year sales (2020–2025)", 0.33, 0.20, "higher", "Pulse backtest, 5 Dec 2026 (70% activity, 30% price change)",
        "right direction in 95% of quarters")
    r = json.load(open(f"{B}/out/backtest_risk_v11.json"))
    add("Risk", "separates late from on-time handovers (0.5 = chance), test years", r["auc"]["combined"]["test 2017–2021"], 0.55, "higher",
        "out/backtest_risk_v11.json", "construction-evidence rules not backtested")
    add("Gravity", "beats cheapness and momentum in the 2020 test", 0.0, 1.0, "higher", "out/backtest_gravity.json, gravity_v2_districts.json",
        "failed: held at 10% of Alpha until direct commitment data is tested")
    rp = json.load(open(f"{B}/out/replay_new_projects.json"))["price"]
    add("New projects", "borrowed price: median error vs first 6 months of sales (%)", round(100 * rp["median_abs_error_inherited"], 1), 12.0, "lower",
        "out/replay_new_projects.json", f"{rp['projects_with_10_sales_in_6_months']} launches 2024–25; {round(100 * rp['within_15pct_inherited'])}% within 15%")
    add("Alpha", "top-fifth vs bottom-fifth next-year price change", np.nan, np.nan, "higher", "not run", "needs historical asking prices")
    f = f"{B}/out/value_walkforward.json"
    if os.path.exists(f):
        v = json.load(open(f))
        add("Fair price (trained)", f"median error vs the next real sale, Dubai-wide, {v['halves']} half-years from 2023 (walk-forward, %)",
            v["mean_model_err_pct"], v["mean_ladder_err_pct"], "lower", "out/value_walkforward.json",
            f"bar = the comparable ladder it replaced ({v['mean_ladder_err_pct']}%); better in {v['halves_better']} of {v['halves']} half-years; "
            + (f"newest, {v['newest']['test']}: {v['newest']['model']}% vs {v['newest']['ladder']}%, the value used {v['newest']['mix_used']}% — "
               f"{v['newest']['note']}; " if "newest" in v else "")
            + f"in Customer Success: Creek {v['areas']['creek']}, Business Bay {v['areas']['bb']}, JVC {v['areas']['jvc']} (model vs ladder)")
    f = f"{B}/out/forward_walkforward.json"
    if os.path.exists(f):
        ft = json.load(open(f))["test"]
        add("Forward Score", "rank correlation with the next 12 months' price change vs its area, Dubai-wide, 2017–2025 (walk-forward)",
            ft["mean_rank_dubai"], 0.15, "higher", "out/forward_walkforward.json",
            f"{ft.get('version', '')}; positive in {ft['years_positive']} of {ft['years']} years; within an area {ft['mean_rank_within_area']}; "
            f"top tenth beat the bottom tenth by {ft.get('top_minus_bottom_tenth_pts', ft.get('top_minus_bottom_decile_pts'))} pts; "
            f"each project's band held {round(100 * ft['band_holds'])}% (aim 60%); the market's own move is not predicted")
    f = f"{B}/out/forward_live_check.json"
    if os.path.exists(f):
        lc = json.load(open(f))
        add("Forward Score, live (interim)", f"rank vs the change vs area so far: prediction of {lc['predicted_on']} checked on {lc['checked_on']} "
            f"({lc['months']} of 12 months)", lc["rank"], 0.15, "higher", "out/forward_live_check.json",
            f"{lc['projects']} projects; Buy {lc['timing'].get('Buy', {}).get('median_vs_area_pts')} pts vs Wait "
            f"{lc['timing'].get('Wait', {}).get('median_vs_area_pts')} pts so far; interim, the test is at 12 months")
    f = f"{B}/out/timing_test.json"
    if os.path.exists(f):
        tt = json.load(open(f))
        add("Timing (learned)", "Buy minus Wait, next 12 months vs area, same Creek/BB/JVC projects at 3 past dates (pts)",
            tt["learned"]["buy_minus_wait_pts"], tt["rule"]["buy_minus_wait_pts"], "higher", "out/timing_test.json",
            f"bar = the old rule ({tt['rule']['buy_minus_wait_pts']} pts); learned by date {tt['learned']['by_date']}, rule {tt['rule']['by_date']}; "
            f"{tt['projects']} project-dates")
    f = f"{B}/health/learning_log.csv"
    if os.path.exists(f):
        L = pd.read_csv(f)
        if len(L):
            last = L.tail(4)
            add("Learning loop", "reviewed predictions: mean rank of the last 4 reviewed quarters", round(last["rank"].mean(), 3), 0.15, "higher",
                "health/learning_log.csv, health/challenges.json",
                f"{len(L)} prediction dates reviewed ({L.predicted_on.min()} to {L.predicted_on.max()}); bands held {round(100 * L.band_held.mean())}%; "
                f"Buy minus Wait {round(L.buy_minus_wait_pts.mean(), 1)} pts on average" + _last_challenge(B))
    f = f"{B}/out/rating_test_2025.json"
    if os.path.exists(f):
        rt = json.load(open(f))
        add("Rating", "rank correlation of Market Atlas with the next 12 months' price change (May 2025 → May 2026)",
            rt["rank_corr_market_atlas_vs_change"], 0.10, "higher", "out/rating_test_2025.json, out/rating_parts_test.json",
            "does not rise step by step; Asset (price level) runs against growth in both test years; "
            "A and above had the fewest falls (2 of 14, none over 5%)")
    A = pd.DataFrame(rows)
    A.loc[A.score.isin(["Alpha"]), "status"] = "not tested"
    A.to_csv(os.path.join(_dir(B), "accuracy.csv"), index=False)
    return A

# ------------------------------------------------------------------ 6. report
def report(B, cfg, areas, today):
    accuracy_json(B, cfg, areas, today)
    S, cf = source_grades(B, cfg, today, areas)
    A = accuracy(B)
    L = pd.read_csv(os.path.join(B, "health", "scoring_log.csv")) if os.path.exists(os.path.join(B, "health", "scoring_log.csv")) else pd.DataFrame()
    W = pd.read_csv(os.path.join(B, "health", "watch.csv")) if os.path.exists(os.path.join(B, "health", "watch.csv")) else pd.DataFrame()
    md = [f"# Atlas Engine health — {today.date()}", "",
          f"Engine {cfg['version']}; scores dated {cfg['data']['complete_to']} (the last complete DLD day).", "", "## Data sources", "",
          "| Source | Rows | Complete | Last data | Age (days) | Fresh | Clean | Trust | Grade | Issues |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in S.itertuples():
        md.append(f"| {r.source} | {'' if pd.isna(r.rows) else f'{int(r.rows):,}'} | {'' if pd.isna(r.completeness) else f'{r.completeness:.0%}'} | "
                  f"{r.last_data} | {'' if pd.isna(r.age_days) else int(r.age_days)} | {'' if pd.isna(r.freshness) else f'{r.freshness:.2f}'} | "
                  f"{r.cleanliness:.3f} | {r.trust} | **{r.grade}** | {r.issues} |")
    md += ["", f"DLD corrections between snapshots: {cf['total']} transactions (the newest snapshot's values are used).", "",
           "## Last run per area", "", "| Area | Run | Keys | Scored | Market Atlas shown | New projects | Timing | Failed | Warnings | Published |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    if len(L):
        for aid, g in L.groupby("area"):
            r = g.iloc[-1]; r = r.to_dict(); r = type("R", (), r)
            md.append(f"| {areas[aid]['name']} | {r.run_id} | {getattr(r, "keys")} | {r.scored} | {r.market_shown} | {r.new_projects} | {r.timing} | "
                      f"{r.fails if isinstance(r.fails, str) else ''} | {r.warnings if isinstance(r.warnings, str) else ''} | {r.published} |")
    md += ["", "## Accuracy", "", "| Score | Measure | Result | Bar | Status | Note |", "|---|---|---|---|---|---|"]
    for r in A.itertuples():
        md.append(f"| {r.score} | {r.metric} | {'' if pd.isna(r.value) else r.value} | {'' if pd.isna(r.bar) else r.bar} | {r.status} | {r.note} |")
    md += ["", "## Customer Success layer", "", "| Area | Value today vs next real sale (median error) | Within 20% | Checks |", "|---|---|---|---|"]
    for aid in areas:
        f = os.path.join(B, "health", aid, "success_checks.json")
        if os.path.exists(f):
            c = json.load(open(f)); a_ = c["accuracy"]
            md.append(f"| {areas[aid]['name']} | {a_['median_abs_error_pct']}% | {a_['within_20_pct']}% | "
                      + ", ".join(f"{x['id'].split()[0]} {x['level']}" for x in c["checks"]) + " |")
    open_w = W[W.status == "open"] if len(W) else W
    md += ["", "## Watch flags", "", f"{len(W)} raised in total, {len(open_w)} open."]
    for r in (open_w.itertuples() if len(open_w) else []):
        md.append(f"- {r.area} {r.engine_building_key}: {r.what} — {r.cause}")
    open(os.path.join(_dir(B), "report.md"), "w").write("\n".join(md) + "\n")
    return S, A


# ------------------------------------------------------------------ engine-accuracy.json (for the Lens; written with every run)
def accuracy_json(B, cfg, areas, today):
    """The test results in the shape the Lens reads (atlas-lens data/engine/engine-accuracy.json); extra keys are additive."""
    A = accuracy(B).set_index("score")
    st = lambda k: str(A.loc[k, "status"]) if k in A.index else "not run"
    out = {"note": "The Atlas Engine's own test results, written by the engine with every run (its health report: Atlas project, "
                   "claude/atlas-engine-health.md). The Lens shows them; it computes nothing.",
           "engine": cfg["version"], "report": str(pd.Timestamp(today).date()), "data_as_of": str(cfg["data"]["complete_to"])}
    f = f"{B}/out/forward_walkforward.json"
    if os.path.exists(f):
        ft = json.load(open(f))["test"]
        yrs = [y["year"] for y in ft.get("by_year", [])]
        out["forward"] = {"measure": "rank correlation with the next 12 months' price change vs its area, Dubai-wide, walk-forward",
                          "years": f"{min(yrs)}–{max(yrs)}" if yrs else "", "result": ft["mean_rank_dubai"], "bar": 0.15, "status": st("Forward Score"),
                          "positive_years": ft["years_positive"], "years_tested": ft["years"], "within_area": ft["mean_rank_within_area"],
                          "top_vs_bottom_tenth_pts": ft.get("top_minus_bottom_tenth_pts"), "band_held_pct": round(100 * ft["band_holds"]),
                          "band_aim_pct": round(100 * cfg.get("forward", {}).get("band_target", 0.6)), "note": "the market's own move is not predicted"}
        lf = f"{B}/out/forward_live_check.json"
        if os.path.exists(lf):
            lc = json.load(open(lf))
            out["forward"]["live"] = {"predicted_on": lc["predicted_on"], "checked_on": lc["checked_on"], "months": lc["months"],
                                      "projects": lc["projects"], "result": lc["rank"],
                                      "buy_vs_area_pts": lc["timing"].get("Buy", {}).get("median_vs_area_pts"),
                                      "wait_vs_area_pts": lc["timing"].get("Wait", {}).get("median_vs_area_pts"),
                                      "note": "interim: the prediction is for 12 months; this is the half-way look, not the test"}
    f = f"{B}/out/timing_test.json"
    if os.path.exists(f):
        tt = json.load(open(f))
        out["timing"] = {"measure": "Buy minus Wait, next 12 months vs area, same Creek/BB/JVC projects at 3 past dates",
                         "result_pts": tt["learned"]["buy_minus_wait_pts"], "bar_pts": tt["rule"]["buy_minus_wait_pts"], "status": st("Timing (learned)"),
                         "dates": len(tt["learned"]["by_date"]), "by_date": tt["learned"]["by_date"], "rule_by_date": tt["rule"]["by_date"],
                         "project_dates": tt["projects"]}
    f = f"{B}/health/learning_log.csv"
    if os.path.exists(f):
        L = pd.read_csv(f)
        out["learning"] = {"dates_reviewed": int(len(L)), "from": str(L.predicted_on.min()), "to": str(L.predicted_on.max()),
                           "band_held_pct": round(100 * L.band_held.mean()), "buy_minus_wait_pts": round(L.buy_minus_wait_pts.mean(), 1),
                           "recent_rank": round(L.tail(4)["rank"].mean(), 3), "status": st("Learning loop")}
        cf = f"{B}/health/challenges.json"
        if os.path.exists(cf):
            c = json.load(open(cf))[-1]
            out["learning"]["last_challenge"] = {"date": c["date"], "set_ups_tested": len(c["tested"]) - 1, "promoted": c["promoted"]}
    if "Rating" in A.index:
        out["rating"] = {"measure": str(A.loc["Rating", "metric"]), "result": float(A.loc["Rating", "value"]), "bar": float(A.loc["Rating", "bar"]),
                         "status": st("Rating"), "note": "does not rise step by step; A and above had the fewest falls (2 of 14, none over 5%)"}
    out["gravity"] = {"measure": "beats cheapness and momentum in the 2020 test", "status": st("Gravity"),
                      "note": "held at 10% of Alpha until direct commitment data is tested"}
    f = f"{B}/out/value_walkforward.json"
    if os.path.exists(f):
        v = json.load(open(f))
        by_area = {}
        for aid, a in areas.items():
            sf = f"{B}/health/{aid}/success_checks.json"
            if os.path.exists(sf):
                acc = json.load(open(sf)).get("accuracy", {})
                if "median_abs_error_pct" in acc:
                    by_area[a["name"]] = acc["median_abs_error_pct"]
        out["fair_price"] = {"measure": f"median error vs the next real sale, Dubai-wide, {v['halves']} half-years from 2023 (walk-forward, %)",
                             "result_pct": v["mean_model_err_pct"], "bar_pct": v["mean_ladder_err_pct"], "status": st("Fair price (trained)"),
                             "half_years_better": v["halves_better"], "half_years": v["halves"], "by_area_pct": by_area,
                             "by_area_window": v.get("areas_window", "")}
        if "newest" in v:
            n = v["newest"]
            out["fair_price"]["newest"] = {"window": n["test"], "sales": n["sales"], "model_pct": n["model"], "old_method_pct": n["ladder"],
                                           "value_used_pct": n["mix_used"], "note": n["note"]}
    # the proof step's clean figures replace the older tests where it has run (atlas_engine/proof.py, 10 Dec 2026)
    pf = f"{B}/out/proof.json"
    if os.path.exists(pf):
        pr = json.load(open(pf)); fd, ps = pr["forward_dubai"], pr["project_scores"]
        ok = lambda r, bar, right, n: "ok" if r is not None and r > bar and int(right) >= 2 * n / 3 else "below the bar"
        out["forward"] = {"measure": "rank correlation with the price change over the next year vs its area, Dubai-wide, walk-forward; "
                                     "clean outcome (only sales after the score date)",
                          "years": fd["years"], "result": fd["rank_dubai"], "bar": fd["rule_rank_dubai"],
                          "bar_is": "the simple rule (cheaper than its area first) on the same outcome",
                          "status": ok(fd["rank_dubai"], fd["rule_rank_dubai"], fd["positive_years"], fd["years_tested"]),
                          "positive_years": fd["positive_years"], "years_tested": fd["years_tested"], "within_area": fd["within_area"],
                          "top_vs_bottom_tenth_pts": fd["top_vs_bottom_tenth_pts"], "band_held_pct": fd["band_held_pct"],
                          "band_aim_pct": round(100 * cfg.get("forward", {}).get("band_target", 0.6)),
                          "beat_area_by_fifth_pct": fd["beat_area_by_fifth_pct"],
                          "engine_areas": {"rank_1y": ps["forward_score|1y"]["mean"], "right_1y": f"{ps['forward_score|1y']['right']} of {ps['forward_score|1y']['dates']}",
                                           "rank_3y": ps["forward_score|3y"]["mean"], "right_3y": f"{ps['forward_score|3y']['right']} of {ps['forward_score|3y']['dates']}"},
                          "note": (f"only just ahead of the simple rule across Dubai; inside Business Bay, JVC and Creek "
                                   f"{ps['forward_score|1y']['mean']:+} over 1 year and {ps['forward_score|3y']['mean']:+} over 3. "
                                   "Until 10 Dec 2026 this file showed +0.25, from a test whose outcome reused the months the score read."),
                          **({"live": out["forward"]["live"]} if "live" in out.get("forward", {}) else {})}
        t1, tr = ps["timing|1y"], ps["timing_rule|1y"]
        common = sorted(set(t1["by_date"]) & set(tr["by_date"]))
        out["timing"] = {"measure": "Buy minus Wait, price change over the next year vs area, Creek/BB/JVC projects at past dates; clean outcome",
                         "result_pts": round(t1["mean"], 1), "bar_pts": 0, "status": ok(t1["mean"], 0, t1["right"], t1["dates"]),
                         "dates": t1["dates"], "positive_dates": t1["right"], "by_date": t1["by_date"], "project_dates": pr["project_dates"],
                         "three_years_pts": round(ps["timing|3y"]["mean"], 1),
                         "note": (f"beats the simple rule where both can be measured: {np.mean([t1['by_date'][d] for d in common]):.1f} against "
                                  f"{np.mean([tr['by_date'][d] for d in common]):.1f} pts on {len(common)} dates") if common else ""}
        r1 = ps["rating_rank|1y"]
        out["rating"] = {"measure": "rank correlation of the rating with the price change over the next year inside its area, Creek/BB/JVC at past dates; clean outcome",
                         "result": r1["mean"], "bar": 0.1, "status": ok(r1["mean"], 0.1, r1["right"], r1["dates"]),
                         "note": "read the rating as quality, not timing; engine v3 (side by side) rates by Outlook instead"}
        g1 = ps["gravity|1y"]
        out["gravity"] = {"measure": "area Gravity across Dubai's areas (phase reading, People, Life); project Gravity inside Alpha",
                          "status": "ok for the area layers; below the bar for project Gravity",
                          "note": (f"area layers passed (phase reading +0.25 on 2021-2023, People in falls 4 of 5 years, Life +0.16 over 3 years); "
                                   f"project Gravity {g1['mean']:+} inside areas, so engine v3 drops it")}
        if "learning" in out:
            out["learning"]["note"] = "measured with the older outcome that reused the months the score read; the clean figures are under forward"
        out["proof"] = {"report": pr["report"], "outcome": pr["outcome"], "project_dates": pr["project_dates"], "dates": len(pr["dates"]), "live": pr["live"]}
    json.dump(out, open(f"{B}/out/engine-accuracy.json", "w"), ensure_ascii=False, indent=2)
    return out

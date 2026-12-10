"""Atlas Engine CLI.

  python3 -m atlas_engine build-store                 rebuild data/store from every source, with source checks
  python3 -m atlas_engine migrate-keys                one-time: Creek + Business Bay keys into registry/
  python3 -m atlas_engine add-project AREA --pn N [--lat .. --lon .. --name ..]
  python3 -m atlas_engine add-area-pins AREA          key every pinned project in the area's pack
  python3 -m atlas_engine score AREA [--legacy] [--as-of YYYY-MM-DD] [--no-publish]
  python3 -m atlas_engine why                         each published score broken into its parts -> out/engine-why.json
  python3 -m atlas_engine graph                       the engine as boxes and arrows for the Desk's Engine tab -> out/engine-graph.json
  python3 -m atlas_engine proof                       every score re-tested on the clean outcome -> out/proof.json, engine-accuracy.json
  python3 -m atlas_engine v3                          engine v3 side by side (Outlook, odds, rating v3, area layer) -> out/v3/
  python3 -m atlas_engine life                        Life Gravity for every area and engine building -> out/engine-life.json
  python3 -m atlas_engine phase                       Dubai market phase and each area's phase reading -> out/engine-phase.json
  python3 -m atlas_engine today                       Yesterday / Today / Tomorrow (and the phase) for the Desk -> out/engine-today.json
  python3 -m atlas_engine publish [--to APP_REPO]     copy the app's files (maps, Forward list, accuracy) + manifest

A scoring run writes runs/AREA/<stamp>/ (scores.csv, project_signals.csv, checks.json, summary.json). If no check
fails, the scores are published to the area's output file; a failed run is kept for inspection and not published.
"""
import argparse, json, os, shutil, sys
import numpy as np
import pandas as pd
import yaml
from . import store, registry, engine, checks, health, success, rating, mapfile

FORWARD_COLS = ["forward_score", "forward_vs_area_pct", "forward_low_pct", "forward_high_pct", "forward_conf_pct", "area_trend_12m_pct",
                "lookalike_vs_area_pct", "lookalike_beat_area_pct", "lookalike_projects", "path_stage", "path_next_12m_pct",
                "path_vs_usual_pts", "timing_learned", "forward_reasons"]

def load_cfg(B):
    cfg = yaml.safe_load(open(f"{B}/atlas_engine/config/engine.yaml"))
    areas = yaml.safe_load(open(f"{B}/atlas_engine/config/areas.yaml"))
    return cfg, areas

def pack_hist(B, pack):
    f = f"{B}/{pack}/hist/Off-plan registrations.csv"
    if not os.path.exists(f):
        return None
    h = pd.read_csv(f, dtype=str)
    h = h[h["Registration type"] == "Sale"].copy()
    h["date"] = pd.to_datetime(h["Registration date"], errors="coerce")
    return h

def score(B, area_id, legacy=False, as_of=None, publish=True, run_date=None, version=None, quiet=False, ctx=None, keys=None, areas_override=None,
          record=None, forward=None):
    cfg, areas = load_cfg(B)
    areas = areas_override or areas
    record = (publish and not legacy) if record is None else record
    run_date = pd.Timestamp(run_date or pd.Timestamp.today().normalize())
    R = engine.score_area(B, area_id, cfg, areas, run_date, as_of=as_of, legacy=legacy, version=version, ctx=ctx, keys=keys)
    out, A = R["out"], areas[area_id]
    if not legacy:
        out = R["out"] = rating.rate(B, area_id, cfg, areas, R)
        dvf = cfg["data"].get("developers_file")
        if dvf and os.path.exists(f"{B}/{dvf}"):     # developer details (shown, not scored): DLD developers list via the project register
            dvd = pd.DataFrame(json.load(open(f"{B}/{dvf}")))
            dvd["num"] = pd.to_numeric(dvd.developer_number, errors="coerce"); dvd = dvd.dropna(subset=["num"]).drop_duplicates("num").set_index("num")
            reg = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False).fillna("")
            reg["pn"] = pd.to_numeric(reg.project_number, errors="coerce"); reg = reg.dropna(subset=["pn"]).drop_duplicates("pn").set_index("pn")
            dn = pd.to_numeric(pd.to_numeric(out.dld_project_no, errors="coerce").map(reg.developer_number), errors="coerce")
            out["developer_name"] = dn.map(dvd.developer_name_en).fillna(pd.to_numeric(out.dld_project_no, errors="coerce").map(reg.developer_name)).fillna("")
            out["developer_registered"] = dn.map(dvd.registration_date).fillna("")
            out["developer_licence_expiry"] = dn.map(dvd.license_expiry_date).fillna("")
        ff = f"{B}/out/forward_scores.csv"
        if forward is not None or os.path.exists(ff):      # Forward Score (project level): expected 12-month change vs its area
            F = forward.set_index("pn") if forward is not None else pd.read_csv(ff).set_index("pn")   # `forward`: Forward at another date
            pn = pd.to_numeric(out.dld_project_no, errors="coerce")
            shown = out.market_atlas_conf_pct.notna()
            for c in FORWARD_COLS:
                if c in F:
                    txt = F[c].dtype == object
                    out[c] = np.where(shown, pn.map(F[c]), "" if txt else np.nan)
                    if txt:
                        out[c] = out[c].fillna("")
            out["forward_reasons"] = np.where(shown & pn.map(F["forward_score"]).isna(), "pending: fewer than 10 flat sales in the last 6 months",
                                              out.forward_reasons.fillna(""))
            if cfg["timing"].get("mode") == "learned":
                lt = pn.map(F["timing_learned"])
                out["timing_rule"] = out.timing
                use = shown & lt.notna() & (out.timing != "pending")
                out["timing"] = np.where(use, lt, out.timing)
                out["timing_basis"] = np.where(use, "learned", np.where(out.timing.isin(["Buy", "Hold", "Wait"]), "rule", ""))
    # ---- checks
    res = checks.check_area_inputs(R["S_raw"], R["tx"], R["as_of"], cfg, pack_hist(B, A["pack"]))
    res += checks.check_outputs(out, cfg, R["keys"])
    if not legacy:
        res.append(rating.check(out, cfg))
    prev = pd.read_csv(f"{B}/{A['out']}", dtype={"dld_project_no": str}) if os.path.exists(f"{B}/{A['out']}") else None
    flags, c8 = checks.diff_runs(out, prev, cfg["checks"]["jump_points"])
    res.append(c8)
    out["watch"] = out.engine_building_key.map(lambda k: "; ".join(flags.get(k, [])))
    failed = [c for c in res if c["level"] == "fail"]
    # ---- write
    stamp = pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
    d = f"{B}/runs/{area_id}/{stamp}"
    os.makedirs(d, exist_ok=True)
    cols = [c for c in out.columns if not c.startswith("_")]
    lead = ["engine_building_key", "model_id", "name", "dld_project_no", "all_dld_project_nos", "market_atlas", "market_atlas_conf_pct",
            "asset", "asset_conf_pct", "pulse", "pulse_conf_pct", "alpha", "alpha_conf_pct", "gravity", "gravity_conf_pct",
            "pulse_zone", "timing", "risk", "risk_note", "rating", "rating_capped", "outlook", "outlook_change", "rating_watch", "rating_note",
            *FORWARD_COLS, "timing_rule", "timing_basis", "developer_name", "developer_registered", "developer_licence_expiry",
            "basis", "key_kind", "watch", "notes", "data_as_of", "run_date", "engine_version"]
    lead = [c for c in lead if c in out.columns]
    o = out[lead + [c for c in cols if c not in lead]]
    o.to_csv(f"{d}/scores.csv", index=False)
    R["proj"].reset_index().rename(columns={"index": "dld_project_no"}).to_csv(f"{d}/project_signals.csv", index=False)
    summ = dict(R["summary"], published=bool(publish and not failed), failed_checks=[c["id"] for c in failed],
                warnings=[c["id"] for c in res if c["level"] == "warn"], legacy=legacy)
    json.dump(res, open(f"{d}/checks.json", "w"), indent=1, default=str)
    json.dump(summ, open(f"{d}/summary.json", "w"), indent=1, default=str)
    lf = f"{B}/runs/{area_id}/LATEST"
    prev_run = open(lf).read().strip() if os.path.exists(lf) else None
    if publish and not failed and not legacy:
        try:
            health.accuracy_json(B, cfg, areas, pd.Timestamp(run_date) if run_date else pd.Timestamp.now())
        except Exception as e:      # the accuracy file never blocks a run
            print("engine-accuracy.json not written:", e)
    if publish and not failed:
        os.makedirs(os.path.dirname(f"{B}/{A['out']}"), exist_ok=True)
        o.to_csv(f"{B}/{A['out']}", index=False)
        open(lf, "w").write(stamp)
        if not legacy:
            rating.save_bands(B, area_id, out, R["as_of"])
        health.score_inputs(B, area_id, out, R["proj"], cfg)
    if record:
        health.record_run(B, area_id, stamp, out, summ, res, flags, prev_run, cfg)
    if not quiet:
        print(f"{area_id}: run {stamp} -> {'PUBLISHED' if summ['published'] else ('FAILED' if failed else 'not published')}")
        for c in res:
            print(f"  {c['level']:4s} {c['id']}: {c['message']}")
        print(json.dumps({k: summ[k] for k in ("as_of", "peers", "rows", "scored", "market_atlas_shown", "new_projects_inherited", "timing")}, default=str))
    return dict(R, checks=res, summary=summ, run_dir=d, table=o)

def run_success(B, area_id, quiet=False):
    """Customer Success map layer: checked, then published to out/<area>/<area>-success.csv and -deals.csv.gz"""
    cfg, areas = load_cfg(B)
    M, deals, ctx = success.run(B, area_id, cfg, areas)
    acc = success.accuracy(B, area_id, cfg, areas)
    res = checks.check_success(M, deals, acc, registry.load(B, area_id), cfg)
    failed = [c for c in res if c["level"] == "fail"]
    stamp = pd.Timestamp.now().strftime("%Y%m%d-%H%M%S")
    d = f"{B}/runs/{area_id}/success-{stamp}"; os.makedirs(d, exist_ok=True)
    json.dump(dict(checks=res, accuracy=acc), open(f"{d}/checks.json", "w"), indent=1, default=str)
    base = areas[area_id]["out"].replace("-scores.csv", "")
    if not failed:
        M.to_csv(f"{B}/{base}-success.csv", index=False)
        deals.to_csv(f"{B}/{base}-deals.csv.gz", index=False)
        json.dump(dict(run=stamp, checks=res, accuracy=acc), open(f"{B}/health/{area_id}/success_checks.json", "w"), indent=1, default=str)
    if not quiet:
        print(f"{area_id} customer success: {'PUBLISHED' if not failed else 'FAILED'}")
        for c in res:
            print(f"  {c['level']:4s} {c['id']}: {c['message']}")
    return M, deals, res, acc

def main(argv=None):
    B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(prog="atlas_engine")
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("build-store")
    sp.add_parser("migrate-keys")
    a = sp.add_parser("score"); a.add_argument("area"); a.add_argument("--legacy", action="store_true")
    a.add_argument("--as-of"); a.add_argument("--no-publish", action="store_true"); a.add_argument("--run-date")
    a = sp.add_parser("add-project"); a.add_argument("area"); a.add_argument("--pn", type=int); a.add_argument("--lat", type=float)
    a.add_argument("--lon", type=float); a.add_argument("--name", default="")
    a = sp.add_parser("add-area-pins"); a.add_argument("area")
    a = sp.add_parser("health"); a.add_argument("--today")
    a = sp.add_parser("success"); a.add_argument("area")
    a = sp.add_parser("map"); a.add_argument("area")
    a = sp.add_parser("forward"); a.add_argument("--rebuild", action="store_true", help="rebuild the Dubai-wide panel from the store")
    sp.add_parser("learn")
    sp.add_parser("life")
    sp.add_parser("v3")
    sp.add_parser("proof")
    sp.add_parser("graph")
    sp.add_parser("why")
    sp.add_parser("phase")
    sp.add_parser("today")
    a = sp.add_parser("publish"); a.add_argument("--to", help="the app repo (default: publish.to in engine.yaml)")
    x = ap.parse_args(argv)
    cfg, areas = load_cfg(B)
    if x.cmd == "build-store":
        m = store.build(B, pd.Timestamp(cfg["data"]["complete_to"]), full_exports=cfg["data"].get("full_exports"))
        for c in m["checks"]:
            print(f"  {c['level']:4s} {c['id']}: {c['message']}")
    elif x.cmd == "migrate-keys":
        print(registry.migrate(B))
    elif x.cmd == "score":
        score(B, x.area, legacy=x.legacy, as_of=x.as_of, publish=not x.no_publish, run_date=x.run_date)
    elif x.cmd == "add-project":
        lat, lon, name = x.lat, x.lon, x.name
        if x.pn is not None and (lat is None or lon is None):     # take the pin from the area pack if there is one
            g = json.load(open(f"{B}/{areas[x.area]['pack']}/project_points.geojson"))
            hit = [f for f in g["features"] if str(f["properties"].get("dld_project_number")) == str(x.pn)]
            if hit:
                lon, lat = hit[0]["geometry"]["coordinates"]; name = name or hit[0]["properties"].get("name", "")
        print(registry.add_project(B, x.area, pn=x.pn, name=name, lat=lat, lon=lon))
    elif x.cmd == "forward":
        from . import forward
        pf = f"{B}/data/cache/forward_panel.parquet"
        if x.rebuild or not os.path.exists(pf):
            P, _ = forward.panel(B, cfg); P.to_parquet(pf, index=False)
        else:
            P = pd.read_parquet(pf)
        names = forward.project_names(B)
        now, cal, test = forward.score_now_v2(P, pd.Timestamp(cfg["data"]["complete_to"]), names, B=B)
        now["name"] = now.pn.map(names)
        from . import notes
        notes.add_verdicts(now[["pn", "name", "area_l"] + FORWARD_COLS]).to_csv(f"{B}/out/forward_scores.csv", index=False)
        json.dump(dict(test=test, calibration=cal, projects=len(now)), open(f"{B}/out/forward_walkforward.json", "w"), indent=1, default=str)
        from . import learn
        learn.record(B, cfg["data"]["complete_to"], now)
        if not os.path.exists(f"{B}/health/learning_log.csv"):
            learn.backfill(B, P)
        else:   # quarters whose outcomes arrived with new data get their replay (fitted on earlier years only)
            last = int(P[P.target.notna()]["T"].dt.year.max())
            learn.backfill(B, P, years=range(last, last + 1), only_missing=True)
        log = learn.review(B, P, cfg["data"]["complete_to"])
        print(f"learning log: {len(log)} predictions reviewed")
        print(test)
    elif x.cmd == "learn":
        from . import forward, learn
        P = pd.read_parquet(f"{B}/data/cache/forward_panel.parquet")
        d = learn.challenge(B, P)
        print("promoted:", d["promoted"] or "none (the current set-up stays)")
    elif x.cmd == "map":
        print(mapfile.build(B, x.area, areas))
    elif x.cmd == "why":
        from . import why
        d = why.build(B, cfg, areas)
        print(f"engine-why.json: {len(d['areas'])} areas, {len(d['buildings'])} buildings, {len(d['projects'])} projects")
    elif x.cmd == "graph":
        from . import graph
        d = graph.build(B, cfg, areas)
        print(f"engine-graph.json: {len(d['nodes'])} boxes, {len(d['edges'])} arrows")
    elif x.cmd == "proof":
        from . import proof
        d = proof.run(B, cfg, areas)
        f = d["forward_dubai"]
        print(f"Forward, Dubai-wide, clean: {f['rank_dubai']} ({f['positive_years']} of {f['years_tested']} years); rule {f['rule_rank_dubai']}; "
              f"inside areas {f['within_area']}; range held {f['band_held_pct']}%")
        for k, v in d["project_scores"].items():
            if v.get("mean") is not None:
                print(f"  {k:20s} {v['mean']:+} ({v.get('right', '-')} of {v['dates']})")
        health.accuracy_json(B, cfg, areas, pd.Timestamp.now())
        print("engine-accuracy.json written from the proof step")
    elif x.cmd == "v3":
        from . import v3
        v3.forward_min5(B, cfg)
        d = v3.build(B, cfg, areas)
        v3.outlook_doc(B, cfg, areas)
        for a in d["areas"]:
            print(f"{a['area']}: {a['with_outlook']} of {a['buildings']} with Outlook (the rest pending); "
                  f"rating v3 {a['rating_v3']}; {a['rating_differs_from_today']} differ from today")
    elif x.cmd == "life":
        from . import life
        d = life.build(B, cfg)
        print(f"life: {len(d['areas'])} areas; top {', '.join(a['area'] for a in d['areas'][:5])}")
    elif x.cmd == "phase":
        from . import phase
        d = phase.build(B, cfg)
        n = d["now"]
        print(f"phase {n['phase']} ({n['year']} to {n['to_date']}): price {n['price_change_pct']}%, sales {n['sales_change_pct']}%; {len(d['areas'])} areas read")
    elif x.cmd == "today":
        from . import today
        d = today.build(B, cfg, areas)
        print(f"engine-today.json: compared with {d['today']['compared_with']}; changes {d['today']['counts']}")
    elif x.cmd == "publish":
        from . import publish
        if publish.run(B, cfg, to=x.to) is None:
            sys.exit(1)
    elif x.cmd == "success":
        run_success(B, x.area)
    elif x.cmd == "health":
        S, A = health.report(B, cfg, areas, pd.Timestamp(x.today or pd.Timestamp.today().normalize()))
        print(S[["source", "grade", "score", "issues"]].to_string(index=False)); print(A[["score", "value", "status"]].to_string(index=False))
    elif x.cmd == "add-area-pins":
        added, skipped = registry.add_area_pins(B, x.area, areas[x.area]["pack"])
        print(f"added {len(added)} pin keys, skipped {len(skipped)}")
        for pn, m in skipped[:20]:
            print("  ", pn, m)

if __name__ == "__main__":
    main()

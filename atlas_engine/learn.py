"""Learning loop v1: the engine checks its own predictions and only changes when a change is proven better.

Each run   1) record  — save this data date's Forward predictions (score, expected change, band, Timing) and the set-up
                        that made them, in health/predictions/<date>.csv
           2) review  — every saved prediction whose 12 months are now over is scored against what happened (rank vs
                        outcome, band held, Buy minus Wait), appended to health/learning_log.csv
           3) retrain — the fair price models retrain on every new data date (models/fair_price_<date>.pkl); the Forward
                        models retrain inside every run (walk-forward, so they never see their own test years)
           4) challenge — a few alternative set-ups (blend weights, look-alike weight and count, tree size, band shape)
                        are tested on the last three complete years against the current one. A challenger is promoted only
                        if it ranks better by 0.01+ over those years, is not worse over all years, and its worst year is no
                        worse. Promotions are written into engine.yaml's `forward:` block (setup_version +1); the evidence goes to
                        health/challenges.json and Health.
"""
import json, os
import numpy as np
import pandas as pd
from . import forward as F

KNOBS = ("W_MODEL", "W_ANALOG", "K_ANALOG", "BAND_POW")
YAML_KEYS = {"W_MODEL": "w_model", "W_ANALOG": "w_analog", "K_ANALOG": "k_analog", "BAND_POW": "band_pow"}
TREE_KEYS = ("n_estimators", "learning_rate", "num_leaves", "min_child_samples", "reg_lambda")
CFG = "atlas_engine/config/engine.yaml"

def current(B):
    F.configure(B)
    s = {k: getattr(F, k) for k in KNOBS}
    s["PARAMS"] = dict(F.PARAMS)
    return s

def apply(setup):
    for k in KNOBS:
        if k in setup:
            setattr(F, k, setup[k])
    if "PARAMS" in setup:
        F.PARAMS.clear(); F.PARAMS.update(setup["PARAMS"])

def promote(B, setup, name):
    """write a promoted set-up into engine.yaml's `forward:` block (comments kept) and raise its setup_version"""
    import re
    f = f"{B}/{CFG}"; txt = open(f).read()
    a = txt.index("\nforward:"); b = txt.index("\n\n", a + 1)
    blk = txt[a:b]
    for k, y in YAML_KEYS.items():
        blk = re.sub(rf"(\n  {y}: )[^ #\n]+", lambda m: m.group(1) + str(setup[k]), blk)
    tree = ", ".join(f"{k}: {setup['PARAMS'][k]}" for k in TREE_KEYS if k in setup["PARAMS"])
    blk = re.sub(r"(\n  tree: )\{[^}]*\}", lambda m: m.group(1) + "{" + tree + "}", blk)
    blk = re.sub(r"(\n  setup_version: )(\d+)", lambda m: m.group(1) + str(int(m.group(2)) + 1), blk)
    blk = re.sub(r"(\n  setup_version: \d+)( *#[^\n]*)?", lambda m: m.group(1) + f"           # promoted {pd.Timestamp.now().date()}: {name}", blk, count=1)
    open(f, "w").write(txt[:a] + blk + txt[b:])

def record(B, as_of, now):
    d = f"{B}/health/predictions"; os.makedirs(d, exist_ok=True)
    cols = ["pn", "name", "area_l", "forward_score", "forward_vs_area_pct", "forward_low_pct", "forward_high_pct", "timing_learned"]
    now[[c for c in cols if c in now]].assign(setup=json.dumps(current(B), sort_keys=True)).to_csv(f"{d}/{pd.Timestamp(as_of).date()}.csv", index=False)

def review(B, P, as_of):
    """score every saved prediction whose 12 months are over, against the panel's outcomes"""
    d = f"{B}/health/predictions"; logf = f"{B}/health/learning_log.csv"
    log = pd.read_csv(logf) if os.path.exists(logf) else pd.DataFrame(columns=["predicted_on"])
    done = set(log.predicted_on.astype(str))
    Pp = F.prep(P); rows = []
    for f in sorted(os.listdir(d)) if os.path.exists(d) else []:
        t = pd.Timestamp(f[:-4])
        if str(t.date()) in done or t + pd.DateOffset(years=1) > pd.Timestamp(as_of):
            continue
        X = pd.read_csv(f"{d}/{f}").merge(Pp[Pp["T"] == t][["pn", "rel_t"]], on="pn").dropna(subset=["rel_t"])
        if len(X) < 20:
            continue
        inside = (100 * X.rel_t >= X.forward_low_pct) & (100 * X.rel_t <= X.forward_high_pct)
        g = X.groupby("timing_learned").rel_t.median()
        rows.append(dict(predicted_on=str(t.date()), reviewed_on=str(pd.Timestamp(as_of).date()), projects=len(X),
                         rank=round(X[["forward_score", "rel_t"]].corr("spearman").iloc[0, 1], 3), band_held=round(inside.mean(), 3),
                         buy_minus_wait_pts=round(100 * (g.get("Buy", np.nan) - g.get("Wait", np.nan)), 1)))
    if rows:
        log = pd.concat([log, pd.DataFrame(rows)], ignore_index=True); log.to_csv(logf, index=False)
    return log

def _test(P, years):
    H = F.history(P, years=years)
    sp = lambda g: g[["s", "rel_t"]].corr("spearman").iloc[0, 1]
    by = H.groupby(H["T"].dt.year).apply(lambda g: g.groupby("T").apply(sp).mean())
    return by

def challengers(base):
    c = []
    for w in (0.4, 0.6):
        c.append(("blend weight " + str(w), dict(base, W_MODEL=w)))
    for w in (0.3, 0.7):
        c.append(("look-alike weight " + str(w), dict(base, W_ANALOG=w)))
    c.append(("look-alikes 30", dict(base, K_ANALOG=30)))
    c.append(("bigger trees", dict(base, PARAMS=dict(base["PARAMS"], num_leaves=31, min_child_samples=80))))
    return c

def challenge(B, P, recent=None, all_years=None, quiet=False):
    import yaml
    pr = yaml.safe_load(open(f"{B}/{CFG}")).get("forward", {}).get("promote", {})
    last = int(P[P.target.notna()]["T"].dt.year.max()) if "target" in P else 2025
    recent = recent or tuple(range(last - pr.get("recent_years", 3) + 1, last + 1))
    all_years = all_years or range(2017, last + 1)
    gain = pr.get("min_gain", 0.01)
    base = current(B)
    def run(setup):
        keep = current(B); apply(setup)
        try:
            return _test(P, all_years)
        finally:
            apply(keep)
    champ = run(base)
    res = [dict(name="current", setup=base, recent=round(champ.loc[list(recent)].mean(), 3), all=round(champ.mean(), 3), worst=round(champ.min(), 3))]
    if not quiet:
        print(res[-1], flush=True)
    for name, s in challengers(base):
        by = run(s)
        r = dict(name=name, setup=s, recent=round(by.loc[list(recent)].mean(), 3), all=round(by.mean(), 3), worst=round(by.min(), 3))
        r["promote"] = bool(r["recent"] >= res[0]["recent"] + gain and r["all"] >= res[0]["all"] and r["worst"] >= res[0]["worst"])
        res.append(r)
        if not quiet:
            print({k: v for k, v in r.items() if k != "setup"}, flush=True)
    wins = [r for r in res[1:] if r["promote"]]
    best = max(wins, key=lambda r: r["recent"]) if wins else None
    decision = dict(date=str(pd.Timestamp.now().date()), tested=[{k: v for k, v in r.items() if k != "setup"} for r in res],
                    promoted=best["name"] if best else None)
    if best:
        promote(B, best["setup"], best["name"])
    hist = f"{B}/health/challenges.json"
    H = json.load(open(hist)) if os.path.exists(hist) else []
    H.append(decision); json.dump(H, open(hist, "w"), indent=1)
    return decision

def backfill(B, P, years=range(2017, 2026), only_missing=False):
    """replay: write the predictions the engine would have made at every past quarter-end (each from models, curves and
    bands fitted on earlier years only), so the review step has a track record from day one"""
    d = f"{B}/health/predictions"; os.makedirs(d, exist_ok=True)
    H = F.history(P, years=range(2015, max(years) + 1))
    for Y in years:
        past = H[H["T"].dt.year < Y]
        cur = F.center_curve(past); a = F.band_scale(past, cur)
        for T, te in H[H["T"].dt.year == Y].groupby("T"):
            if only_missing and os.path.exists(f"{d}/{T.date()}.csv"):
                continue
            te = F.path_now(te, F.path_tables(P[P["T"] <= T], T))
            ctr = np.interp(te.s_pct, *cur)
            out = pd.DataFrame(dict(pn=te.pn, area_l=te.area_l, forward_score=(10 * te.s_pct).round(1),
                                    forward_vs_area_pct=(100 * ctr).round(1),
                                    forward_low_pct=(100 * (ctr - a * te.down ** F.BAND_POW)).round(1),
                                    forward_high_pct=(100 * (ctr + a * te.up ** F.BAND_POW)).round(1),
                                    timing_learned=F.timing_learned(te.s_pct, te.path_next), setup="replay"))
            out.to_csv(f"{d}/{T.date()}.csv", index=False)

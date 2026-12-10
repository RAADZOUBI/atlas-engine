"""Score Business Bay, JVC and Creek at past dates with today's engine settings (for the proof test of every score)."""
import os, sys, time, warnings
import pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/claude/atlas-gps"); os.chdir("/home/claude/atlas-gps")
from atlas_engine.run import score
from atlas_engine.today import forward_at
import atlas_engine.engine as E
# The fair-value gap compares today's developer list prices (area pack) with sales to the data date, whatever the as-of
# date, so at past dates it would see the future. Leave it out here: Alpha = yield against peers and the Gravity gap.
E.fair_value_gap = lambda *a, **k: pd.DataFrame(columns=["dld_project_no", "fair_value_gap_pct", "status"])
C = "/home/claude/study/proof_cache"
dates = [d for y in range(2014, 2026) for d in (f"{y}-03-31", f"{y}-09-30")]
KEEP = ["engine_building_key", "dld_project_no", "market_atlas", "asset", "pulse", "alpha", "gravity", "timing", "risk", "rating",
        "forward_score", "forward_vs_area_pct", "timing_learned", "timing_rule", "pulse_zone"]
for d in dates:
    if all(os.path.exists(f"{C}/{a}_{d}.parquet") for a in ("bb", "jvc", "creek")):
        continue
    t = time.time()
    F = forward_at(".", pd.Timestamp(d))
    for a in ("bb", "jvc", "creek"):
        f = f"{C}/{a}_{d}.parquet"
        if os.path.exists(f):
            continue
        try:
            T = score(".", a, as_of=d, publish=False, record=False, quiet=True, forward=F)["table"]
            T = T[T.market_atlas.notna()][[c for c in KEEP if c in T.columns]].copy()
            T["area_id"], T["as_of"] = a, d
            for c in T.columns:
                if T[c].dtype == object:
                    T[c] = T[c].astype(str)
            T.to_parquet(f, index=False)
            print(d, a, len(T), flush=True)
        except Exception as e:
            print(d, a, "ERROR", repr(e)[:200], flush=True)
            pd.DataFrame().to_parquet(f)
    print(d, "done", round(time.time() - t), "s", flush=True)
print("ALL DONE", flush=True)

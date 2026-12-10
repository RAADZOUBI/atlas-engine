import sys, pandas as pd
sys.path.insert(0, "/home/claude/atlas-gps")
from atlas_engine import forward
from atlas_engine.run import load_cfg, FORWARD_COLS
B = "/home/claude/atlas-gps"
cfg, _ = load_cfg(B)
P = pd.read_parquet("/home/claude/study/forward_panel_n5.parquet")
names = forward.project_names(B)
now, cal, test = forward.score_now_v2(P, pd.Timestamp(cfg["data"]["complete_to"]), names, B=B)
now["name"] = now.pn.map(names)
now[["pn", "name", "area_l", "n6"] + [c for c in FORWARD_COLS if c in now]].to_csv(f"{B}/out/v3/forward_scores_min5.csv", index=False)
print(len(now), "projects;", (now.n6 < 10).sum(), "with 5-9 sales")

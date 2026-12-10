import sys, time, pandas as pd
sys.path.insert(0, "/home/claude/atlas-gps")
from atlas_engine import forward
from atlas_engine.run import load_cfg
cfg, _ = load_cfg("/home/claude/atlas-gps")
forward.MIN_N6 = int(sys.argv[1])
t = time.time()
P, _ = forward.panel("/home/claude/atlas-gps", cfg)
P.to_parquet(f"/home/claude/study/forward_panel_n{sys.argv[1]}.parquet", index=False)
print("panel", len(P), "rows", round(time.time() - t), "s", flush=True)

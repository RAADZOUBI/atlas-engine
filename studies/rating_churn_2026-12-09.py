import sys, time, pandas as pd, numpy as np
sys.path.insert(0, '/home/claude/atlas-gps')
from atlas_engine import run, engine, rating
B = '/home/claude/atlas-gps'
cfg, areas = run.load_cfg(B)
dates = ['2026-11-30','2026-08-31','2026-05-31','2026-09-30','2026-06-30','2026-03-31']
rows = []
for aid in areas:
    t0 = time.time()
    R = engine.score_area(B, aid, cfg, areas, pd.Timestamp('2026-12-09'), as_of=pd.Timestamp('2026-11-30'))
    keys = R['keys']
    M = {}
    for d in dates:
        M[d] = rating.market_before(B, aid, cfg, areas, keys, pd.Timestamp(d)).set_index('engine_building_key')['_market_raw']
    df = pd.DataFrame(M); df['area'] = aid
    rows.append(df)
    print(aid, round(time.time()-t0), 's', flush=True)
D = pd.concat(rows)
D.to_csv('/home/claude/study/market_by_date.csv')
print(D.describe().round(2))

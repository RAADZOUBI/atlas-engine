"""The full Gravity score (10 Dec 2026): Money + People + Life, and the market-phase switch. Fixed before the run.

Layers, each ranked among the areas each year (0-1):
  MONEY  Money Gravity v1: the mean of the ranks of family transfers (gifts per finished home), family homes' share of the
         area's money and family pull (studies/money_ideas, money_types), ranked again.
  PEOPLE holding, occupancy, renewals (the engine's People Gravity).
  LIFE   Life Gravity from the OpenStreetMap snapshot of 1 January of the year (the engine's; thin before 2018).
Scores:
  G_EQ     the mean of the three ranks (equal weights).
  G_PHASE  weights by the market's side (rising, falling), learned by non-negative least squares on the other years only,
           leaving out the years whose 3-year windows overlap the year scored (2 years either side); scored year by year.
  Also: each layer alone, People + Life (today's Area score parts), Money + People.
Outcome: the area's same-building price change over 3 years (and 1 year), net of price level and momentum, and raw.
Years: start years 2018-2023 with all three layers (main); 2014-2017 shown apart (OpenStreetMap thin).
Overlap: areas in the top third on all three, against the rest: their mean outcome percentile each year.
Area score (raw 3-year outcome, as the phase reading's whole point is price level and momentum): today's (phase reading,
People, Life) against with Money added, and against the phase reading with Gravity.
Pass: G_EQ net over 3 years positive and right in two thirds of 2018-2023, and above People + Life. G_PHASE replaces G_EQ
only if it beats it in the same years.
Caveat, said before the run: Money v1's parts were chosen with data through 2023, so for Money these years are not a clean
hold-out. The clean check is the live record from now on.
"""
import json, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
from scipy.optimize import nnls
B = "/home/claude/atlas-gps"
sys.path.insert(0, B)
import yaml
cfg = yaml.safe_load(open(f"{B}/atlas_engine/config/engine.yaml"))
f = pd.read_parquet("/home/claude/study/money_types_panel.parquet")
H = pd.read_parquet(f"{B}/data/cache/life_area_year.parquet")
H["al"] = H.area.str.strip().str.lower()
L = H.set_index(["al", "year"]).life
L.index.names = ["area", "year"]
f["life_osm"] = L.reindex(f.index)
rk = lambda c: f.groupby(level=1)[c].rank(pct=True)
f["M"] = f[["r_gifts_per_home", "r_family_share", "r_family_pull"]].mean(axis=1, skipna=True)
f["MONEY1"] = rk("M")
f["PEOPLE1"] = rk("PEOPLE")
f["LIFE1"] = rk("life_osm")
three = ["MONEY1", "PEOPLE1", "LIFE1"]
f["n3"] = f[three].notna().sum(axis=1)
f["G_EQ"] = f[three].mean(axis=1).where(f.n3 == 3)
f["PL"] = f[["PEOPLE1", "LIFE1"]].mean(axis=1).where(f[["PEOPLE1", "LIFE1"]].notna().all(axis=1))
f["MP"] = f[["MONEY1", "PEOPLE1"]].mean(axis=1).where(f[["MONEY1", "PEOPLE1"]].notna().all(axis=1))
yr = f.index.get_level_values(1)
# the phase reading as the engine makes it (frozen weights by side)
P = cfg["phase"]
f["reading_raw"] = np.where(f.up, P["weights_up"]["const"] + P["weights_up"]["price"] * f.PRICE + P["weights_up"]["momentum"] * f.MOM.fillna(.5),
                            P["weights_down"]["const"] + P["weights_down"]["price"] * f.PRICE + P["weights_down"]["momentum"] * f.MOM.fillna(.5))
f["READING"] = f.groupby(level=1).reading_raw.rank(pct=True)
f["AS3"] = f[["READING", "PEOPLE1", "LIFE1"]].mean(axis=1).where(f[["READING", "PEOPLE1", "LIFE1"]].notna().all(axis=1))
f["AS4"] = f[["READING", "MONEY1", "PEOPLE1", "LIFE1"]].mean(axis=1).where(f[["READING", "MONEY1", "PEOPLE1", "LIFE1"]].notna().all(axis=1))
f["ASG"] = (0.5 * f.READING + 0.5 * f.G_EQ).where(f.G_EQ.notna())
# phase switch: weights by side, learned without the year scored or the years whose windows overlap it
o3 = "price_3_net"
f["G_PHASE"] = np.nan
W_used = {}
for y in sorted(set(yr)):
    cur = f[(yr == y) & (f.n3 == 3)]
    if cur.empty:
        continue
    side = bool(cur.up.iloc[0])
    tr = f[(abs(yr - y) > 2) & (f.n3 == 3) & (f.up == side) & f[o3].notna()]
    if len(tr) < 40:
        continue
    tr_y = tr.groupby(level=1)[o3].rank(pct=True)
    w, _ = nnls(tr[three].values, tr_y.values)
    w = w / w.sum() if w.sum() > 0 else np.ones(3) / 3
    W_used[int(y)] = dict(side="rising" if side else "falling", money=round(w[0], 2), people=round(w[1], 2), life=round(w[2], 2), rows=int(len(tr)))
    f.loc[cur.index, "G_PHASE"] = cur[three].values @ w

def yearly(s, o, years):
    r = {}
    for y in years:
        g = f[yr == y][[s, o]].dropna()
        if len(g) >= 15:
            r[int(y)] = round(spearmanr(g[s], g[o]).statistic, 3)
    return r
summ = lambda r: dict(mean=round(float(np.mean(list(r.values()))), 3) if r else None, right=f"{sum(v > 0 for v in r.values())}/{len(r)}")
MAIN, EARLY = range(2018, 2024), range(2014, 2018)
out = {"weights_phase": W_used, "scores": {}}
for s in ["G_EQ", "G_PHASE", "MONEY1", "PEOPLE1", "LIFE1", "PL", "MP"]:
    d = {}
    for o, lab, yrs in (("price_3_net", "3y_net", MAIN), ("price_3_r", "3y_raw", MAIN), ("price_1_net", "1y_net", range(2018, 2026)),
                        ("price_3_net", "3y_net_2014_17", EARLY)):
        r = yearly(s, o, yrs)
        d[lab] = dict(**summ(r), years=r)
    for side, m in (("rising", True), ("falling", False)):
        r = {y: v for y, v in d["3y_net"]["years"].items() if bool(f[yr == y].up.iloc[0]) == m}
        d["3y_net_" + side] = summ(r)
    out["scores"][s] = d
for s in ("AS3", "AS4", "ASG", "READING"):
    r = yearly(s, "price_3_r", MAIN)
    out["scores"][s] = {"3y_raw": dict(**summ(r), years=r)}
# overlap: top third on all three
top = f[three].apply(lambda c: c >= 2 / 3)
f["all3"] = top.all(axis=1) & (f.n3 == 3)
f["n_top"] = top.sum(axis=1).where(f.n3 == 3)
ov = {}
for y in MAIN:
    g = f[(yr == y) & (f.n3 == 3)].copy()
    g["o"] = g[o3].rank(pct=True)
    g = g.dropna(subset=["o"])
    if len(g) >= 15:
        ov[int(y)] = dict(areas=int(len(g)), all3=int(g.all3.sum()),
                          all3_outcome=round(float(g[g.all3].o.mean()), 2) if g.all3.any() else None,
                          by_count={int(k): round(float(v), 2) for k, v in g.groupby("n_top").o.mean().items()})
out["overlap"] = ov
json.dump(out, open(f"{B}/studies/gravity_full_2026-12-10.json", "w"), indent=1, default=str)
f.to_parquet("/home/claude/study/gravity_full_panel.parquet")
print("phase weights:", W_used)
for s, d in out["scores"].items():
    if "3y_net" in d:
        print(f"{s:8s} 3y net {d['3y_net']['mean']} ({d['3y_net']['right']}) rising {d['3y_net_rising']} falling {d['3y_net_falling']} | raw {d['3y_raw']['mean']} ({d['3y_raw']['right']}) | 1y net {d['1y_net']['mean']} ({d['1y_net']['right']}) | 2014-17 {d['3y_net_2014_17']['mean']} ({d['3y_net_2014_17']['right']})")
    else:
        print(f"{s:8s} 3y raw {d['3y_raw']['mean']} ({d['3y_raw']['right']}) {d['3y_raw']['years']}")
print("overlap:", ov)

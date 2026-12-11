"""People Gravity from Dubai's own population counts (11 Dec 2026). Fixed before the run.

Data: DDSE "Estimated Population by Community" (data.dubai, downloaded by Raed 11 Dec 2026): usual residents per Dubai
Municipality community, end of year, 2018-2025. Matched to DLD areas by name (51 of 65 panel areas) and by hand (14).
Publication lag: each year's figure appears about 7 months later, so a signal for year Y uses the population of Y-1.

Signals (signs set in advance), each ranked among the areas each year:
  pop_growth      (+) population growth, Y-2 to Y-1
  pop_growth2     (+) population growth, Y-3 to Y-1
  people_per_home (+) residents per finished home (DLD register), Y-1, areas with 200+ finished homes
  occupancy_shift (+) the change in residents per finished home, Y-3 to Y-1
  demand_vs_supply(+) population growth minus finished-home growth, Y-3 to Y-1
Outcome: the area's same-building price change over 3 years and 1 year, net of price level and momentum (as before);
also beyond People and Life. Start years 2020-2023 (3-year) and 2020-2025 (1-year) as the data allow.
Pass: 3-year net positive and right in two thirds of years, and 1-year net positive (the 3-year test has few years).
Then: People v2 = People's three parts plus the passing signals (equal), and People with occupancy (leases, which mix in
offices) replaced by residents per home; both against today's People, and Gravity with each.
"""
import json, re, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
B = "/home/claude/atlas-gps"
sys.path.insert(0, B)
f = pd.read_parquet("/home/claude/study/gravity_full_panel.parquet")
idx = f.index
P = pd.read_csv(f"{B}/data/population/estimated_population_by_community_2026-12-11.csv")
P["name"] = P["Sector & Community"].str.strip()
norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower().replace("first", "1").replace("second", "2").replace("third", "3")
                       .replace("fourth", "4").replace("fifth", "5"))
HAND = {"al barshaa south second": "AL BARSHA SOUTH SECOND", "al barshaa south third": "AL BARSHA SOUTH THIRD",
        "al qusais industrial fourth": "AL QUSAIS IND. FOURTH", "al warsan first": "WARSAN FIRST", "al yelayiss 2": "AL YALAYIS 2",
        "island 2": "JUMEIRA ISLAND 2", "jumeirah first": "JUMEIRA FIRST", "jumeirah second": "JUMEIRA SECOND",
        "madinat hind 4": "MADINAT HIND 4 (UMM NAHAD FOURTH previously)", "nad al shiba first": "NADD AL SHIBA FIRST",
        "palm deira": "NAKHLAT DEIRA", "palm jabal ali": "NAKHLAT JABAL ALI", "palm jumeirah": "NAKHLAT JUMEIRA",
        "ras al khor industrial first": "RAS AL KHOR IND. FIRST"}
code_of = {norm(n): c for n, c in zip(P.name, P.Code)}
code_of_name = dict(zip(P.name, P.Code))
areas = sorted(set(idx.get_level_values(0)))
amap = {}
for a in areas:
    c = code_of_name.get(HAND[a]) if a in HAND else code_of.get(norm(a))
    if c is not None:
        amap[a] = int(c)
pop = P.set_index(["Code", "Year"]).Value
def popv(a, y):
    c = amap.get(a)
    return pop.get((c, y), np.nan) if c is not None else np.nan
from atlas_engine import phase
PP, _, _ = phase.panel(B, pd.Timestamp("2026-11-30"))
homes = PP.completed_homes.reindex(idx)
hv = lambda a, y: homes.get((a, y), np.nan)
rows = []
for a, y in idx:
    p1, p2, p3 = popv(a, y - 1), popv(a, y - 2), popv(a, y - 3)
    h1, h3 = hv(a, y - 1), hv(a, y - 3)
    pph1 = p1 / h1 if (h1 and h1 >= 200) else np.nan
    pph3 = p3 / h3 if (h3 and h3 >= 200) else np.nan
    rows.append(dict(pop_prev=p1,
                     pop_growth=np.log(p1 / p2) if p1 > 0 and p2 > 0 else np.nan,
                     pop_growth2=np.log(p1 / p3) if p1 > 0 and p3 > 0 else np.nan,
                     people_per_home=pph1,
                     occupancy_shift=np.log(pph1 / pph3) if pph1 > 0 and pph3 > 0 else np.nan,
                     demand_vs_supply=(np.log(p1 / p3) - np.log(h1 / h3)) if (p1 > 0 and p3 > 0 and h1 and h3 and h1 >= 200 and h3 >= 200) else np.nan))
S = pd.DataFrame(rows, index=idx)
for c in S.columns:
    f[c] = S[c]
SIG = ["pop_growth", "pop_growth2", "people_per_home", "occupancy_shift", "demand_vs_supply"]
for s in SIG:
    f["r_" + s] = f.groupby(level=1)[s].rank(pct=True)
yr = f.index.get_level_values(1)
def yearly(s, o, years):
    r = {}
    for y in years:
        g = f[yr == y][[s, o]].dropna()
        if len(g) >= 15:
            r[int(y)] = round(spearmanr(g[s], g[o]).statistic, 3)
    return r
summ = lambda r: dict(mean=round(float(np.mean(list(r.values()))), 3) if r else None, right=f"{sum(v > 0 for v in r.values())}/{len(r)}", years=r)
Y3, Y1 = range(2020, 2024), range(2020, 2026)
out = {"matched": len(amap), "areas": len(areas), "signals": {}}
for s in SIG:
    a3, a1 = summ(yearly("r_" + s, "price_3_net", Y3)), summ(yearly("r_" + s, "price_1_net", Y1))
    out["signals"][s] = {"3y_net": a3, "1y_net": a1, "3y_beyond_people_life": summ(yearly("r_" + s, "net2", Y3)),
                         "3y_raw": summ(yearly("r_" + s, "price_3_r", Y3)),
                         "passes": bool(a3["years"]) and a3["mean"] > 0 and sum(v > 0 for v in a3["years"].values()) >= 2 / 3 * len(a3["years"])
                                   and (a1["mean"] or 0) > 0}
passed = [s for s in SIG if out["signals"][s]["passes"]]
out["passed"] = passed
# People v2
rk = lambda c: f.groupby(level=1)[c].rank(pct=True)
parts_old = ["holding", "occupancy", "renewal_share"]
R = {c: rk(c) for c in parts_old}
f["P_OLD"] = pd.concat([R[c] for c in parts_old], axis=1).mean(axis=1, skipna=True)
f["P_ADD"] = pd.concat([R[c] for c in parts_old] + [f["r_" + s] for s in passed], axis=1).mean(axis=1, skipna=True) if passed else np.nan
f["P_SWAP"] = pd.concat([R["holding"], R["renewal_share"], f.r_people_per_home], axis=1).mean(axis=1, skipna=True)
for c in ("P_OLD", "P_ADD", "P_SWAP"):
    f[c + "_r"] = rk(c) if f[c].notna().any() else np.nan
    gl = pd.concat([f.MONEY1, f[c + "_r"], f.LIFE1], axis=1)
    f["G_" + c] = gl.mean(axis=1).where(gl.notna().all(axis=1))
for c in ("P_OLD", "P_ADD", "P_SWAP", "G_P_OLD", "G_P_ADD", "G_P_SWAP"):
    if f[c].notna().any():
        out["signals"][c] = {"3y_net": summ(yearly(c, "price_3_net", Y3)), "1y_net": summ(yearly(c, "price_1_net", Y1)),
                             "3y_net_2018_23": summ(yearly(c, "price_3_net", range(2018, 2024)))}
out["overlap_spearman"] = f[SIG + ["PEOPLE", "LIFE1", "MONEY1", "PRICE", "MOM", "occupancy", "holding"]].corr("spearman").round(2).loc[SIG].to_dict()
out["map"] = amap
json.dump(out, open(f"{B}/studies/population_2026-12-11.json", "w"), indent=1, default=str)
f.to_parquet("/home/claude/study/population_panel.parquet")
print("matched", len(amap), "of", len(areas))
for s, v in out["signals"].items():
    print(f"{s:17s} 3y net {v['3y_net']['mean']} ({v['3y_net']['right']}) {v['3y_net']['years']} | 1y net {v['1y_net']['mean']} ({v['1y_net']['right']})"
          + (f" | beyond P+L {v['3y_beyond_people_life']['mean']} ({v['3y_beyond_people_life']['right']}) | pass {v['passes']}" if "passes" in v else f" | 2018-23 {v['3y_net_2018_23']['mean']} ({v['3y_net_2018_23']['right']})"))
print("passed", passed)

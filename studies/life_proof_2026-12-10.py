"""Life Gravity proof test (10 Dec 2026). Fixed before the run.

Across areas: Life and its six parts from the 1 January snapshot of each year (known at the start of the year), for the
54 DLD areas located on the map, against the area's price change over 1 and 3 years (same buildings) and rent change.
Raw and net of price level and last year's price change. Years 2018-2025 (OpenStreetMap is too thin before 2018).
Inside areas: Life at each engine building's GPS point (Business Bay, JVC, Creek), ranked within its area, against the
project's clean price change (6-month windows after the score date) at the 1 and 3-year horizons, for score dates from
March 2018. Pass: a positive average and right in at least two thirds of years.
Realism: Life now against rent per m2 and price per m2 now, across areas.
"""
import json, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, "/home/claude/atlas-gps")
from atlas_engine import life, registry
B = "/home/claude/atlas-gps"
H = pd.read_parquet(f"{B}/data/cache/life_area_year.parquet")
f = pd.read_parquet("/home/claude/study/gravity_layers_panel.parquet").reset_index()
names = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["area"]).area.str.strip()
nmap = names.groupby(names.str.lower()).agg(lambda s: s.value_counts().index[0])
f["area_name"] = f.area.map(nmap)
D = f.merge(H, left_on=["area_name", "year"], right_on=["area", "year"], how="inner", suffixes=("", "_life"))
SIG = ["life", "arrivals"] + life.PARTS
D["rising"] = D.up
out = {"areas": int(D.area_name.nunique()), "across": {}, "inside": {}, "realism": {}}
def per_year(df, s, o, minn=15):
    r = {}
    for y, g in df.groupby("year"):
        g = g[[s, o]].dropna()
        if len(g) >= minn:
            r[int(y)] = round(spearmanr(g[s], g[o]).statistic, 3)
    return r
def summ(r, keep=None):
    v = [x for y, x in r.items() if keep is None or keep(y)]
    return dict(mean=round(float(np.mean(v)), 3) if v else None, right=f"{sum(x > 0 for x in v)}/{len(v)}")
PH = {int(y): v["phase"] for y, v in json.load(open("/home/claude/study/gravity_layers.json"))["phases"].items()}
rising = lambda y: PH.get(y) in ("Rising", "Peak")
for k in (1, 3):
    for o in (f"price_{k}", f"rent_{k}"):
        D[f"{o}_r"] = D.groupby("year")[o].rank(pct=True)
        D[f"{o}_net"] = np.nan
        for y, g in D.groupby("year"):
            q = g[[f"{o}_r", "PRICE", "MOM"]].dropna()
            if len(q) >= 15:
                X = np.column_stack([np.ones(len(q)), q.PRICE, q.MOM.fillna(0.5)])
                b, *_ = np.linalg.lstsq(X, q[f"{o}_r"].values, rcond=None)
                D.loc[q.index, f"{o}_net"] = q[f"{o}_r"] - X @ b
        for s in SIG:
            for col in (o, f"{o}_net"):
                r = per_year(D[(D.year >= 2018) & (D.year <= 2025)], s, col)
                out["across"][f"{s} -> {col}"] = dict(all=summ(r), rising=summ(r, rising), falling=summ(r, lambda y: not rising(y)), years=r)
now = D[D.year == 2026] if (D.year == 2026).any() else None
L26 = H[H.year == 2026].set_index("area")
rent = f[f.year == 2025].set_index("area_name").rent_ppsm
price = f[f.year == 2026].set_index("area_name").price
ppl = f[f.year == 2025].set_index("area_name").PEOPLE if "PEOPLE" in f else None
for nm, ser in (("rent per m2 (2025)", rent), ("sale price per m2 (2026)", price)):
    j = L26[["life"] + life.PARTS].join(ser.rename("v"), how="inner").dropna()
    out["realism"][nm] = {c: round(spearmanr(j[c], j.v).statistic, 3) for c in ["life"] + life.PARTS} | {"areas": len(j)}

# inside areas
P = pd.read_parquet("/home/claude/study/proof_scores_panel.parquet")
P["as_of"] = pd.to_datetime(P.as_of)
P = P[P.as_of >= "2018-01-01"]
rows = []
for aid in ("bb", "jvc", "creek"):
    K = registry.load(B, aid)
    K = K[(K.scope == "scored") & K.lat.notna() & K.pn.notna()].copy()
    K["lat"], K["lon"] = pd.to_numeric(K.lat), pd.to_numeric(K.lon)
    for y in sorted(P.as_of.dt.year.unique()):
        S = life.sensors(B, int(y))
        m = life.measures(K[["lat", "lon"]].reset_index(drop=True), S)
        m["pn"] = pd.to_numeric(K.pn.values, errors="coerce")
        g = m.groupby("pn").mean(numeric_only=True)
        Pp = life.parts(g)
        Pp["arrivals_raw"] = np.nan
        rows.append(Pp.assign(area_id=aid, year=int(y)).reset_index())
I = pd.concat(rows)
P["year"] = P.as_of.dt.year
J = P.merge(I, on=["area_id", "year", "pn"], how="inner")
for s in ["life"] + life.PARTS:
    J[s + "_w"] = J.groupby(["area_id", "as_of"])[s].rank(pct=True)
for k in ("1c", "3c"):
    for s in ["life"] + life.PARTS:
        r = {}
        for d, g in J.groupby("as_of"):
            g = g[[s + "_w", f"out_{k}", "area_id"]].dropna()
            if len(g) >= 15:
                ro = g.groupby("area_id")[f"out_{k}"].rank(pct=True)
                r[str(d.date())] = round(spearmanr(g[s + "_w"], ro).statistic, 3)
        out["inside"][f"{s} -> {k}"] = dict(all=summ(r), rising=summ(r, lambda d: rising(int(d[:4]))), falling=summ(r, lambda d: not rising(int(d[:4]))), dates=r)
json.dump(out, open("/home/claude/study/life_proof.json", "w"), indent=1)
print("areas", out["areas"])
print("REALISM", json.dumps(out["realism"]))
for key, v in out["across"].items():
    if key.split(" -> ")[0] in ("life", "arrivals", "everyday", "brands", "leisure", "access", "destinations", "family"):
        print(f"ACROSS {key:34s} all {v['all']['mean']} [{v['all']['right']}] rising {v['rising']['mean']} [{v['rising']['right']}] falling {v['falling']['mean']} [{v['falling']['right']}]")
for key, v in out["inside"].items():
    print(f"INSIDE {key:20s} all {v['all']['mean']} [{v['all']['right']}] rising {v['rising']['mean']} [{v['rising']['right']}] falling {v['falling']['mean']} [{v['falling']['right']}]")

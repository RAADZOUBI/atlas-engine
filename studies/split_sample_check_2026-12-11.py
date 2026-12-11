"""Robustness check (11 Dec 2026), said before the run: the price-discount signals use the year's own median price in both
the signal and the outcome's starting price, so noise in that median (which flats happened to sell) can look like catch-up.
Split check: each project-year's sales are split in two random halves; half A sets the starting price for the outcome,
half B alone sets the discount signal. If the discount effect is real it survives; if it is noise it falls to about zero.
Done for off-plan DISCOUNT (against the area's ready price) and for ready-building PREMIUM (against the area's price).
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
B = "/home/claude/atlas-gps"
rng = np.random.default_rng(7)
t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["tid", "grp", "ptype", "usage", "date", "price", "size", "pn", "area", "reg"])
t = t[(t.date >= "2008-01-01") & (t.date <= "2026-11-30")]
S = t[(t.usage == "Residential") & (t.grp == "Sales") & t.ptype.isin(["Unit", "Villa"]) & t.pn.notna()].copy()
S["ppsm"] = S.price / S["size"]; S = S[S.ppsm.between(1500, 150000)]
S["year"] = S.date.dt.year; S["area"] = S.area.astype(str).str.strip().str.lower(); S["pn"] = S.pn.astype("int64")
S["off"] = S.reg.astype(str) == "Off-Plan Properties"
S["half"] = rng.integers(0, 2, len(S))
allp = S.groupby(["pn", "year"]).ppsm.agg(["median", "size"]); allp = allp[allp["size"] >= 5]["median"]
out = {}
for kind in ("offplan", "ready"):
    X = S[S.off] if kind == "offplan" else S
    ref = S[~S.off] if kind == "offplan" else S
    a = X[X.half == 0].groupby(["pn", "year"]).agg(area=("area", "first"), pA=("ppsm", "median"), nA=("ppsm", "size"))
    b = X[X.half == 1].groupby(["pn", "year"]).ppsm.agg(["median", "size"]).rename(columns={"median": "pB", "size": "nB"})
    full = X.groupby(["pn", "year"]).ppsm.median().rename("pF")
    d = a.join(b, how="inner").join(full)
    d = d[(d.nA >= 4) & (d.nB >= 4)]
    ar = ref.groupby(["area", "year"]).ppsm.agg(["median", "size"]); ar = ar[ar["size"] >= 20]["median"].rename("ar")
    d = d.join(ar, on=["area", "year"]).dropna(subset=["ar"])
    p3 = pd.Series([allp.get((pn, y + 3), np.nan) for pn, y in d.index], index=d.index)
    d["out_A"] = np.log(p3 / d.pA)            # outcome from half A's starting price
    d["out_F"] = np.log(p3 / d.pF)            # outcome from the full year (as in the tests)
    d["disc_B"] = -(d.pB / d.ar)               # signal from half B only
    d["disc_A"] = -(d.pA / d.ar)               # signal sharing half A's noise with out_A
    d["disc_F"] = -(d.pF / d.ar)
    d = d.dropna(subset=["out_A"])
    yr = d.index.get_level_values(1)
    res = {}
    for name, s, o in (("shared noise (signal and start from the same sales)", "disc_F", "out_F"),
                       ("same half (A and A)", "disc_A", "out_A"), ("split (signal from B, start from A)", "disc_B", "out_A")):
        by = {}
        for y in range(2010, 2024):
            q = d[yr == y][[s, o]].dropna()
            if len(q) >= 15:
                by[y] = spearmanr(q[s], q[o])[0]
        base = [v for y, v in by.items() if y <= 2017]; test = [v for y, v in by.items() if y >= 2021]
        res[name] = dict(base=round(float(np.mean(base)), 3) if base else None, test=round(float(np.mean(test)), 3) if test else None,
                         test_by_year={int(k): round(float(v), 3) for k, v in by.items() if k >= 2021}, rows=int(len(d)))
    out[kind] = res
json.dump(out, open(f"{B}/studies/split_sample_check_2026-12-11.json", "w"), indent=1)
print(json.dumps(out, indent=1))

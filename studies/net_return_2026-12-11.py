"""Engine v4 (11 Dec 2026): does taking off service charges change which buildings win? Fixed before the run.

Service charges exist from budget year 2019 (data.dubai OA budgets), so only the test years 2021-2023 can be checked.
For projects with a charge in year t: net yield = gross yield - charge per m2 / sale price per m2.
Realised net Return R3net = price change + rent years x net yield. Compared on R3net (rank, raw and net of price level and
momentum): the tested model with gross yield (weights frozen) against the same model with net yield in its place.
Expected: small gain for the net version (buildings with heavy charges lose some of their yield edge).
Also reported: how much charges take off the yield, and how far ranks move when charges are taken off today.
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
B = "/home/claude/atlas-gps"
P = pd.read_parquet("/home/claude/study/return_buildings_panel.parquet")
W = json.load(open(f"{B}/studies/return_buildings_2026-12-11.json"))["weights"]
c = pd.read_parquet(f"{B}/data/v4/store/charges.parquet").rename(columns={"project_number": "pn", "budget_year": "year"}).set_index(["pn", "year"])
P = P.join(c[["charge_aed_m2"]], how="left")
P["drag"] = P.charge_aed_m2 / P.sp
P["YN_v"] = P.YP_v - P.drag
Q = P[P.drag.notna() & P.P3.notna()].copy()
Q["R3net"] = np.exp(Q.P3) - 1 + Q.rent_years * Q.YN_v
rk = lambda d, col: d.groupby(level=1)[col].rank(pct=True)
Q["YIELD_N"] = rk(Q, "YN_v")
for col in ("YIELD_P", "YIELD_A", "READING", "PREMIUM", "PRICE", "MOM"):
    Q[col] = rk(Q, col)
Q["M_GROSS"] = W["const"] + W["YIELD_P"] * Q.YIELD_P + W["YIELD_A"] * Q.YIELD_A + W["READING"] * Q.READING + W["PREMIUM"] * Q.PREMIUM
Q["M_NET"] = W["const"] + W["YIELD_P"] * Q.YIELD_N + W["YIELD_A"] * Q.YIELD_A + W["READING"] * Q.READING + W["PREMIUM"] * Q.PREMIUM
Q["o_r"] = rk(Q, "R3net")
net = pd.Series(np.nan, index=Q.index)
for y, d in Q.groupby(level=1):
    if len(d) < 20:
        continue
    X = np.c_[np.ones(len(d)), d.PRICE, d.MOM.fillna(.5)]
    b, *_ = np.linalg.lstsq(X, d.o_r.values, rcond=None)
    net.loc[d.index] = d.o_r.values - X @ b
Q["o_n"] = net
yr = Q.index.get_level_values(1)
out = dict(made="2026-12-11", rows=int(len(Q)), by_year=Q.groupby(level=1).size().to_dict(), median_drag=round(float(Q.drag.median()), 4),
           median_gross=round(float(Q.YP_v.median()), 4), median_net=round(float(Q.YN_v.median()), 4), results={})
for m in ("M_GROSS", "M_NET"):
    out["results"][m] = {o: {int(y): round(float(spearmanr(Q[yr == y][m], Q[yr == y][o], nan_policy="omit")[0]), 3) for y in (2021, 2022, 2023) if (yr == y).sum() >= 20}
                         for o in ("o_r", "o_n")}
json.dump(out, open(f"{B}/studies/net_return_2026-12-11.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))

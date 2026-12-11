"""Engine v4, step 2-3 (11 Dec 2026): the Return target, and what predicts it. Fixed before the run.

Return (what an owner earns) over 3 years from the start of year t, per area:
  R3 = price change (building by building, as in all earlier tests) + 3 x the gross rent yield at t.
  Yield at t = same-building yield: for each DLD project with 5+ home sales and 10+ new home leases in year t,
  median new-lease rent per m2 / median sale price per m2; the area's yield is the median over its projects
  (weighted by leases). Rent comes from the full Ejari export (10 Dec 2026, homes only: flats and villas, one property
  per contract, rent 100-10,000 AED/m2/yr). Service charges are not taken off yet (gross yield).
Outcomes: R3 and price-only P3, each raw and net of price level and momentum (as before).
Panel: every DLD area with 30+ home sales in the year. Base years 2010-2017 (outcomes end by 2020), test 2021-2023.
Signals (sign expected, before the run):
  YIELD   same-building gross yield at t             (+ on R3; + on P3 too: cheap-for-rent areas catch up)
  RENT_G  new-lease rent per m2, change from t-1     (+)
  RENEW   renewals' share of home leases at t        (+: people stay)
  FAMILY  share of home leases with 2+ bedrooms      (+)
  PRICE   price level rank                           (- on raw: cheaper areas grow more; not judged on net)
  MOM     last year's price change rank             (judged on raw only)
Also, on the 65 areas the Gravity tests used: today's READING, PEOPLE, LIFE, MONEY, G_EQ against R3 and P3.
Pass for a new signal: right sign on R3 net in base and test, and right in two thirds of the test years.
"""
import json, sys, numpy as np, pandas as pd
from scipy.stats import spearmanr

B = "/home/claude/atlas-gps"
sys.path.insert(0, B)
t = pd.read_parquet(f"{B}/data/store/tx.parquet")
t = t[(t.date >= "2006-01-01") & (t.date <= "2026-11-30")].copy()
t["year"] = t.date.dt.year
t["area"] = t.area.astype(str).str.strip().str.lower()
res_ = t[t.usage == "Residential"]
S = res_[(res_.grp == "Sales") & res_.ptype.isin(["Unit", "Villa"])].copy()
S["ppsm"] = S.price / S["size"]
S = S[S.ppsm.between(1500, 150000) & S.pn.notna() & (S.bname.fillna("") != "")]
S["bkey"] = S.pn.astype("Int64").astype(str) + "|" + S.bname.str.upper().str.strip()
bm = S.groupby(["area", "bkey", "year"]).ppsm.agg(["median", "size"]).reset_index()
bm = bm[bm["size"] >= 5]


def area_change(k):
    a = bm.merge(bm, on=["area", "bkey"], suffixes=("", "_k"))
    a = a[a.year_k == a.year + k]
    a["lc"] = np.log(a["median_k"] / a["median"]); a["w"] = np.minimum(a["size"], a["size_k"])
    g = a.groupby(["area", "year"]).apply(lambda d: pd.Series({"chg": np.average(d.lc, weights=d.w), "nb": len(d)}), include_groups=False)
    return g[g.nb >= 3].chg


chg = {k: area_change(k) for k in (1, 3)}
years = range(2009, 2027)
f = pd.DataFrame(index=pd.MultiIndex.from_product([sorted(S.area.unique()), years], names=["area", "year"]))
f["n_sales"] = S.groupby(["area", "year"]).size()
f["price"] = S.groupby(["area", "year"]).ppsm.median()
m1 = chg[1].copy(); m1.index = pd.MultiIndex.from_arrays([m1.index.get_level_values(0), m1.index.get_level_values(1) + 1])
f["momentum"] = m1.reindex(f.index)
f["P3"] = chg[3].reindex(f.index)

# rent: homes, plausible, from the full export
R = pd.read_parquet(f"{B}/data/v4/store/rent_all.parquet", columns=["area", "year", "reg", "psm", "ok_rent", "rooms", "project_no"])
R = R[R.ok_rent].copy()
R["area"] = R.area.astype(str).str.strip().str.lower()
N = R[R.reg == 1]
g = R.groupby(["area", "year"])
f["n_leases"] = g.size().reindex(f.index)
f["RENEW_v"] = g.reg.apply(lambda s: (s == 2).mean()).reindex(f.index)
f["FAMILY_v"] = g.rooms.apply(lambda s: (s >= 2).mean()).reindex(f.index)
rn = N.groupby(["area", "year"]).psm.median()
f["rent_new"] = rn.reindex(f.index)
f["RENT_G_v"] = np.log(f.rent_new / f.rent_new.groupby(level=0).shift(1))
# same-building yield
sp = S.groupby(["area", "pn", "year"]).ppsm.agg(["median", "size"]).reset_index()
sp = sp[sp["size"] >= 5]
rp = N.dropna(subset=["project_no"]).groupby(["area", "project_no", "year"]).psm.agg(["median", "size"]).reset_index()
rp = rp[rp["size"] >= 10]
yb = sp.merge(rp, left_on=["area", "pn", "year"], right_on=["area", "project_no", "year"], suffixes=("_s", "_r"))
yb["y"] = yb.median_r / yb.median_s
yb = yb[yb.y.between(0.01, 0.20)]
ya = yb.groupby(["area", "year"]).apply(lambda d: pd.Series({"y": float(np.average(d.y, weights=d.size_r)), "nproj": len(d)}), include_groups=False)
f["YIELD_v"] = ya.y.where(ya.nproj >= 2).reindex(f.index)
f["yield_projects"] = ya.nproj.reindex(f.index)
f["R3"] = np.exp(f.P3) - 1 + 3 * f.YIELD_v

P = f[f.n_sales >= 30].copy()
rk = lambda c: P.groupby(level=1)[c].rank(pct=True)
P["PRICE"], P["MOM"] = rk("price"), rk("momentum")
for c in ("YIELD", "RENT_G", "RENEW", "FAMILY"):
    P[c] = rk(c + "_v")
for o in ("R3", "P3"):
    P[o + "_r"] = rk(o)
    net = pd.Series(np.nan, index=P.index)
    for y, d in P.groupby(level=1):
        d = d.dropna(subset=[o + "_r", "PRICE"])
        if len(d) < 8:
            continue
        X = np.c_[np.ones(len(d)), d.PRICE, d.MOM.fillna(0.5)]
        b, *_ = np.linalg.lstsq(X, d[o + "_r"].values, rcond=None)
        net.loc[d.index] = d[o + "_r"].values - X @ b
    P[o + "_n"] = net
yr = P.index.get_level_values(1)
BASE, TEST = list(range(2010, 2018)), [2021, 2022, 2023]


def per_year(s, o, ys):
    out = {}
    for y in ys:
        d = P[(yr == y)][[s, o]].dropna()
        if len(d) >= 8:
            out[y] = spearmanr(d[s], d[o])[0]
    return out


def judge(s, o, sign=1):
    b, te = per_year(s, o, BASE), per_year(s, o, TEST)
    mb = float(np.mean(list(b.values()))) if b else None
    mt = float(np.mean(list(te.values()))) if te else None
    right = sum(1 for v in te.values() if np.sign(v) == sign)
    return dict(base=None if mb is None else round(mb, 3), test=None if mt is None else round(mt, 3),
                test_right=f"{right}/{len(te)}", years_base=len(b), by_year={int(k): round(v, 3) for k, v in te.items()},
                pass_=bool(mb is not None and mt is not None and np.sign(mb) == sign and np.sign(mt) == sign and right >= 2 * len(te) / 3))


out = dict(made="2026-12-11", panel_rows=int(len(P)), areas=int(P.index.get_level_values(0).nunique()),
           rows_with_R3=int(P.R3.notna().sum()), rows_with_yield=int(P.YIELD_v.notna().sum()),
           yield_median=round(float(P.YIELD_v.median()), 4), signals={})
for s, sign in (("YIELD", 1), ("RENT_G", 1), ("RENEW", 1), ("FAMILY", 1), ("PRICE", -1), ("MOM", 1)):
    out["signals"][s] = {o: judge(s, o, sign) for o in (["R3_n", "R3_r", "P3_n", "P3_r"] if s not in ("PRICE", "MOM") else ["R3_r", "P3_r"])}
# how much of Return is price vs rent
both = P.dropna(subset=["R3", "P3", "YIELD_v"])
out["return_split"] = dict(rows=int(len(both)), median_price_part=round(float((np.exp(both.P3) - 1).median()), 3),
                           median_rent_part=round(float((3 * both.YIELD_v).median()), 3),
                           corr_R3_rank_P3_rank=round(float(both.R3.rank().corr(both.P3.rank())), 3))
# today's layers on the 65 areas the Gravity tests used
G = pd.read_parquet("/home/claude/study/gravity_full_panel.parquet") if __import__("os").path.exists("/home/claude/study/gravity_full_panel.parquet") else None
if G is not None:
    cols = [c for c in ("READING", "PEOPLE1", "LIFE1", "MONEY1", "G_EQ", "AS3") if c in G.columns]
    J = P.join(G[cols], how="inner")
    out["today_layers_rows"] = int(len(J))
    keep = P
    P = J; yr = P.index.get_level_values(1)
    out["today_layers"] = {c: {o: judge(c, o, 1) for o in ("R3_n", "R3_r", "P3_n", "P3_r")} for c in cols}
    for s in ("YIELD", "RENEW", "FAMILY"):
        out["today_layers"][s + " (same 65 areas)"] = {o: judge(s, o, 1) for o in ("R3_n", "R3_r")}
    P = keep
P.to_parquet("/home/claude/study/return_panel.parquet")
json.dump(out, open(f"{B}/studies/return_target_2026-12-11.json", "w"), indent=1)
print(json.dumps(out, indent=1))

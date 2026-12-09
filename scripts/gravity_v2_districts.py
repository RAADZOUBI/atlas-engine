"""Gravity v2 — Dubai-wide district test (step 1).

Data: all DLD transactions (26 May 2026 export, complete to 20 May 2026) and all Ejari residential leases,
aggregated per DLD area and year. For each year-end 2009–2023 every district gets its commitment signals from data
known by then; the outcome is its price change over the next 2 and 3 years, measured building by building so a change
in the mix of what sold does not read as a price change.
Each signal is judged (a) on its own and (b) beyond cheapness and momentum: the outcome is first cleared of what the
district's price level and last year's price change already predict, and the signal is tested on what is left.
Fit years 2009–2019, test years 2020–2023.
Usage: python3 -I gravity_v2_districts.py <atlas_gps_dir>
"""
import sys, json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

B = sys.argv[1]
t = pd.read_pickle(f"{B}/data/dubai/tx_dubai_may26.pkl")
t = t[t.trans_group_en != "trans_group_en"]
t["date"] = pd.to_datetime(t.instance_date, errors="coerce")
t = t[(t.date >= "2006-01-01") & (t.date <= "2026-05-20")]
t["year"] = t.date.dt.year
t["area"] = t.area_name_en.str.strip().str.lower()
KEEP = {"Sell", "Sell - Pre registration", "Delayed Sell", "Sale On Payment Plan"}
sales_all = t[t.trans_group_en == "Sales"]
S = sales_all[sales_all.procedure_name_en.isin(KEEP) & sales_all.property_type_en.isin(["Unit", "Villa"])
              & (sales_all.property_usage_en == "Residential")].copy()
S["ppsm"] = pd.to_numeric(S.actual_worth, errors="coerce") / pd.to_numeric(S.procedure_area, errors="coerce")
S = S[S.ppsm.between(1_500, 150_000)]
S["bkey"] = S.project_number.str.replace(r"\.0+$", "", regex=True) + "|" + S.building_name_en.str.upper().str.strip()
S.loc[S.bkey == "|", "bkey"] = np.nan
S = S.dropna(subset=["bkey"])

# ---------- composition-controlled price change, area, year y -> y+k ----------
bm = S.groupby(["area", "bkey", "year"]).ppsm.agg(["median", "size"]).reset_index()
bm = bm[bm["size"] >= 5]
def area_change(k):
    a = bm.merge(bm, on=["area", "bkey"], suffixes=("", "_k"))
    a = a[a.year_k == a.year + k]
    a["lc"] = np.log(a["median_k"] / a["median"])
    a["w"] = np.minimum(a["size"], a["size_k"])
    g = a.groupby(["area", "year"]).apply(lambda d: pd.Series({"chg": np.average(d.lc, weights=d.w), "nb": len(d)}), include_groups=False)
    return g[g.nb >= 3].chg
fwd2, fwd3, mom1 = area_change(2), area_change(3), area_change(1)

# ---------- signals per area-year ----------
f = pd.DataFrame(index=pd.MultiIndex.from_product([sorted(S.area.unique()), range(2008, 2026)], names=["area", "year"]))
ns = S.groupby(["area", "year"]).size()
f["n_sales"] = ns
f["price"] = S.groupby(["area", "year"]).ppsm.median()
f["offplan_share"] = S[S.reg_type_en == "Off-Plan Properties"].groupby(["area", "year"]).size() / ns
sa = sales_all.groupby(["area", "year"]).size()
f["mortgage_share"] = t[t.trans_group_en == "Mortgages"].groupby(["area", "year"]).size() / sa
f["gift_share"] = t[t.trans_group_en == "Gifts"].groupby(["area", "year"]).size() / sa
f["volume_growth"] = np.log((ns + 1) / (ns.groupby(level=0).shift(1) + 1))
m1 = mom1.copy(); m1.index = pd.MultiIndex.from_arrays([m1.index.get_level_values(0), m1.index.get_level_values(1) + 1])
f["momentum"] = m1.reindex(f.index)                                    # price change y-1 -> y (known at end of y)
f["formation"] = f.volume_growth - f.momentum

r = pd.read_csv(f"{B}/data/dubai/rent_area_year.csv")
r["area"] = r.area.str.strip().str.lower()
r = r.groupby(["area", "year"]).sum(numeric_only=True)
r = r.reindex(f.index)
f["renewal_share"] = r.renew / (r.new + r.renew)
f["person_share"] = r.person / (r.person + r.company)
f["lease_growth"] = np.log((r.active_dec31 + 1) / (r.active_dec31.groupby(level=0).shift(1) + 1))
f["rent_psm"] = r.rent_sum / r.area_sum
f["yield"] = f.rent_psm / f.price
f["leases"] = r.active_dec31
f["fwd2"], f["fwd3"] = fwd2.reindex(f.index), fwd3.reindex(f.index)
f = f[(f.n_sales >= 30)]
f["price_pct"] = f.groupby(level=1).price.rank(pct=True)

SIG = ["renewal_share", "person_share", "lease_growth", "mortgage_share", "gift_share", "offplan_share",
       "volume_growth", "formation", "yield", "price_pct", "momentum"]

def residualize(d, out):
    """outcome minus what price level and momentum predict, per year (OLS)"""
    res = pd.Series(np.nan, index=d.index)
    for y, g in d.groupby(level=1):
        g = g[[out, "price_pct", "momentum"]].dropna()
        if len(g) < 15:
            continue
        X = np.column_stack([np.ones(len(g)), g.price_pct, g.momentum])
        beta, *_ = np.linalg.lstsq(X, g[out].values, rcond=None)
        res.loc[g.index] = g[out].values - X @ beta
    return res

f["res2"] = residualize(f, "fwd2"); f["res3"] = residualize(f, "fwd3")

def yearly_corr(d, sig, out):
    rs = []
    for y, g in d.groupby(level=1):
        g = g[[sig, out]].dropna()
        if len(g) >= 15:
            rs.append(spearmanr(g[sig], g[out]).statistic)
    rs = pd.Series(rs)
    return (round(rs.mean(), 3), round((rs > 0).mean(), 2), len(rs)) if len(rs) else (None, None, 0)

fit = f[f.index.get_level_values(1) <= 2019]; tst = f[f.index.get_level_values(1) >= 2020]
table = {}
for sname in SIG:
    table[sname] = {"fit_raw2": yearly_corr(fit, sname, "fwd2"), "test_raw2": yearly_corr(tst, sname, "fwd2"),
                    "fit_beyond2": yearly_corr(fit, sname, "res2"), "test_beyond2": yearly_corr(tst, sname, "res2"),
                    "fit_beyond3": yearly_corr(fit, sname, "res3"), "test_beyond3": yearly_corr(tst, sname, "res3")}

# downturns: as-of the year before, outcome = composition-controlled change over the downturn
down = {}
for label, y0, k in [("2008 crash (2008 -> 2010)", 2008, 2), ("2014-17 slide (2014 -> 2017)", 2014, 3), ("2020 (2019 -> 2020)", 2019, 1)]:
    chg = area_change(k)
    d = f.xs(y0, level=1).copy()
    d["chg"] = chg.xs(y0, level=1).reindex(d.index) if y0 in chg.index.get_level_values(1) else np.nan
    d = d.dropna(subset=["chg"])
    down[label] = {"districts": len(d), **{s_: round(spearmanr(d[s_], d.chg, nan_policy="omit").statistic, 3) for s_ in SIG}}

out = {"district_years": len(f), "districts": int(f.index.get_level_values(0).nunique()),
       "with_fwd2": int(f.fwd2.notna().sum()), "with_leases": int(f.renewal_share.notna().sum()),
       "signals": table, "downturns": down}
f.to_csv(f"{B}/out/gravity_v2_district_signals.csv")
json.dump(out, open(f"{B}/out/gravity_v2_districts.json", "w"), indent=1, default=str)
print({k: out[k] for k in ["district_years", "districts", "with_fwd2", "with_leases"]})
print(f"{'signal':16s} {'fit raw':>16s} {'test raw':>16s} {'fit beyond':>16s} {'test beyond':>16s} {'test beyond 3y':>16s}")
for s_, v in table.items():
    print(f"{s_:16s} " + " ".join(f"{str(v[k]):>16s}" for k in ["fit_raw2", "test_raw2", "fit_beyond2", "test_beyond2", "test_beyond3"]))
for k, v in down.items():
    print(k, v)

"""Atlas Engine v2 — Asset fair-value backtest (v0 comparables model).

Walk-forward: for every quarter from 2010, each sale in that quarter is valued using only sales
registered BEFORE the quarter started (12-month window), time-adjusted by a 3-month rolling area index.
Comparable levels, first that has enough sales wins:
  L1 same building, same type and rooms (>=3)   L2 same building, same type (>=5)
  L3 same project, same type and rooms (>=3)    L4 same area, same type, rooms and registration type (>=10, last 6 months)
Usage: python3 -I backtest_asset.py <atlas_gps_dir>
"""
import sys, json
import numpy as np
import pandas as pd

B = sys.argv[1]
sys.path.insert(0, f"{B}/scripts"); from dld_tx import load_tx, COMPLETE_TO
tx = load_tx(B)
tx = tx[pd.to_datetime(tx.instance_date, errors="coerce") <= COMPLETE_TO]      # complete data only
s = tx[(tx.trans_group_en == "Sales")].drop_duplicates("transaction_id").copy()
KEEP = {"Sell", "Sell - Pre registration", "Delayed Sell", "Sale On Payment Plan"}   # arm's-length sales only
s = s[s.procedure_name_en.isin(KEEP) & (s.property_type_en == "Unit") & (s.property_sub_type_en != "")]
s["date"] = pd.to_datetime(s.instance_date, errors="coerce")
s["size"] = pd.to_numeric(s.procedure_area, errors="coerce")
s["price"] = pd.to_numeric(s.actual_worth, errors="coerce")
s = s.dropna(subset=["date", "size", "price"])
s["ppsm"] = s.price / s["size"]
raw = len(s)
s = s[(s["size"].between(15, 2000)) & (s.price >= 100_000) & (s.ppsm.between(2_000, 150_000))].copy()   # obvious bad records

creek = pd.read_csv(f"{B}/out/creek/creek-island-engine-keys.csv", dtype=str).fillna("")
island_pn = set(pd.to_numeric(creek.dld_project_no[creek.dld_project_no != ""]).astype(int))
s["pn"] = pd.to_numeric(s.project_number, errors="coerce")
s["market"] = np.where(s.area_name_en == "Business Bay", "Business Bay",
                np.where(s.pn.isin(island_pn), "Creek Island", "Al Khairan First (off island)"))
s["bkey"] = s.project_number + "|" + s.building_name_en.str.upper().str.replace(r"\s+", " ", regex=True).str.strip()
s.loc[s.building_name_en == "", "bkey"] = ""
s["ptype"] = s.property_sub_type_en
s["rooms"] = s.rooms_en.replace("", "unknown")
s["reg"] = s.reg_type_en
s["month"] = s.date.dt.to_period("M")
s["q"] = s.date.dt.to_period("Q")

# 3-month rolling monthly median ppsm per area x type: the time index (uses each month's own sales only)
idx = (s.groupby(["area_name_en", "ptype", "month"]).ppsm.median().rename("m").reset_index()
         .sort_values("month"))
idx["I"] = idx.groupby(["area_name_en", "ptype"]).m.transform(lambda x: x.rolling(3, min_periods=1).median())
I = idx.set_index(["area_name_en", "ptype", "month"]).I

LEVELS = [("L1 same building, type, rooms", ["bkey", "ptype", "rooms"], 3, 365),
          ("L2 same building, type", ["bkey", "ptype"], 5, 365),
          ("L3 same project, type, rooms", ["project_number", "ptype", "rooms"], 3, 365),
          ("L4 same area, type, rooms, reg", ["area_name_en", "ptype", "rooms", "reg"], 10, 182)]

out = []
for q in sorted(s.q.unique()):
    if q.year < 2010:
        continue
    qs = q.start_time
    test = s[s.q == q].copy()
    hist = s[(s.date < qs) & (s.date >= qs - pd.Timedelta(days=365))].copy()
    if hist.empty:
        continue
    ref_m = (qs - pd.Timedelta(days=1)).to_period("M")          # last full month known at quarter start
    ref = I.reindex(pd.MultiIndex.from_arrays([hist.area_name_en, hist.ptype, [ref_m] * len(hist)])).values
    own = I.reindex(pd.MultiIndex.from_arrays([hist.area_name_en, hist.ptype, hist.month])).values
    adj = np.where(np.isfinite(ref) & np.isfinite(own) & (own > 0), ref / own, 1.0)
    hist["adj_ppsm"] = hist.ppsm * adj
    test["est_ppsm"] = np.nan
    test["level"] = "no estimate"
    test["n_comps"] = 0
    for name, keys, nmin, days in LEVELS:
        h = hist[hist.date >= qs - pd.Timedelta(days=days)]
        if "bkey" in keys or "project_number" in keys:
            col = "bkey" if "bkey" in keys else "project_number"
            h = h[h[col] != ""]
        g = h.groupby(keys).adj_ppsm.agg(comp_median="median", comp_n="size").reset_index()
        g = g[g.comp_n >= nmin]
        m = test[test.level == "no estimate"].reset_index().merge(g, on=keys, how="inner").set_index("index")
        test.loc[m.index, "est_ppsm"] = m["comp_median"]
        test.loc[m.index, "level"] = name
        test.loc[m.index, "n_comps"] = m["comp_n"]
    out.append(test)

R = pd.concat(out)
R["est"] = R.est_ppsm * R["size"]
R["err"] = (R.est - R.price) / R.price
R["ape"] = R.err.abs()
R["period"] = np.where(R.date.dt.year <= 2019, "2010–2019", "2020–May 2026")

def stats(g):
    e = g[g.level != "no estimate"]
    return pd.Series({"sales": len(g), "valued_pct": round(100 * len(e) / len(g), 1) if len(g) else 0,
                      "median_abs_error_pct": round(100 * e.ape.median(), 1) if len(e) else None,
                      "within_10pct": round(100 * (e.ape <= 0.10).mean(), 1) if len(e) else None,
                      "within_20pct": round(100 * (e.ape <= 0.20).mean(), 1) if len(e) else None,
                      "median_bias_pct": round(100 * e.err.median(), 1) if len(e) else None})

res = {"rules": {"sales_after_cleaning": len(s), "dropped_as_bad_records": raw - len(s)},
       "overall": stats(R).to_dict()}
for k in ["market", "period", "reg", "level", "ptype"]:
    res["by_" + k] = {str(key): stats(g).to_dict() for key, g in R.groupby(k)}
res["by_market_period"] = {f"{a} | {b}": stats(g).to_dict() for (a, b), g in R.groupby(["market", "period"])}
res["by_year"] = {int(y): stats(g).to_dict() for y, g in R.groupby(R.date.dt.year)}
R[["transaction_id", "date", "market", "project_number", "building_name_en", "ptype", "rooms", "reg", "size", "price",
   "level", "n_comps", "est", "err"]].to_csv(f"{B}/out/backtest_asset_v0_sales.csv", index=False)
json.dump(res, open(f"{B}/out/backtest_asset_v0.json", "w"), indent=1, default=str)
print(json.dumps({k: res[k] for k in ["rules", "overall", "by_market", "by_period", "by_reg", "by_level"]}, indent=1, default=str))

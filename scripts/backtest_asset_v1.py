"""Atlas Engine v2 — Asset fair-value backtest, v1 fixes, tested one by one against v0.

Same walk-forward as v0 (each sale valued only from sales registered before its quarter started).
Fixes:
  SIZE   — bigger units sell for less per sq m: comparables are moved to the target unit's size with an
           elasticity fitted each quarter on past sales only (within the same building, type and rooms).
  DEV    — new launches: before falling back to the whole area, use the same developer's recent off-plan
           sales in the same area (a developer prices a launch close to its other launches).
  OFFICE — offices sell rarely: building-level comparables look back 24 months instead of 12.
Developer launch price lists in the area packs are current snapshots, so they cannot be backtested; they can
only be used live.
Usage: python3 -I backtest_asset_v1.py <atlas_gps_dir>
"""
import sys, json
import numpy as np
import pandas as pd

B = sys.argv[1]
sys.path.insert(0, f"{B}/scripts"); from dld_tx import load_tx, COMPLETE_TO
tx = load_tx(B)
tx = tx[pd.to_datetime(tx.instance_date, errors="coerce") <= COMPLETE_TO]
s = tx[tx.trans_group_en == "Sales"].copy()
KEEP = {"Sell", "Sell - Pre registration", "Delayed Sell", "Sale On Payment Plan"}
s = s[s.procedure_name_en.isin(KEEP) & (s.property_type_en == "Unit") & (s.property_sub_type_en != "")]
s["date"] = pd.to_datetime(s.instance_date, errors="coerce")
s["size"] = pd.to_numeric(s.procedure_area, errors="coerce")
s["price"] = pd.to_numeric(s.actual_worth, errors="coerce")
s = s.dropna(subset=["date", "size", "price"])
s["ppsm"] = s.price / s["size"]
s = s[(s["size"].between(15, 2000)) & (s.price >= 100_000) & (s.ppsm.between(2_000, 150_000))].copy()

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
s["lsize"] = np.log(s["size"])

proj = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False).fillna("")
proj["pn"] = pd.to_numeric(proj.project_number, errors="coerce")
dev = proj.dropna(subset=["pn"]).drop_duplicates("pn").set_index("pn").developer_number
s["dev"] = s.pn.map(dev).fillna("")

idx = (s.groupby(["area_name_en", "ptype", "month"]).ppsm.median().rename("m").reset_index().sort_values("month"))
idx["I"] = idx.groupby(["area_name_en", "ptype"]).m.transform(lambda x: x.rolling(3, min_periods=1).median())
I = idx.set_index(["area_name_en", "ptype", "month"]).I
S0 = np.log(100.0)                                                   # reference size: 100 sq m

def size_beta(h):
    """ppsm elasticity to size per type, within building+type+rooms groups (past sales only)"""
    g = h[h.bkey != ""].copy()
    g["n"] = g.groupby(["bkey", "ptype", "rooms"]).lsize.transform("size")
    g = g[g.n >= 3]
    g["x"] = g.lsize - g.groupby(["bkey", "ptype", "rooms"]).lsize.transform("mean")
    g["y"] = np.log(g.adj_ppsm) - g.groupby(["bkey", "ptype", "rooms"]).adj_ppsm.transform(lambda v: np.log(v).mean())
    out = {}
    for t, d in g.groupby("ptype"):
        sxx = (d.x ** 2).sum()
        out[t] = float(np.clip((d.x * d.y).sum() / sxx, -0.6, 0.2)) if sxx > 1 and len(d) >= 30 else 0.0
    return out

def run(SIZE=False, DEV=False, OFFICE=False, RECENT=False, REG=False):
    out = []
    for q in sorted(s.q.unique()):
        if q.year < 2010:
            continue
        qs = q.start_time
        test = s[s.q == q].copy()
        hist = s[(s.date < qs) & (s.date >= qs - pd.Timedelta(days=730))].copy()
        if hist.empty:
            continue
        ref_m = (qs - pd.Timedelta(days=1)).to_period("M")
        ref = I.reindex(pd.MultiIndex.from_arrays([hist.area_name_en, hist.ptype, [ref_m] * len(hist)])).values
        own = I.reindex(pd.MultiIndex.from_arrays([hist.area_name_en, hist.ptype, hist.month])).values
        hist["adj_ppsm"] = hist.ppsm * np.where(np.isfinite(ref) & np.isfinite(own) & (own > 0), ref / own, 1.0)
        beta = size_beta(hist[hist.date >= qs - pd.Timedelta(days=365)]) if SIZE else {}
        hb = hist.ptype.map(beta).fillna(0.0).values
        hist["v"] = hist.adj_ppsm * np.exp(hb * (S0 - hist.lsize))     # comparable moved to 100 sq m
        tb = test.ptype.map(beta).fillna(0.0).values
        test["est_ppsm"] = np.nan; test["level"] = "no estimate"; test["n_comps"] = 0
        levels = []
        if RECENT:
            levels.append(("L0 same building, type, rooms, last 6 months", ["bkey", "ptype", "rooms"], 3, 182))
        if REG:
            levels.append(("L1r same building, type, rooms, registration type", ["bkey", "ptype", "rooms", "reg"], 3, 365))
        levels += [("L1 same building, type, rooms", ["bkey", "ptype", "rooms"], 3, 365),
                  ("L2 same building, type", ["bkey", "ptype"], 5, 365),
                  ("L3 same project, type, rooms", ["project_number", "ptype", "rooms"], 3, 365)]
        if DEV:
            levels.append(("L3b same developer, area, type, rooms, off-plan", ["dev", "area_name_en", "ptype", "rooms", "reg"], 5, 365))
        levels.append(("L4 same area, type, rooms, reg", ["area_name_en", "ptype", "rooms", "reg"], 10, 182))
        for name, keys, nmin, days in levels:
            todo = test.level == "no estimate"
            if not todo.any():
                break
            win = np.full(len(hist), days)
            if OFFICE and name[:2] in ("L1", "L2", "L3") and not name.startswith("L3b"):
                win = np.where(hist.ptype.values == "Office", 730, days)
            h = hist[(qs - hist.date).dt.days.values < win]
            col = "bkey" if "bkey" in keys else ("project_number" if "project_number" in keys else ("dev" if "dev" in keys else None))
            if col:
                h = h[h[col] != ""]
            if name.startswith("L3b"):
                h = h[h.reg == "Off-Plan Properties"]
            g = h.groupby(keys).v.agg(comp_median="median", comp_n="size").reset_index()
            g = g[g.comp_n >= nmin]
            sub = test[todo]
            if name.startswith("L3b"):
                sub = sub[(sub.reg == "Off-Plan Properties") & (sub.dev != "")]
            m = sub.reset_index().merge(g, on=keys, how="inner").set_index("index")
            test.loc[m.index, "est_ppsm"] = m.comp_median
            test.loc[m.index, "level"] = name
            test.loc[m.index, "n_comps"] = m.comp_n
        test["est_ppsm"] = test.est_ppsm * np.exp(tb * (test.lsize - S0))   # back to the target's size
        out.append(test)
    R = pd.concat(out)
    R["err"] = (R.est_ppsm * R["size"] - R.price) / R.price
    R["ape"] = R.err.abs()
    return R

def stats(g):
    e = g[g.level != "no estimate"]
    return {"sales": len(g), "valued_pct": round(100 * len(e) / len(g), 1),
            "median_abs_error_pct": round(100 * e.ape.median(), 1), "within_10pct": round(100 * (e.ape <= 0.10).mean(), 1),
            "within_20pct": round(100 * (e.ape <= 0.20).mean(), 1), "median_bias_pct": round(100 * e.err.median(), 1)}

def table(R):
    t = {"all": stats(R)}
    for k in ["market", "reg"]:
        t.update({v: stats(g) for v, g in R.groupby(k)})
    t.update({v: stats(g) for v, g in R[R.ptype.isin(["Flat", "Office"])].groupby("ptype")})
    t["new launches (L4 in v0)"] = None
    return t

variants = {"v0": {}, "+size": {"SIZE": True}, "+developer": {"DEV": True}, "+office": {"OFFICE": True},
            "+recent": {"RECENT": True}, "+reg match": {"REG": True},
            "v1 = dev+recent+reg": {"DEV": True, "RECENT": True, "REG": True}}
res, runs = {}, {}
for name, kw in variants.items():
    runs[name] = run(**kw)
    res[name] = table(runs[name])
# the same sales that v0 could only value from the whole area: how did each version do on them?
hard = set(runs["v0"].loc[runs["v0"].level.str.startswith("L4"), "transaction_id"])
for name, R in runs.items():
    res[name]["new launches (L4 in v0)"] = stats(R[R.transaction_id.isin(hard)])
    res[name]["size_beta_last_quarter"] = None
res["v1 = dev+recent+reg"]["by_level"] = {k: stats(g) for k, g in runs["v1 = dev+recent+reg"].groupby("level")}
res["v1 = dev+recent+reg"]["by_year"] = {int(y): stats(g)["median_abs_error_pct"] for y, g in runs["v1 = dev+recent+reg"].groupby(runs["v1 = dev+recent+reg"].date.dt.year)}
runs["v1 = dev+recent+reg"][["transaction_id", "date", "market", "project_number", "building_name_en", "ptype", "rooms", "reg", "size",
                        "price", "level", "n_comps", "est_ppsm", "err"]].to_csv(f"{B}/out/backtest_asset_v1_sales.csv", index=False)
json.dump(res, open(f"{B}/out/backtest_asset_v1.json", "w"), indent=1, default=str)
rows = ["all", "Business Bay", "Creek Island", "Existing Properties", "Off-Plan Properties", "Flat", "Office", "new launches (L4 in v0)"]
print("median abs error % (within 10%)")
print(f"{'':26s}" + "".join(f"{v:>17s}" for v in variants))
for r in rows:
    print(f"{r:26s}" + "".join(f"{res[v][r]['median_abs_error_pct']:>9.1f} ({res[v][r]['within_10pct']:>4.1f})" for v in variants))
print("valued %:", {v: res[v]["all"]["valued_pct"] for v in variants})
print("bias %:", {v: res[v]["all"]["median_bias_pct"] for v in variants})

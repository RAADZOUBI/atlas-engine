"""People Gravity at project level, inside the engine's three DLD areas (10 Dec 2026).

Fixed before the run (the same three signals as the area test, no weights learned, so every year is a test):
  holding    - ready-home resales in the year per unit in the project (lower = more holding)
  occupancy  - leases started in the year (new and renewed) per unit
  renewals   - renewed leases / all leases in the year (20+ leases)
  PEOPLE     - mean of the three ranks within the area and year
Projects: finished by the end of the year, 20+ units in the DLD register.
Outcome: the project's flat price change over 1 and 3 years (median AED/m2, 5+ flat sales in each year), ranked within area and year.
Also the outcome net of price level and last year's change (per-year OLS on ranks).
Phase per year from the engine's Dubai rule. Pass, set now: People positive on average in falling years (resilience)
and not negative in rising years.
"""
import json, numpy as np, pandas as pd
from scipy.stats import spearmanr
B = "/home/claude/atlas-gps"
AREAS = ["Business Bay", "Al Barsha South Fourth", "Al Khairan First"]
t = pd.read_parquet(f"{B}/data/store/tx.parquet")
t = t[t.area.isin(AREAS) & (t.date <= "2026-11-30") & t.pn.notna()].copy()
t["year"] = t.date.dt.year; t["pn"] = t.pn.astype(int)
F = t[(t.grp == "Sales") & (t.ptype == "Unit")].copy()
F["ppsm"] = F.price / F["size"]
F = F[F["size"].between(15, 2000) & (F.price >= 1e5) & F.ppsm.between(2000, 150000)]
p = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False)
p["pn"] = pd.to_numeric(p.project_number, errors="coerce"); p["units"] = pd.to_numeric(p.no_of_units, errors="coerce")
p["done"] = pd.to_datetime(p.completion_date.where(p.completion_date.notna(), p.project_end_date), errors="coerce")
p = p[p.area_name_en.isin(AREAS) & (p.units >= 20) & p.pn.notna()].drop_duplicates("pn").set_index("pn")
R = pd.read_parquet(f"{B}/data/store/rent.parquet")
R = R[R.area.isin(AREAS) & (R.usage.astype(str) == "Residential") & R.pn.notna()].copy()
R["year"] = R.start.dt.year; R["pn"] = R.pn.astype(int); R["rtype"] = R.rtype.astype(str)

years = range(2013, 2027)
rows = []
med = F.groupby(["pn", "year"]).ppsm.agg(["median", "size"])
med = med[med["size"] >= 5]["median"]
ready = F[F.reg == "Existing Properties"].groupby(["pn", "year"]).size()
leases = R.groupby(["pn", "year"]).size()
renew = R[R.rtype == "Renew"].groupby(["pn", "year"]).size()
for pn, v in p.iterrows():
    for y in years:
        if pd.isna(v.done) or v.done > pd.Timestamp(f"{y}-12-31"):
            continue
        L = leases.get((pn, y), 0)
        rows.append(dict(pn=pn, area=v.area_name_en, year=y, units=v.units,
                         holding=-ready.get((pn, y), 0) / v.units, occupancy=L / v.units,
                         renewal=renew.get((pn, y), 0) / L if L >= 20 else np.nan,
                         price=med.get((pn, y), np.nan), prev=med.get((pn, y - 1), np.nan),
                         **{f"out_{k}": np.log(med.get((pn, y + k), np.nan) / med.get((pn, y), np.nan)) for k in (1, 3)}))
d = pd.DataFrame(rows)
d["mom"] = np.log(d.price / d.prev)
g = d.groupby(["area", "year"])
for c in ("holding", "occupancy", "renewal", "price", "mom", "out_1", "out_3"):
    d["r_" + c] = g[c].rank(pct=True)
d["PEOPLE"] = d[["r_holding", "r_occupancy", "r_renewal"]].mean(axis=1, skipna=True)
d["PEOPLE"] = d.groupby(["area", "year"]).PEOPLE.rank(pct=True)
for k in (1, 3):
    o = f"r_out_{k}"
    d[f"net_{k}"] = np.nan
    for y, gg in d.groupby("year"):
        q = gg[[o, "r_price", "r_mom"]].dropna()
        if len(q) >= 20:
            X = np.column_stack([np.ones(len(q)), q.r_price, q.r_mom])
            b, *_ = np.linalg.lstsq(X, q[o].values, rcond=None)
            d.loc[q.index, f"net_{k}"] = q[o] - X @ b
ph = {int(k): v["phase"] for k, v in json.load(open("/home/claude/study/gravity_layers.json"))["phases"].items()}
d["phase"] = d.year.map(ph)
d["side"] = np.where(d.phase.isin(["Rising", "Peak"]), "rising", "falling")
out = {"projects": int(d.pn.nunique()), "project_years": len(d), "signals": {}}
for k in (1, 3):
    for o in (f"r_out_{k}", f"net_{k}"):
        for s in ("PEOPLE", "r_holding", "r_occupancy", "r_renewal", "r_price", "r_mom"):
            res = {}
            for y, gg in d.groupby("year"):
                q = gg[[s, o]].dropna()
                if len(q) >= 20:
                    res[int(y)] = (round(spearmanr(q[s], q[o]).statistic, 3), len(q))
            by = {}
            for side in ("falling", "rising"):
                vals = [v[0] for y, v in res.items() if (ph.get(y) in ("Rising", "Peak")) == (side == "rising")]
                by[side] = dict(mean=round(float(np.mean(vals)), 3) if vals else None, right=f"{sum(x > 0 for x in vals)}/{len(vals)}")
            out["signals"][f"{s} -> {o}"] = dict(by_side=by, years=res)
json.dump(out, open("/home/claude/study/people_project.json", "w"), indent=1)
print("projects", out["projects"], "project-years", out["project_years"])
print(d.groupby("year").agg(n=("pn", "size"), with_price=("out_1", lambda s: s.notna().sum()), phase=("phase", "first")).T.to_string())
for key, v in out["signals"].items():
    b = v["by_side"]
    print(f"{key:28s} falling {b['falling']['mean']} [{b['falling']['right']}]  rising {b['rising']['mean']} [{b['rising']['right']}]  {dict((y, r[0]) for y, r in v['years'].items())}")

"""Alpha fair-value gap, beta: developer asking prices from the area packs vs the engine's fair value.

Asking  = the pack's "Marketing price from" (the developer's entry price), for the project's smallest unit type,
          whose smallest size comes from the pack's unit type breakdown (DLD registry).
Fair    = the engine's comparables for that unit type, as of 20 May 2026 (last complete DLD day), first match wins:
          same project, same type, last 12 months (>=3) / same developer, area, type, off-plan, 12 months (>=5) /
          same area, type, off-plan, 6 months (>=10).
Gap     = (fair - asking) / fair; positive = the developer asks less than the market pays.
Projects that are 98% or more sold are left out: there is no stock left to buy at the list price.
Not backtested: the packs hold today's asking prices only.
Usage: python3 -I alpha_fv_gap.py <atlas_gps_dir>
"""
import sys, json
import numpy as np
import pandas as pd

B = sys.argv[1]
sys.path.insert(0, f"{B}/scripts"); from dld_tx import load_tx, COMPLETE_TO
SQFT = 10.7639
tx = load_tx(B); tx["date"] = pd.to_datetime(tx.instance_date, errors="coerce")
tx = tx[(tx.date <= COMPLETE_TO) & (tx.trans_group_en == "Sales") & (tx.property_type_en == "Unit")]
tx = tx[tx.procedure_name_en.isin({"Sell", "Sell - Pre registration", "Delayed Sell", "Sale On Payment Plan"})].copy()
tx["pn"] = pd.to_numeric(tx.project_number, errors="coerce")
tx["ppsm"] = pd.to_numeric(tx.actual_worth, errors="coerce") / pd.to_numeric(tx.procedure_area, errors="coerce")
tx = tx[tx.ppsm.between(2_000, 150_000)]
proj = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False).fillna("")
proj["pn"] = pd.to_numeric(proj.project_number, errors="coerce")
dev = proj.dropna(subset=["pn"]).drop_duplicates("pn").set_index("pn").developer_number
tx["dev"] = tx.pn.map(dev)
ROOMS = {0: "Studio", 1: "1 B/R", 2: "2 B/R", 3: "3 B/R", 4: "4 B/R", 5: "5 B/R"}

def recent(df, days):
    return df[(COMPLETE_TO - df.date).dt.days < days]

rows = []
for area, area_dld in [("bb", "Business Bay"), ("creek", "Al Khairan First")]:
    a = pd.read_csv(f"{B}/data/{area}/full/Active projects.csv", dtype=str).fillna("")
    ut = pd.read_csv(f"{B}/data/{area}/full/Unit type breakdown.csv", dtype=str).fillna("")
    ut["bed"] = pd.to_numeric(ut.bedrooms, errors="coerce"); ut["smin"] = pd.to_numeric(ut.size_sqft_min, errors="coerce")
    ut["pn"] = pd.to_numeric(ut.project_number, errors="coerce")
    for _, r in a.iterrows():
        pn = pd.to_numeric(r["DLD project number"], errors="coerce")
        ask = pd.to_numeric(r["Marketing price from AED"], errors="coerce")
        units, sold = pd.to_numeric(r["Registered units"], errors="coerce"), pd.to_numeric(r["Registry sold units"], errors="coerce")
        row = dict(area=area_dld, dld_project_no=int(pn) if pd.notna(pn) else "", project=r["Registered project"],
                   developer=r["Developer"], asking_from_aed=ask, sold_share=round(sold / units, 3) if units and pd.notna(sold) else np.nan)
        u = ut[(ut.pn == pn) & ut.bed.notna() & ut.smin.notna()].sort_values(["bed", "smin"])
        if pd.isna(ask) or u.empty:
            row["status"] = "no asking price or unit sizes"; rows.append(row); continue
        if pd.notna(row["sold_share"]) and row["sold_share"] >= 0.98:
            row["status"] = "sold out (98%+): left out"; rows.append(row); continue
        bed, size_sqft = int(u.iloc[0].bed), float(u.iloc[0].smin)
        rooms = ROOMS.get(bed, f"{bed} B/R")
        own = recent(tx[(tx.pn == pn) & (tx.rooms_en == rooms)], 365)
        d = tx[(tx.dev == dev.get(pn)) & (tx.area_name_en == area_dld) & (tx.rooms_en == rooms) & (tx.reg_type_en == "Off-Plan Properties")]
        ar = tx[(tx.area_name_en == area_dld) & (tx.rooms_en == rooms) & (tx.reg_type_en == "Off-Plan Properties")]
        for lvl, comps, nmin in [("same project", own, 3), ("same developer", recent(d, 365), 5), ("same area", recent(ar, 182), 10)]:
            if len(comps) >= nmin:
                fair_ppsm = comps.ppsm.median(); break
        else:
            row["status"] = "no comparables"; rows.append(row); continue
        fair = fair_ppsm * size_sqft / SQFT
        row.update(unit_type=rooms, unit_sqft=size_sqft, asking_aed_sqft=round(ask / size_sqft), fair_aed_sqft=round(fair_ppsm / SQFT),
                   fair_from_aed=round(fair, -3), comparables=lvl, n_comps=len(comps),
                   pack_2026_median_aed_sqft=pd.to_numeric(r["2026 median off-plan AED per sqft"], errors="coerce"),
                   fair_value_gap_pct=round(100 * (fair - ask) / fair, 1), status="ok")
        rows.append(row)
G = pd.DataFrame(rows)
# beta guard rails: only the developer's own recent prices are trusted as fair value, and the list price per sq ft must sit
# within half to double of it (larger gaps mean the "from" price and the smallest size do not describe the same unit)
ratio = G.asking_aed_sqft / G.fair_aed_sqft
G.loc[(G.status == "ok") & (G.comparables != "same project"), "status"] = "check data: no recent sales in the project itself"
G.loc[(G.status == "ok") & ((ratio < 0.5) | (ratio > 2)), "status"] = "check data: list price and unit size do not match"
G.to_csv(f"{B}/out/alpha_fair_value_gap_offplan.csv", index=False)
ok = G[G.status == "ok"]
print(G.status.value_counts().to_dict())
print("gap % median", ok.fair_value_gap_pct.median(), "| quartiles", ok.fair_value_gap_pct.quantile([.25, .75]).round(1).tolist())
print(ok.comparables.value_counts().to_dict())
print("asking psf vs pack 2026 median psf (median ratio)", round((ok.asking_aed_sqft / ok.pack_2026_median_aed_sqft).median(), 2))
print(ok.sort_values("fair_value_gap_pct")[["area", "project", "unit_type", "asking_from_aed", "fair_from_aed", "asking_aed_sqft", "fair_aed_sqft", "fair_value_gap_pct", "comparables"]].to_string())

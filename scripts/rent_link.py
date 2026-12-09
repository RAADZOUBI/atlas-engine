"""Attach DLD rent contracts (Ejari) for Business Bay and Al Khairan First to GPS.
Ejari rows carry the DLD project number but no building name, so the link is per project:
Business Bay through the v3 project links; Creek Island through the key table's DLD project numbers.
Usage: python3 -I rent_link.py <atlas_gps_dir>"""
import sys, json
import pandas as pd
B = sys.argv[1]
r = pd.read_csv(f"{B}/data/rent/rent_bb_akf.csv", dtype=str, low_memory=False).fillna("")
r = r[r.area_name_en.isin(["Business Bay", "Al Khairan First"])].drop_duplicates("contract_id")
r["pn"] = pd.to_numeric(r.project_number, errors="coerce")
r["amount"] = pd.to_numeric(r.annual_amount, errors="coerce")

L = pd.read_csv(f"{B}/out/v3_bb_gps_dld_links.csv").sort_values("confidence", ascending=False).drop_duplicates("project_number")
L = L.set_index(L.project_number.astype(int))
K = pd.read_csv(f"{B}/out/creek/creek-island-engine-keys.csv", dtype=str).fillna("")
K = K[K.dld_project_no != ""]
creek = K.groupby(K.dld_project_no.astype(int)).agg(keys=("engine_building_key", lambda s: " ".join(s)),
                                                    n=("engine_building_key", "size"))

S = pd.read_csv(f"{B}/out/bb_sales_building_links.csv", dtype={"outline": str})
S = S[(S.gps_level == "building") & S.outline.notna() & S.pn.notna()]
sales_outlines = S.groupby(S.pn.astype(int)).outline.agg(lambda x: sorted(set(x)))   # outlines the project's own sales point to

def link(row):
    pn = row.pn
    if pd.isna(pn):
        return "none", ""
    pn = int(pn)
    if row.area_name_en == "Al Khairan First":
        if pn in creek.index:
            c = creek.loc[pn]
            return ("building" if c.n == 1 else "project buildings (Creek Island)"), c["keys"]
        return "off island", ""
    if pn in L.index and L.loc[pn].gps_level == "building":
        return "building", str(L.loc[pn].footprint_id)
    if pn in sales_outlines.index:      # located through its sales' building names
        o = sales_outlines.loc[pn]
        return ("building" if len(o) == 1 else "project buildings (from sales)"), " ".join(o)
    if pn in L.index and L.loc[pn].gps_level == "project pin only":
        return "project pin only", ""
    return "none", ""

proj = r.drop_duplicates(["area_name_en", "pn"])[["area_name_en", "pn"]].copy()
proj[["gps_level", "keys"]] = proj.apply(lambda x: pd.Series(link(x)), axis=1)
r = r.merge(proj, on=["area_name_en", "pn"], how="left")
out = {}
for a, g in r.groupby("area_name_en"):
    out[a] = {"contracts": len(g), "dates": [g.contract_start_date.min(), g.contract_start_date.max()],
              "by_gps_level_pct": (100 * g.gps_level.value_counts(normalize=True)).round(1).to_dict()}
top = r[(r.area_name_en == "Business Bay") & (r.gps_level == "none")]
out["bb_unlinked_top_projects"] = top.groupby("project_name_en").size().sort_values(ascending=False).head(10).to_dict()
r.to_csv(f"{B}/out/rent_bb_creek_linked.csv", index=False)
json.dump(out, open(f"{B}/out/rent_summary.json", "w"), indent=2)
print(json.dumps(out, indent=2))

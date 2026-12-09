"""Attach DLD building numbers (buildings registry) and DLD sales (by building name) to Creek Island model buildings.
Usage: python3 -I creek_dld_buildings.py <atlas_gps_dir>"""
import sys, json
import pandas as pd

B = sys.argv[1]
K = pd.read_csv(f"{B}/out/creek/creek_island_keys.csv", dtype=str).fillna("")
reg = pd.read_csv(f"{B}/data/dld_raw/buildings_bb_creek.csv", dtype=str).fillna("")
reg = reg[reg.area_name_en == "Al Khairan First"]
sys.path.insert(0, f"{B}/scripts"); from dld_tx import load_tx
tx = load_tx(B, ("Al Khairan First",))
area_id = tx.area_id.mode()[0]

# model building -> (DLD land, DLD building no., DLD sales building name, confidence, note)
M = {
    "CE-T1": ("117", "1", "CREEK EDGE Tower 1", "high", "43 floors in DLD, the taller tower"),
    "CE-T2": ("117", "2", "CREEK EDGE Tower 2", "high", "23 floors in DLD"),
    "CC-T1": ("145", "1", "Creek Crescent", "high", "only building on the plot"),
    "AHP-T1": ("116", "2", "ADDRESS HARBOUR POINT TOWER 2", "high", "north, taller tower = DLD building 2: 70 floors and the larger floor area (137,006 m2). DLD's record for Tower 1 (58 floors, 596 parking, 223 hotel rooms) fits the south tower; CTBUH also lists Tower 2 as the taller"),
    "AHP-T2": ("116", "1", "ADDRESS HARBOUR POINT TOWER 1", "high", "south, shorter tower = DLD building 1: 58 floors, 122,020 m2 and the hotel's 223 rooms"),
    "AHP-PN": ("116", "", "", "", "not a separate DLD building"),
    "AHP-PW": ("116", "", "", "", "not a separate DLD building"),
    "CR-T1": ("131", "1", "Creek Rise Tower 1", "high", "42 floors in DLD"),
    "CR-T2": ("131", "2", "Creek Rise Tower 2", "high", "33 floors in DLD"),
    "CR-POD": ("131", "3", "Creek Rise Podium", "high", "7 floors, offices and shops"),
    "IP1-T": ("144", "1", "Island Park I", "high", "DLD registers one building; the model splits it into block and podium"),
    "IP1-POD": ("144", "1", "", "medium", "part of DLD building 1"),
    "HG-T1": ("128", "1", "Harbour Gate Tower 1", "high", "41 floors in DLD"),
    "HG-T2": ("128", "2", "Harbour Gate Tower 2", "high", "35 floors in DLD"),
    "HG-POD": ("128", "3", "Harbour Gate Podium", "high", "5 floors"),
    "IP2": ("141", "1", "Island Park II", "high", "only building on the plot"),
    "TG-T": ("140", "1", "The Grand", "high", "DLD registers one building (65 floors, 15 shops) for tower and podium"),
    "TG-POD": ("140", "1", "", "medium", "part of DLD building 1"),
    "CH-T1": ("119", "1", "CREEK HORIZON TOWER 1", "high", "43 floors in DLD and in the model"),
    "CH-T2": ("119", "2", "CREEK HORIZON TOWER 2", "high", "40 floors in DLD and in the model"),
    "CH-POD": ("119", "3", "CREEK HORIZON PODIUM", "high", "8 floors, shops"),
    "HV-T1": ("106", "1", "Harbour Views T1", "medium", "both towers have 49 floors in DLD; number follows the tower name"),
    "HV-T2": ("106", "2", "Harbour Views T2", "medium", "both towers have 49 floors in DLD; number follows the tower name"),
    "HV-POD": ("106", "3", "Harbour Views Podium", "high", "8 floors, shops"),
    "CS18-A": ("115", "1", "Creekside 18 A", "medium", "both towers have 43 floors in DLD; number follows the tower letter"),
    "CS18-B": ("115", "2", "Creekside 18 B", "medium", "both towers have 43 floors in DLD; number follows the tower letter"),
    "CS18-POD": ("115", "3", "Creekside 18 Podium", "high", "3 floors, shops"),
    "IB17": ("143", "1", "17 ICON BAY", "high", "46 floors in DLD"),
    "CG-T1": ("129", "2", "Creek Gate Tower 2", "medium", "north, shorter tower = DLD building 2: 30 floors (model 30) and the smaller floor area (57,836 m2). DLD's own name for this building is Tower 2, though CTBUH and listings call the north tower Tower 1"),
    "CG-T2": ("129", "1", "Creek Gate Tower 1", "medium", "south, taller tower = DLD building 1: 37 floors (model 36) and the larger floor area (69,571 m2). DLD's own name for this building is Tower 1, though CTBUH and listings call it Tower 2"),
    "MISC-2": ("143", "2", "The Bay", "medium", "7 floors in DLD; the only unnamed building beside the 17 Icon Bay tower, and listings name it The Bay"),
    "PRN": ("137", "1", "Palace Residences - North", "high", "only building on the plot"),
    "PAL-T": ("138", "1", "Palace Residences", "high", "DLD registers the twin towers as one building (49 floors)"),
    "PAL-HOTEL": ("138", "2", "", "low", "DLD building 2 has 15 floors and 4 shops; it may be the hotel block (model: 12 floors) or the podium"),
    "PAL-POD": ("138", "", "", "", "not matched: see PAL-HOTEL"),
    "CP": ("139", "1", "Creek Palace", "high", "only building on the plot"),
    "DCRN-T1": ("113/114", "1", "THE DUBAI CREEK RESIDENCES - NORTH TOWER 1", "high", "building numbers are the same on both plots; the North/South plot is not in the data"),
    "DCRN-T2": ("113/114", "2", "THE DUBAI CREEK RESIDENCES - NORTH TOWER 2", "high", "building numbers are the same on both plots; the North/South plot is not in the data"),
    "DCRN-T3": ("113/114", "3", "THE DUBAI CREEK RESIDENCES - NORTH TOWER 3", "high", "building numbers are the same on both plots; the North/South plot is not in the data"),
    "DCRN-POD": ("113/114", "4", "THE DUBAI CREEK RESIDENCES - NORTH PODIUM", "high", "building numbers are the same on both plots; the North/South plot is not in the data"),
    "DCRS-T1": ("113/114", "1", "THE DUBAI CREEK RESIDENCES - SOUTH TOWER 1", "high", "building numbers are the same on both plots; the North/South plot is not in the data"),
    "DCRS-T2": ("113/114", "2", "THE DUBAI CREEK RESIDENCES - SOUTH TOWER 2", "high", "building numbers are the same on both plots; the North/South plot is not in the data"),
    "DCRS-T3": ("113/114", "3", "THE DUBAI CREEK RESIDENCES - SOUTH TOWER 3", "high", "building numbers are the same on both plots; the North/South plot is not in the data"),
    "DCRS-POD": ("113/114", "4", "THE DUBAI CREEK RESIDENCES - SOUTH PODIUM", "high", "building numbers are the same on both plots; the North/South plot is not in the data"),
    "COVE-B1": ("132", "", "THE COVE Building 1", "", "plot 132 has 13 DLD buildings for The Cove and The Cove II; the registry has no names, so numbers are not matched"),
    "COVE-B2": ("132", "", "THE COVE Building 2", "", "plot 132 has 13 DLD buildings for The Cove and The Cove II; the registry has no names, so numbers are not matched"),
    "COVE-B3": ("132", "", "THE COVE Building 3", "", "plot 132 has 13 DLD buildings for The Cove and The Cove II; the registry has no names, so numbers are not matched"),
    "CW1-T": ("142", "", "Creek Waters", "", "not in the DLD buildings registry yet (under construction)"),
    "CW1-POD": ("142", "", "", "", "not in the DLD buildings registry yet (under construction)"),
    "CW2-T": ("147", "", "Creek Waters 2", "", "not in the DLD buildings registry yet (under construction)"),
    "CW2-POD": ("147", "", "", "", "not in the DLD buildings registry yet (under construction)"),
}
for n in (4, 5, 6, 7, 8, 9, 10, 11):
    M[f"COVE2-B{n}"] = ("132", "", f"The Cove II Building {n}", "", "plot 132 has 13 DLD buildings for The Cove and The Cove II; the registry has no names, so numbers are not matched")

# check every DLD building number claimed exists in the registry
for m, (land, bn, *_ ) in M.items():
    if bn and land != "113/114":
        assert ((reg.land_number == land) & (reg.building_number == bn)).any(), (m, land, bn)

sales = tx[tx.trans_group_en == "Sales"]
cnt = sales.groupby("building_name_en").size()
rows = []
for _, r in K.iterrows():
    land, bn, sname, conf, note = M.get(r.model_id, ("", "", "", "", ""))
    rr = reg[(reg.land_number == (land if land != "113/114" else "113")) & (reg.building_number == bn)] if bn else pd.DataFrame()
    first = rr.iloc[0] if len(rr) else None
    rows.append(dict(model_id=r.model_id,
                     dld_area_id=area_id if land else "",
                     dld_building_no=bn, dld_building_floors=(first.floors if first is not None else ""),
                     dld_parcel_id=("4158713 / 4158715" if land == "113/114" else (str(int(float(first.parcel_id))) if first is not None and first.parcel_id else "")),
                     dld_building_match=conf, dld_building_note=note,
                     dld_sales_building_name=sname, dld_sales_2006_jul2026=int(cnt.get(sname, 0)) if sname else ""))
X = pd.DataFrame(rows)
# names in DLD sales on island projects that no model building carries
isl = {"1597", "1663", "1710", "1772", "1813", "1818", "1826", "1850", "1870", "1895", "1896", "1921", "1983", "2083", "2128", "2188", "2191", "2450", "2562", "2614", "2634"}
pn = pd.to_numeric(sales.project_number, errors="coerce").fillna(0).astype(int).astype(str)
names = sales[pn.isin(isl)].groupby("building_name_en").size()
unused = {k: int(v) for k, v in names.items() if k not in set(X.dld_sales_building_name)}
X.to_csv(f"{B}/out/creek/creek_dld_buildings.csv", index=False)
json.dump({"area_id": area_id, "sales_rows_island_projects": int(names.sum()), "sales_on_model_buildings": int(X.dld_sales_2006_jul2026.replace("", 0).astype(int).sum()),
           "names_without_model_building": unused}, open(f"{B}/out/creek/creek_dld_buildings_check.json", "w"), indent=2)
print(open(f"{B}/out/creek/creek_dld_buildings_check.json").read())
print(X[X.dld_building_no != ""].shape[0], "buildings with a DLD building no.")

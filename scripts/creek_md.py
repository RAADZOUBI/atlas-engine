"""Write Creek Island key table v2 (markdown) + engine key CSV from creek_keys.py outputs.
Usage: python3 -I creek_md.py <creek_data_dir> <out_dir>"""
import sys, re, json
import pandas as pd

D, OUT = sys.argv[1], sys.argv[2]
K = pd.read_csv(f"{OUT}/creek_island_keys.csv", dtype=str).fillna("")
CC = pd.read_csv(f"{OUT}/creek_island_dld_building_counts.csv", dtype=str).fillna("")
M = pd.read_csv(f"{OUT}/creek_missing_offplan.csv", dtype=str).fillna("")
v1 = open(f"{D}/key_table_v1.md").read()

def i(s):  # "2083.0" -> "2083"
    return re.sub(r"\.0$", "", s)

for c in ["dld_project_no", "dld_plot_no"]:
    K[c] = K[c].map(i)
# v3 changes from the 3D map chat (claude/creek-island-3d-map-v3.md), merged 5 Dec 2026
V3 = {
    "MISC-2": dict(group="project", name="The Bay (17 Icon Bay)", project="17 Icon Bay", kind="podium", floors="7", height_m="24",
                   dld_project_no="1921", dld_plot_no="143", match="listing name + only unnamed building beside the tower (3D map v3)",
                   match_confidence="medium", status="Completed", model_confidence="medium"),
    "AHP-T1": dict(name="Address Harbour Point Tower 2", floors="69", height_m="284"),
    "AHP-T2": dict(name="Address Harbour Point Tower 1", floors="57", height_m="239"),
    "CG-T1": dict(height_m="136"), "CG-T2": dict(height_m="150"),
    "DCRN-T1": dict(height_m="136"), "DCRS-T1": dict(height_m="136"),
    "TG-T": dict(floors="63", height_m="256"),
}
for m, ch in V3.items():
    for c, v in ch.items():
        K.loc[K.model_id == m, c] = v
for c in ["dld_project_no", "dld_plot_no"]:
    M[c] = M[c].map(i)
X = pd.read_csv(f"{OUT}/creek_dld_buildings.csv", dtype=str).fillna("")
K = K.drop(columns=["dld_building"]).merge(X, on="model_id", how="left").fillna("")
XC = json.load(open(f"{OUT}/creek_dld_buildings_check.json"))
n_bno = int((K.dld_building_no != "").sum())
n_sales_on = XC["sales_on_model_buildings"]; n_sales_all = XC["sales_rows_island_projects"]
_tw = XC["names_without_model_building"].get("The Cove II Townhouses", 0); _other = n_sales_all - n_sales_on - _tw
_rest = f"{_tw} are The Cove II townhouses, which sit inside the waterfront buildings" + (f", and {_other} {'carries' if _other == 1 else 'carry'} no building name" if _other else "")

V1 = {}
for line in v1.splitlines():
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) == 12 and re.match(r"^[A-Z0-9][A-Z0-9-]*$", c[0]) and c[0] != "Model ID":
        V1[c[0]] = dict(lat=c[7], lon=c[8])
    elif len(c) == 6 and re.match(r"^[A-Z0-9][A-Z0-9-]*$", c[0]) and c[0] != "Model ID":
        V1[c[0]] = dict(lat=c[4], lon=c[5])

def section(title):
    m = re.search(rf"## {re.escape(title)}\n(.*?)(?=\n## |\Z)", v1, re.S)
    return m.group(1).strip()

model_frame = section("Model frame")
v1_cautions = section("Join cautions")
v1_sources = section("Sources and terms")

P = K[K.group == "project"]; O = K[K.group == "other"]
_o = list(P.model_id); _o.remove("MISC-2"); _o.insert(_o.index("IB17") + 1, "MISC-2")   # The Bay sits with 17 Icon Bay
P = P.set_index("model_id").loc[_o].reset_index()
import math
chk = json.load(open(f"{OUT}/creek_keys_check.json"))
def _pt(m):
    r = K[K.model_id == m].iloc[0]; return float(r.key_point_lon), float(r.key_point_lat)
(a1, b1), (a2, b2) = _pt("TG-POD"), _pt("TG-T")
tg = round(math.hypot((a1 - a2) * 100720.09, (b1 - b2) * 110775.94))
n_stack = int((K.key_point_basis == "outline minus overlapping buildings").sum())
gap = round(chk["anchor_min_gap_m"], 1)
n_proj_matched = P[P.dld_project_no != ""].project.nunique()

lines = []
w = lines.append
w("# Creek Island — building key table (3D map)\n")
w("Draft v3 · 5 Dec 2026 · v1 from the Creek Island 3D model; engine keys and DLD project, plot and building numbers and sales added by the Atlas Engine; 3D map v3 changes merged (`claude/creek-island-3d-map-v3.md`)\n")
w("**Purpose.** Every building in the Creek Island 3D map, listed so the Atlas Engine can attach its keys. The 3D map does not make its own keys; it reads the engine's. `Model ID` is only the map's local handle for each 3D building.\n")
w("**Outlines.** `claude/creek-island-buildings.geojson` holds the same 79 buildings with GPS outlines. The engine checked them against its own copy: all 79 match (centroids within 0.5 m), so v2 changes no outline. The keys, key points and DLD numbers for every Model ID are also in `claude/creek-island-engine-keys.csv`.\n")
w(f"**Engine reply.** All 79 buildings have an engine building key. {len(P[P.dld_project_no != ''])} of the {len(P)} project buildings have a DLD project number, covering all {n_proj_matched} residential projects; the 2 hotels have none. Each of those 22 projects has its DLD plot number. {n_bno} buildings have their DLD building number from the DLD buildings registry. DLD sales name the building they happened in, so {n_sales_on:,} of the {n_sales_all:,} sales on the island's projects (2006 to July 2026) are attached to a single model building; {_rest}.\n")
w(f"**Counts.** 79 = {len(P)} project buildings in 24 projects (22 residential + 2 hotels: Vida Creek Harbour, Palace Dubai Creek Harbour) + {len(O)} other structures. The 22 residential projects match the engine's island peer list.\n")
w("**v3 changes.** MISC-2 is The Bay, 17 Icon Bay's 7-floor block (DLD building 2); its model ID and key are unchanged. 8 floor counts and heights follow the 3D model of 4 Dec. Address Harbour Point and Creek Gate now carry each other's DLD building numbers (see Join cautions).\n")

w("## Engine building key\n")
w("- **Format:** `ATL-B-` + the geohash of the building's key point. Geohash 9 is a cell of about 4.8 × 4.3 m here, for example `ATL-B-thrr7kg5w` (The Grand).")
w("- **Key point:** the point deepest inside the building outline, not the centre. An L-shaped or hollow building's centre can fall outside it; this point never does.")
w(f"- **Stacked buildings:** where a taller building stands on part of an outline (a tower on its podium), the key point is taken from the uncovered part of the lower building's outline, if at least 20 m² is left. The tower keeps its own outline. The Grand's podium point now sits {tg} m from the tower's, where the centres were 4.5 m apart. This applied to {n_stack} buildings.")
w(f"- **Two buildings in one cell:** both take a 10-character geohash (cells about 1.2 × 0.5 m). If they still share a cell, both keep it with a suffix `-1`, `-2` in order of height (lowest first), then footprint area (largest first). No Creek Island building needed this: the closest two key points are {gap} m apart.")
w("- **Fixed once given:** a key is assigned once and never recomputed, even if the outline is redrawn later. A new building whose cell is already taken follows the two-buildings rule; existing keys never change.")
w("- **Plots:** DLD plot numbers repeat between areas (Business Bay also has a plot 144 and a plot 147), so a plot is identified by DLD area id + plot number. Creek Island is area 447 (Al Khairan First).")
w("- **Plots and pins:** a project with no building yet gets a pin key `ATL-P-` + geohash 9 of its pin, until its building outline exists.")
w("- **Floor keys (planned):** building key + `-F` + the physical level, counted from ground level = `000` (every level above ground, podium and mezzanine levels included; basements `B01`, `B02`), for example `ATL-B-thrr7kg5w-F012`. Each floor key also stores the floor label used in DLD and developer unit numbers (unit 1203 is on label 12), which may skip 13 or name podium levels P1–P4. DLD's floor counts are not used for numbering: they match the model's physical floors on only 3 of 28 island towers, run 1–5 higher on 17 (podium and parking levels counted) and 2–7 lower on 8 (Dubai Creek Residences, Harbour Views). Labels are tied to levels once unit data arrives (DLD API, Makani or floor plans); until then floor keys exist only for physical levels.\n")

w("## Join cautions\n")
w(v1_cautions.replace("- DLD project no. is filled only where the model already had it (5 projects). Blank = not matched yet.",
                      "- DLD project no. is now filled for all 22 residential projects. The v1 numbers (5 projects) all agree."))
w("- Dubai Creek Residences North and South are one DLD project (1597) with two plots, 113 and 114. The data does not say which plot is North and which is South, so both rows show `113, 114`.")
w("- The two hotels are not DLD projects. Palace Dubai Creek Harbour's plot (138) is assumed from its shared outline with the Palace Residences podium. Vida Creek Harbour's plot is unknown; it is not the DLD project *Creek Beach - Vida Residences* (2174), which is on Creek Beach.")
w("- DLD building numbers follow the registry's floor counts and the tower names in DLD sales. Harbour Views T1/T2 and Creekside 18 A/B have identical floor counts in DLD, so their numbers follow the tower name (medium).")
w("- DLD's open data has no unit or floor numbers, so the Address Harbour Point and Creek Gate checks below rest on DLD's floor counts and floor areas, DLD's own building records as shown on listings, CTBUH and the model's measured heights.")
w("- **Address Harbour Point (swapped, high):** DLD's record named Tower 1 (58 floors, 596 parking spaces, the hotel's 223 rooms) is DLD building 1, the shorter tower. The north tower is the taller one in the imagery, in CTBUH (Tower 2, 266 m, 66 floors) and on Google's Tower 2 pin. So AHP-T1 (north) takes DLD building 2 and the Tower 2 sales, and AHP-T2 (south) takes building 1 and the Tower 1 sales. The model's names were the wrong way round; the Name column now follows DLD and CTBUH, and the model IDs are unchanged.")
w("- **Address Harbour Point heights:** the model's 284 m and 239 m (4 Dec) are higher than CTBUH's 266 m (66 floors) and 226 m (55 floors).")
w("- **Creek Gate (swapped, medium):** DLD's record named Tower 1 has 37 floors and 69,571 m² of floor area; Tower 2 has 30 floors and 57,836 m². These fit the south tower (CG-T2, 36 floors) and the north tower (CG-T1, 30 floors), so the building numbers and DLD sales names swap. CTBUH and listings call the south tower Tower 2, so DLD's names and the marketing names disagree here; the Name column keeps the marketing names.")
w("- **The Bay (MISC-2, medium):** DLD building 2 of 17 Icon Bay (plot 143), 7 floors, 54 sales. Matched by listings that name the block and by its position, the only unnamed building beside the tower.")
w("- Palace Residences: DLD registers the twin towers as one building (49 floors). Its building 2 has 15 floors and 4 shops; it may be the Palace hotel block, which would put the hotel on plot 138 as assumed.")
w("- The Cove and The Cove II share plot 132, which has 13 DLD buildings. The registry carries no building names, so those 13 numbers are not matched to the 11 model buildings yet.")
w("- Creek Waters 1 and 2 are not in the DLD buildings registry yet (under construction).")
w("- Two outlines cross the island edge by about 75 m² each (CW1-POD, CW2-POD). The island's north-east canal edge is a straight line between mapped points (OSM does not map that edge), so this is the island outline's error, not the buildings'.\n")

w("## Model frame\n")
w(model_frame + "\n")

w(f"## Project buildings ({len(P)})\n")
w("| Model ID | Name | Project | Kind | Floors | Height (m) | OSM way | Lat | Lon | Engine building key | DLD project no. | DLD plot no. | DLD building no. | DLD sales (2006–Jul 2026) | Match | Match confidence | Status | Confidence |")
w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for _, r in P.iterrows():
    v = V1[r.model_id]
    w(f"| {r.model_id} | {r['name']} | {r.project} | {r.kind} | {r.floors} | {r.height_m} | {r.osm_way} | {v['lat']} | {v['lon']} | `{r.engine_building_key}` | {r.dld_project_no} | {r.dld_plot_no} | {r.dld_building_no or '—'} | {r.dld_sales_2006_jul2026 or '—'} | {r.match} | {r.match_confidence} | {r.status} | {r.model_confidence} |")
w("")
w(f"## Other structures ({len(O)})\n")
w("| Model ID | Name | Kind | OSM way | Lat | Lon | Engine building key |")
w("|---|---|---|---|---|---|---|")
for _, r in O.iterrows():
    v = V1[r.model_id]
    w(f"| {r.model_id} | {r['name']} | {r.kind} | {r.osm_way} | {v['lat']} | {v['lon']} | `{r.engine_building_key}` |")
w("")

w("## DLD building counts vs the model\n")
w("DLD's building count per project, against the model. Podiums are often not counted as separate buildings by DLD, so the column that matters is the model's non-podium count.\n")
w("| DLD project no. | DLD name | DLD buildings | Model buildings | Model non-podium | Check |")
w("|---|---|---|---|---|---|")
notes = {"1813": "DLD building 3 is a 1-floor retail block (8 shops) that the model does not have", "1921": "matches (DLD building 2 is The Bay, MISC-2)",
         "2128": "DLD registers the twin towers as one building; its building 2 is a 15-floor block with shops (possibly the hotel)", "2450": "plot 132 holds 13 DLD buildings for The Cove and The Cove II together; the model has 11",
         "1826": "DLD lists 0 buildings for The Cove (a gap in DLD's data)", "1870": "DLD counts the 2 towers; the model adds 2 low-rise blocks"}
for _, r in CC.iterrows():
    pn = i(r.dld_project_no)
    mine = K[K.dld_project_no == pn]
    r = r.copy(); r["model_buildings"] = str(len(mine)); r["model_non_podium"] = str(int((mine.kind != "podium").sum()))
    ok = "matches" if r.dld_buildings and int(float(r.dld_buildings)) == int(r.model_non_podium) else ""
    w(f"| {pn} | {r.dld_name} | {i(r.dld_buildings)} | {r.model_buildings} | {r.model_non_podium} | {notes.get(pn, ok or 'model adds a podium')} |")
w("")

w("## Off-plan projects in Al Khairan First not in the model (15)\n")
w("Every DLD project in the registered area Al Khairan First (Dubai Creek Harbour) that is under 100% construction and not in the model. **None is on the island**; the nearest pins are 119–153 m off its edge, across the north-east canal or the southern lagoon. Pins are catalogue locations (precision varies). *On island* tests the pin against the island outline in `claude/creek-island-outline.geojson`.\n")
w("| DLD project no. | Project | Construction % | Filed handover | DLD plot no. | Pin lat | Pin lon | Pin key | On island | Pin to island edge (m) |")
w("|---|---|---|---|---|---|---|---|---|---|")
for _, r in M.iterrows():
    edge = r.pin_to_island_edge_m.replace("-", "−") + " (outside)" if r.pin_to_island_edge_m.startswith("-") else r.pin_to_island_edge_m
    key = f"`{r.pin_key}`" if r.pin_key else ""
    w(f"| {r.dld_project_no} | {r.project} | {float(r.completion_pct):.2f} | {r.filed_handover} | {r.dld_plot_no} | {r.pin_lat} | {r.pin_lon} | {key} | {r.on_island} | {edge} |")
w("")
w("Address Residences (3229) has no pin in the area pack. Emaar places it in a district *near* Creek Island, and listings put it in The Lagoons, so it is marked off the island from those sources.\n")

w("## Sources and terms\n")
w(v1_sources)
w("- DLD project numbers, plot numbers, construction % and handover dates: DLD registration list in the Al Khairan First area pack (Atlas Drive, snapshot 5 Dec 2026). Building counts: DLD projects open data (July 2026 export). DLD building numbers, floors and parcel ids: DLD buildings registry (8 July 2026 export). Sales: DLD transactions, sales only (mortgages and gifts excluded): the 26 May 2026 export, complete to 20 May 2026, plus the 8 July 2026 export's first file (about half its rows) for 21 May to 7 July. Counts in v2 of this table came from the July file alone and were about half the true numbers.")
w("- Island outline: © OpenStreetMap contributors (ODbL): coastline way 694271219 and water way 1453572761, retrieved 5 Dec 2026, plus a straight north-east canal edge.")
w("- Lat/Lon stay the outline centroid (for joins); the engine key comes from the key point, which is in `claude/creek-island-engine-keys.csv`.")
w("- Address Residences location: emaar.com project page (\"nestled in a special district near Creek Island\").")
open(f"{OUT}/creek-island-key-table.md", "w").write("\n".join(lines) + "\n")

# machine-readable reply, one row per Model ID
cols = ["model_id", "engine_building_key", "key_rule", "key_point_lat", "key_point_lon", "key_point_basis", "key_point_to_edge_m",
        "dld_area_id", "dld_project_no", "dld_plot_no", "dld_building_no", "dld_parcel_id", "dld_building_floors", "dld_building_match",
        "dld_building_note", "dld_sales_building_name", "dld_sales_2006_jul2026", "match", "match_confidence", "plot_note"]
K[cols].to_csv(f"{OUT}/creek-island-engine-keys.csv", index=False)
print(len(lines), "lines")

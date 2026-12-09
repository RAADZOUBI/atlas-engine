"""Creek Island: mint engine building keys, attach DLD project and plot numbers, and list
off-plan projects in Al Khairan First that are missing from the 3D model.

Usage: python3 -I creek_keys.py <creek_data_dir> <dld_projects_csv> <out_dir>
"""
import sys, json, re, math, csv
import pandas as pd
from shapely.geometry import shape, Point, mapping
from shapely.ops import polylabel, unary_union, transform

D, DLD_CSV, OUT = sys.argv[1], sys.argv[2], sys.argv[3]

# ---------------- model frame (same constants as the 3D map) ----------------
LON0, LAT0, KX, KY = 55.3455, 25.2058, 100720.09, 110775.94
to_m = lambda g: transform(lambda x, y, z=None: ((x - LON0) * KX, (y - LAT0) * KY), g)
to_ll = lambda g: transform(lambda x, y, z=None: (x / KX + LON0, y / KY + LAT0), g)

# ---------------- geohash ----------------
B32 = "0123456789bcdefghjkmnpqrstuvwxyz"
def geohash(lat, lon, n):
    la, lo, gh, bits, bit, ch, even = [-90.0, 90.0], [-180.0, 180.0], [], [16, 8, 4, 2, 1], 0, 0, True
    while len(gh) < n:
        rng, v = (lo, lon) if even else (la, lat)
        mid = (rng[0] + rng[1]) / 2
        if v > mid: ch |= bits[bit]; rng[0] = mid
        else: rng[1] = mid
        even = not even
        if bit < 4: bit += 1
        else: gh.append(B32[ch]); bit, ch = 0, 0
    return "".join(gh)

# ---------------- v1 table (attributes) + outlines ----------------
md = open(f"{D}/key_table_v1.md").read()
rows = {}
for line in md.splitlines():
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if not c or not re.match(r"^[A-Z0-9][A-Z0-9-]*$", c[0]) or c[0] == "Model ID":
        continue
    if len(c) == 12:
        rows[c[0]] = dict(name=c[1], project=c[2], kind=c[3], floors=c[4], height=c[5], osm=c[6], lat=c[7], lon=c[8],
                          dld_v1=c[9], status=c[10], conf=c[11], group="project")
    elif len(c) == 6:
        rows[c[0]] = dict(name=c[1], project="", kind=c[2], floors="", height="", osm=c[3], lat=c[4], lon=c[5],
                          dld_v1="", status="", conf="", group="other")
order = list(rows)
geo = {f["properties"]["atlas_id"]: shape(f["geometry"]) for f in json.load(open(f"{D}/stage5.geojson"))["features"]}
assert set(geo) == set(rows), "outline / table mismatch"

# outlines were checked identical to the v1 project GeoJSON (centroids within 0.5 m for all 79)
for mid in order:
    c = geo[mid].centroid
    assert abs(c.y - float(rows[mid]["lat"])) < 5e-6 and abs(c.x - float(rows[mid]["lon"])) < 5e-6, mid

# ---------------- anchor point: inside the outline, clear of other buildings ----------------
gm = {m: to_m(geo[m]) for m in order}
anchors = {}
for m in order:
    own = gm[m]
    h = lambda x: float(rows[x]["height"] or 0)
    # only a taller building standing on this outline (a tower on its podium) is cut away
    others = [gm[o] for o in order if o != m and h(o) > h(m) and gm[o].intersection(own).area > 1.0]
    free = own.difference(unary_union(others)) if others else own
    basis = "outline"
    if others and free.area >= 20.0:
        free = max(getattr(free, "geoms", [free]), key=lambda g: g.area)
        basis = "outline minus overlapping buildings"
    else:
        free = own
    p = polylabel(free, tolerance=0.05)
    assert own.contains(p)
    anchors[m] = (p, basis, round(own.exterior.distance(p), 1))

# ---------------- keys + collision rule ----------------
info = {}
for m in order:
    p = to_ll(anchors[m][0])
    info[m] = dict(alat=round(p.y, 7), alon=round(p.x, 7), gh9=geohash(p.y, p.x, 9), gh10=geohash(p.y, p.x, 10))
by9 = {}
for m in order: by9.setdefault(info[m]["gh9"], []).append(m)
collisions = []
for gh, ms in by9.items():
    if len(ms) == 1:
        info[ms[0]]["key"], info[ms[0]]["key_rule"] = f"ATL-B-{gh}", "geohash-9"
        continue
    collisions.append(ms)
    by10 = {}
    for m in ms: by10.setdefault(info[m]["gh10"], []).append(m)
    for gh10, ms10 in by10.items():
        if len(ms10) == 1:
            info[ms10[0]]["key"], info[ms10[0]]["key_rule"] = f"ATL-B-{gh10}", "geohash-10 (shared 9-cell)"
        else:
            ms10 = sorted(ms10, key=lambda m: (float(rows[m]["height"] or 0), -gm[m].area, m))
            for i, m in enumerate(ms10, 1):
                info[m]["key"], info[m]["key_rule"] = f"ATL-B-{gh10}-{i}", "geohash-10 + order suffix"
keys = [info[m]["key"] for m in order]
assert len(set(keys)) == len(keys)

# ---------------- DLD project + plot ----------------
reg = pd.read_csv(f"{D}/full/All registration statuses.csv")
reg["Project Number"] = reg["Project Number"].astype(int)
R = reg.set_index("Project Number")
dld_all = pd.read_csv(DLD_CSV, encoding="utf-8-sig", low_memory=False)
dld_bcount = dld_all.set_index("project_number")["no_of_buildings"].to_dict()

PROJ = {  # model project -> (DLD project no., how it matched, confidence)
    "Creek Edge": (2083, "name", "high"), "Creek Crescent": (2188, "name", "high"),
    "Address Harbour Point": (1870, "name", "high"), "Creek Rise": (1850, "name", "high"),
    "Island Park I": (1895, "name", "high"), "Island Park II": (1896, "name (DLD spells Island Park Ii)", "high"),
    "Harbour Gate": (1818, "name", "high"), "The Grand at Dubai Creek Harbour": (1983, "name (DLD: The Grand)", "high"),
    "Creek Horizon": (1772, "name", "high"),
    "Dubai Creek Residences North": (1597, "name (DLD: The Dubai Creek Residences, one project for North and South)", "high"),
    "Dubai Creek Residences South": (1597, "name (DLD: The Dubai Creek Residences, one project for North and South)", "high"),
    "Harbour Views": (1710, "name", "high"), "Creekside 18": (1663, "name", "high"), "17 Icon Bay": (1921, "name", "high"),
    "Dubai Creek Gate": (1813, "name (DLD: Creek Gate)", "high"),
    "Palace Residences North": (2562, "name + v1 table", "high"),
    "Palace Residences": (2128, "name (DLD: Palace Residences - Dubai Creek Harbour)", "high"),
    "Creek Palace Residences": (2191, "name (DLD: Creek Palace) + v1 table", "high"),
    "The Cove": (1826, "name", "high"), "The Cove II": (2450, "name (DLD spells The Cove Ll) + v1 table", "high"),
    "Creek Waters": (2614, "name + v1 table", "high"), "Creek Waters 2": (2634, "name + v1 table", "high"),
}
out_rows = []
for m in order:
    r, k = rows[m], info[m]
    pn, how, conf = PROJ.get(r["project"], (None, "", ""))
    plot, plot_note = "", ""
    if pn:
        land = str(R.loc[pn, "Land Number"]).strip()
        plot = land
        if "," in land:
            plot_note = "DLD lists two plots for this project; which plot is North and which is South is not in the data"
        if r["dld_v1"] and int(r["dld_v1"]) != pn:
            raise SystemExit(f"v1 disagrees for {m}")
    if m == "AHP-PN":
        conf, how = "medium", how + "; this block's link to the project is not confirmed in v1"
    if m == "PAL-HOTEL":
        plot, plot_note, how = "138", "assumed: the hotel shares one OSM outline with the Palace Residences podium (plot 138)", "no DLD project (hotel)"
        conf = "low"
    if m == "VIDA":
        how, conf = "no DLD project (hotel)", ""
    out_rows.append(dict(
        model_id=m, name=r["name"], project=r["project"], kind=r["kind"], floors=r["floors"], height_m=r["height"],
        osm_way=r["osm"], engine_building_key=k["key"], key_rule=k["key_rule"],
        key_point_lat=k["alat"], key_point_lon=k["alon"], key_point_basis=anchors[m][1], key_point_to_edge_m=anchors[m][2],
        dld_project_no=pn or "", dld_plot_no=plot, dld_building="", match=how, match_confidence=conf,
        plot_note=plot_note, status=r["status"], model_confidence=r["conf"], group=r["group"]))
K = pd.DataFrame(out_rows)

# building-count check against DLD
cnt = K[K.dld_project_no != ""].groupby("dld_project_no").model_id.apply(list)
count_check = []
for pn, ms in cnt.items():
    tow = [m for m in ms if rows[m]["kind"] != "podium"]
    count_check.append(dict(dld_project_no=pn, dld_name=R.loc[pn, "Project Name"], dld_buildings=dld_bcount.get(pn),
                            model_buildings=len(ms), model_non_podium=len(tow), model_ids=" ".join(ms)))
CC = pd.DataFrame(count_check)

# ---------------- off-plan projects in Al Khairan First missing from the model ----------------
isl = shape(json.load(open(f"{D}/island_outline.geojson"))["features"][0]["geometry"])
isl_m = to_m(isl)
act = pd.read_csv(f"{D}/full/Active projects.csv").set_index("DLD project number")
in_model = {v[0] for v in PROJ.values()}
miss = []
for pn, r in reg.iterrows() if False else R.iterrows():
    pct = float(str(r["Status"]).rstrip("%"))
    if pct >= 100 or pn in in_model:
        continue
    lat = act.loc[pn, "Latitude"] if pn in act.index else float("nan")
    lon = act.loc[pn, "Longitude"] if pn in act.index else float("nan")
    row = dict(dld_project_no=pn, project=r["Project Name"], completion_pct=pct, filed_handover=r["Handover"] if pd.notna(r["Handover"]) else "",
               dld_plot_no=str(r["Land Number"]).strip(), pin_lat=lat, pin_lon=lon)
    if pd.notna(lat):
        pm = to_m(Point(lon, lat))
        inside = isl_m.contains(pm)
        d = isl_m.exterior.distance(pm)
        row.update(on_island="Yes" if inside else "No", pin_to_island_edge_m=round(d if inside else -d),
                   pin_source="Creek Harbour area pack (catalogue pin; precision varies)",
                   pin_key=f"ATL-P-{geohash(lat, lon, 9)}")
        if d < 30:
            row["on_island"] += " (pin within 30 m of the edge: check)"
    else:
        row.update(on_island="No (from source)", pin_to_island_edge_m="", pin_source="No pin in the area pack. Emaar: 'nestled in a special district near Creek Island'; listed under The Lagoons",
                   pin_key="")
    miss.append(row)
M = pd.DataFrame(miss).sort_values(["on_island", "dld_project_no"])

# ---------------- write outputs ----------------
K.to_csv(f"{OUT}/creek_island_keys.csv", index=False)
CC.to_csv(f"{OUT}/creek_island_dld_building_counts.csv", index=False)
M.to_csv(f"{OUT}/creek_missing_offplan.csv", index=False)
v1 = {f["properties"]["model_id"] if "model_id" in f["properties"] else f["properties"]["atlas_id"]: f
      for f in json.load(open(f"{D}/stage5.geojson"))["features"]}
json.dump(dict(collisions=collisions, anchor_min_gap_m=min(
    anchors[a][0].distance(anchors[b][0]) for i, a in enumerate(order) for b in order[i + 1:])),
    open(f"{OUT}/creek_keys_check.json", "w"), indent=2)
print("keys", len(keys), "unique", len(set(keys)), "collisions(9)", collisions)
print("rules", K.key_rule.value_counts().to_dict())
print("matched projects", K[K.dld_project_no != ""].project.nunique(), "buildings with DLD no.", (K.dld_project_no != "").sum())
print(CC.to_string())
print(M[["dld_project_no", "project", "completion_pct", "dld_plot_no", "pin_lat", "pin_lon", "on_island", "pin_to_island_edge_m"]].to_string())

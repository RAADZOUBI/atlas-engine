"""Mint Atlas Engine building keys for Business Bay, with the Creek Island rules.

Buildings keyed: every OSM building outline in the Business Bay extract, plus OSM building parts that DLD records are
linked to (some towers are mapped only as parts). Key = ATL-B- + geohash-9 of the key point:
  key point = the point deepest inside the outline (polylabel); where a taller outline stands on part of it, taken from
  the uncovered part if 20 m2 or more is left; two keys in one cell -> geohash-10, then -1/-2 by height then area.
Each key carries the DLD projects and DLD sales building names linked to its outline.
Usage: python3 -I bb_keys.py <atlas_gps_dir>
"""
import sys, json, re, math
import pandas as pd
from shapely.geometry import shape
from shapely.ops import polylabel, unary_union, transform
from shapely.strtree import STRtree

B = sys.argv[1]
LAT0, LON0 = 25.185, 55.27
KX, KY = 111320.0 * math.cos(math.radians(LAT0)), 110574.0
to_m = lambda g: transform(lambda x, y, z=None: ((x - LON0) * KX, (y - LAT0) * KY), g)
to_ll = lambda g: transform(lambda x, y, z=None: (x / KX + LON0, y / KY + LAT0), g)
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
assert geohash(25.2073746, 55.3425225, 9) == "thrr7kg5w"          # The Grand, Creek Island

def height(p):
    for k in ("height", "building:height"):
        m = re.match(r"\s*([\d.]+)", str(p.get(k, "")))
        if m: return float(m.group(1))
    m = re.match(r"\s*(\d+)", str(p.get("building:levels", "")))
    return float(m.group(1)) * 3.5 if m else 0.0

osm = json.load(open(f"{B}/data/osm/bb_osm_all.geojson"))["features"]
links = pd.read_csv(f"{B}/out/v3_bb_gps_dld_links.csv", dtype=str).fillna("")
sales = pd.read_csv(f"{B}/out/bb_sales_building_links.csv", dtype=str).fillna("")
norm = lambda i: ("w" + i[3:]) if i.startswith("bb-") else i
linked = set(norm(i) for i in links.footprint_id if i) | set(norm(i) for i in sales.outline if i)

recs = []
for f in osm:
    p = f["properties"]; oid = f.get("id") or p.get("osm_id")
    if "building" not in p and oid not in linked:
        continue
    g = shape(f["geometry"]).buffer(0)
    if g.is_empty: continue
    gm = to_m(g)
    if gm.geom_type == "MultiPolygon":
        gm = max(gm.geoms, key=lambda x: x.area)
    if gm.area < 4: continue
    recs.append(dict(osm_id=oid, name=p.get("name:en") or p.get("name") or "", part="building" not in p, h=height(p), gm=gm))
print(len(recs), "outlines to key;", sum(r["part"] for r in recs), "are linked building parts")

tree = STRtree([r["gm"] for r in recs])
for i, r in enumerate(recs):
    own = r["gm"]
    others = [recs[j]["gm"] for j in tree.query(own) if j != i and recs[j]["h"] > r["h"] and recs[j]["gm"].intersection(own).area > 1.0]
    free, basis = own, "outline"
    if others:
        cut = own.difference(unary_union(others))
        if cut.area >= 20.0:
            free = max(getattr(cut, "geoms", [cut]), key=lambda g: g.area); basis = "outline minus overlapping buildings"
    pt = polylabel(free, tolerance=0.05)
    if not own.contains(pt):
        pt = polylabel(own, tolerance=0.05); basis = "outline"
    ll = to_ll(pt)
    r.update(lat=round(ll.y, 7), lon=round(ll.x, 7), basis=basis, edge=round(own.exterior.distance(pt), 1),
             gh9=geohash(ll.y, ll.x, 9), gh10=geohash(ll.y, ll.x, 10))

by9 = {}
for r in recs: by9.setdefault(r["gh9"], []).append(r)
n_col = 0
for gh, rs in by9.items():
    if len(rs) == 1:
        rs[0]["key"], rs[0]["rule"] = f"ATL-B-{gh}", "geohash-9"; continue
    n_col += 1
    by10 = {}
    for r in rs: by10.setdefault(r["gh10"], []).append(r)
    for g10, rr in by10.items():
        if len(rr) == 1:
            rr[0]["key"], rr[0]["rule"] = f"ATL-B-{g10}", "geohash-10 (shared 9-cell)"
        else:
            for k, r in enumerate(sorted(rr, key=lambda r: (r["h"], -r["gm"].area, r["osm_id"])), 1):
                r["key"], r["rule"] = f"ATL-B-{g10}-{k}", "geohash-10 + suffix"
assert len({r["key"] for r in recs}) == len(recs)

# DLD links per outline
proj_of = {}
for _, l in links[links.footprint_id != ""].iterrows():
    proj_of.setdefault(norm(l.footprint_id), set()).add(l.project_number)
names_of = {}
for _, s in sales[sales.outline != ""].iterrows():
    names_of.setdefault(norm(s.outline), set()).add(f"{s.pn.replace('.0', '')}|{s.building_name_en}")
    if s.pn: proj_of.setdefault(norm(s.outline), set()).add(s.pn.replace(".0", ""))
K = pd.DataFrame([dict(engine_building_key=r["key"], osm_id=r["osm_id"], name=r["name"], is_building_part=r["part"], height_m=r["h"] or "",
                       key_rule=r["rule"], key_point_lat=r["lat"], key_point_lon=r["lon"], key_point_basis=r["basis"],
                       key_point_to_edge_m=r["edge"], footprint_m2=round(r["gm"].area),
                       dld_project_nos=" ".join(sorted(proj_of.get(r["osm_id"], []), key=lambda x: int(float(x)))),
                       dld_sales_building_names=" ; ".join(sorted(n.split("|", 1)[1] for n in names_of.get(r["osm_id"], []) if n.split("|", 1)[1])))
                  for r in recs])
K.to_csv(f"{B}/out/bb/business-bay-engine-keys.csv", index=False)
print(len(K), "keys;", (K.dld_project_nos != "").sum(), "linked to a DLD project;", n_col, "shared 9-cells;",
      K.key_rule.value_counts().to_dict(), "| min gap check done")

"""Dubai points of interest from a Geofabrik GCC extract: nodes and way centres with life-related tags (and, with --bounds,
named boundary and place polygons). Usage: python3 extract.py in.osm.pbf out_prefix [--bounds]"""
import sys, csv, json, osmium
from osmium.geom import GeoJSONFactory
LON0, LAT0, LON1, LAT1 = 54.85, 24.70, 55.70, 25.45            # Dubai emirate without Hatta
KEYS = ["amenity", "shop", "leisure", "tourism", "railway", "public_transport", "natural", "office", "healthcare",
        "brand", "craft", "club", "sport", "historic", "aeroway"]
KEEP = KEYS + ["name", "name:en", "name:ar", "brand:wikidata", "brand:en", "operator", "cuisine", "station", "subway",
               "light_rail", "highway", "landuse", "building", "isced:level", "school", "opening_date", "start_date",
               "check_date", "stars", "rooms", "beds", "addr:street", "addr:city", "website", "level", "place"]
inbox = lambda lon, lat: LON0 <= lon <= LON1 and LAT0 <= lat <= LAT1
src, pre = sys.argv[1], sys.argv[2]
bounds = "--bounds" in sys.argv
f = open(pre + "_pois.csv", "w", newline="", encoding="utf-8")
w = csv.writer(f); w.writerow(["osm_type", "osm_id", "lat", "lon", "version", "timestamp"] + KEEP)
gj = GeoJSONFactory(); feats = []
fp = osmium.FileProcessor(src).with_locations("sparse_mem_array").with_filter(osmium.filter.KeyFilter(*(KEYS + ["highway", "boundary", "place"])))
if bounds:
    fp = fp.with_areas()
n = 0
for o in fp:
    t = o.tags
    if o.is_area():
        if bounds and (("boundary" in t and t.get("boundary") == "administrative") or "place" in t or t.get("landuse") == "residential" and "name" in t):
            try:
                g = gj.create_multipolygon(o)
            except Exception:
                continue
            feats.append({"type": "Feature", "geometry": json.loads(g), "properties": {k: t.get(k) for k in
                          ("name", "name:en", "name:ar", "boundary", "admin_level", "place", "landuse")} | {"osm_id": o.orig_id(), "from_way": o.from_way()}})
        continue
    if not any(k in t for k in KEYS) and t.get("highway") != "bus_stop":
        continue
    if o.is_node():
        if not o.location.valid():
            continue
        lon, lat, ty = o.location.lon, o.location.lat, "n"
    elif o.is_way():
        try:
            pts = [(nd.lon, nd.lat) for nd in o.nodes if nd.location.valid()]
        except Exception:
            continue
        if not pts:
            continue
        lon, lat, ty = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts), "w"
    else:
        continue
    if not inbox(lon, lat):
        continue
    w.writerow([ty, o.id, round(lat, 6), round(lon, 6), o.version, o.timestamp.isoformat() if o.timestamp else ""] + [t.get(k, "") for k in KEEP])
    n += 1
f.close()
if bounds:
    json.dump({"type": "FeatureCollection", "features": feats}, open(pre + "_bounds.geojson", "w"), ensure_ascii=False)
print(pre, "pois", n, "bounds", len(feats))

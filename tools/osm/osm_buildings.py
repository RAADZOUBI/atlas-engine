import sys, csv, osmium
LON0, LAT0, LON1, LAT1 = 54.85, 24.70, 55.70, 25.45
w = csv.writer(open(sys.argv[2], "w", newline="")); w.writerow(["osm_id", "lat", "lon", "building", "levels", "name"])
n = 0
for o in osmium.FileProcessor(sys.argv[1]).with_locations("sparse_mem_array").with_filter(osmium.filter.KeyFilter("building")):
    if not o.is_way():
        continue
    try:
        pts = [(nd.lon, nd.lat) for nd in o.nodes if nd.location.valid()]
    except Exception:
        continue
    if not pts:
        continue
    lon, lat = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    if LON0 <= lon <= LON1 and LAT0 <= lat <= LAT1:
        w.writerow([o.id, round(lat, 6), round(lon, 6), o.tags.get("building", ""), o.tags.get("building:levels", ""), o.tags.get("name:en", o.tags.get("name", ""))]); n += 1
print("buildings", n)

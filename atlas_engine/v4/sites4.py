"""Engine v4 sites: one checked GPS point per DLD project, for the Desk's satellite view (Raed, 12 Dec 2026).

Raed: satellite views of each site for projects with no developer photo (Mapbox, the map service the Lens already uses).
The engine publishes only the point and how sure it is; the Desk draws the picture from Mapbox with the Lens's own token.

Where a point comes from, most trusted first:
  1. pin    the Atlas project pins by DLD number (Business Bay, JVC, Creek Island: data/*/project_points.geojson).
  2. named  catalogue points matched to a DLD project by name (media4.norm / match): the Google-geocoded off-plan list,
            DXB Interact maps, the combined project list and Bayut buildings (data/geo, data/v4/media).
A named point is kept only if it passes three checks:
  - it lies inside its DLD area: within max(0.8 km, 1.5 x the area's median spread) of the area's middle (the median of all
    candidate points in that area; an area needs at least 4 candidates to be checked, otherwise its named points are dropped);
  - it is not a shared fallback point: 3 or more different projects on the same spot (within 30 m) means a geocoder fell
    back to the area's middle, so all of them are dropped;
  - where two sources name the project, they agree within 250 m (else dropped).
Confidence: High = a pin, or two sources agreeing; Medium = one named source that passed the checks.
Checked against the Atlas pins (catalogue points for pinned projects, as if there were no pin; 12 Dec 2026): High 14 points,
median 41 m off, 86% within 150 m, none over 500 m; Medium 88 points, median 72 m off, 83% within 150 m, 10% over 500 m.
So the Desk shows a High point as the site (close view) and a Medium point as the area around it (wider view), labelled.
"""
import json, math, numpy as np, pandas as pd

B = "/home/claude/atlas-gps"
NOTE = ("One checked GPS point per DLD project for a satellite view of the site (Mapbox satellite, drawn by the Desk with the "
        "Lens's token). High: an Atlas project pin, or two catalogue sources agreeing within 250 m. Medium: one catalogue "
        "source matched by name that lies inside its DLD area and is not a geocoder's fallback spot (checked against the "
        "pins: 83% within 150 m, 10% over 500 m, so it is shown as the area around the project). Not a photo of the "
        "finished building: the picture is as recent as Mapbox's imagery.")


def km(a, b):
    (la1, lo1), (la2, lo2) = a, b
    x = math.radians(lo2 - lo1) * math.cos(math.radians((la1 + la2) / 2))
    y = math.radians(la2 - la1)
    return 6371 * math.hypot(x, y)


def ok_point(lat, lon):
    try:
        lat, lon = float(lat), float(lon)
    except Exception:
        return None
    if not (24.6 < lat < 25.45 and 54.85 < lon < 55.75):  # Dubai
        return None
    return lat, lon


def build(P, match, validate=False):
    """P: projects_v4 rows (project_number, area, ...); match(name, dev, slug) -> DLD project number or None."""
    area = dict(zip(P.project_number.astype(int), P.area))
    pins = {}
    for a in ("bb", "jvc", "creek"):
        for f in json.load(open(f"{B}/data/{a}/project_points.geojson"))["features"]:
            pr = f["properties"]
            lon, lat = f["geometry"]["coordinates"]
            pt = ok_point(lat, lon)
            try:
                pn = int(float(pr["dld_project_number"]))
            except Exception:
                continue
            if pt and pn in area and int(float(pr.get("projects_at_same_coordinates") or 1)) == 1:
                pins[pn] = pt

    named = {}  # pn -> {source: (lat, lon)}

    def put(pn, src, lat, lon):
        pt = ok_point(lat, lon)
        if pn is not None and pt and int(pn) in area:
            named.setdefault(int(pn), {}).setdefault(src, pt)

    for r in json.load(open(f"{B}/data/geo/offplan_geocoded.json")):
        if r.get("geocode_source") == "google":
            put(match(r.get("name")), "Google-geocoded off-plan list", r.get("lat"), r.get("lng"))
    for r in json.load(open(f"{B}/data/geo/dxb_maps (3).json")):
        put(match(r.get("name"), None, r.get("slug")), "DXB Interact map", r.get("lat"), r.get("lng"))
    for r in json.load(open(f"{B}/data/v4/media/projects_unified_slim.json")):
        put(match(r.get("project_name"), r.get("developer") or r.get("oliva_developer"), r.get("slug")), "combined project list", r.get("lat"), r.get("lng"))
    for r in json.load(open(f"{B}/data/v4/media/bayut_buildings_slim.json")):
        put(match(r.get("building_name"), r.get("developer")), "Bayut building page", r.get("latitude"), r.get("longitude"))

    # shared fallback spots: 3+ different projects within 30 m of each other (any source)
    allpts = [(pn, s, pt) for pn, d in named.items() for s, pt in d.items()]
    cell = {}
    for pn, s, (la, lo) in allpts:
        cell.setdefault((round(la / 0.0003), round(lo / 0.0003)), set()).add(pn)
    shared = set()
    for (i, j), _ in cell.items():
        near = set()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                near |= cell.get((i + di, j + dj), set())
        if len(near) >= 3:
            pts = [(pn, pt) for pn, s, pt in allpts if pn in near]
            for pn, pt in pts:
                close = {q for q, pt2 in pts if km(pt, pt2) <= 0.03}
                if len(close) >= 3:
                    shared |= close

    # each area's middle and spread from all candidate points (pins included)
    cand = {}
    for pn, pt in pins.items():
        cand.setdefault(area[pn], []).append(pt)
    for pn, d in named.items():
        if pn not in shared:
            for pt in d.values():
                cand.setdefault(area[pn], []).append(pt)
    mid = {}
    for a, L in cand.items():
        if len(L) >= 4:
            m = (float(np.median([p[0] for p in L])), float(np.median([p[1] for p in L])))
            spread = float(np.median([km(m, p) for p in L]))
            mid[a] = (m, max(0.8, 1.5 * spread))

    out, why = {}, {"pin": 0, "two_sources": 0, "one_source": 0, "dropped_shared_spot": 0, "dropped_outside_area": 0,
                    "dropped_area_unchecked": 0, "dropped_sources_disagree": 0}
    truth = dict(pins) if validate else {}
    for pn, pt in ({} if validate else pins).items():
        out[pn] = [round(pt[0], 6), round(pt[1], 6), "High", "Atlas project pin"]
        why["pin"] += 1
    for pn, d in named.items():
        if pn in out:
            continue
        if pn in shared:
            why["dropped_shared_spot"] += 1
            continue
        a = area[pn]
        if a not in mid:
            why["dropped_area_unchecked"] += 1
            continue
        m, lim = mid[a]
        inside = {s: pt for s, pt in d.items() if km(m, pt) <= lim}
        if not inside:
            why["dropped_outside_area"] += 1
            continue
        pts = []
        for pt in inside.values():
            if all(km(pt, q) > 0.005 for q in pts):
                pts.append(pt)
        if len(pts) >= 2:
            if max(km(p, q) for p in pts for q in pts) > 0.25:
                why["dropped_sources_disagree"] += 1
                continue
            pt = (float(np.median([p[0] for p in pts])), float(np.median([p[1] for p in pts])))
            out[pn] = [round(pt[0], 6), round(pt[1], 6), "High", " + ".join(sorted(inside))]
            why["two_sources"] += 1
        else:
            s, pt = sorted(inside.items())[0]
            out[pn] = [round(pt[0], 6), round(pt[1], 6), "Medium", s]
            why["one_source"] += 1
    if validate:  # how far the catalogue points that pass the checks are from the Atlas pins
        e = {c: [km(truth[pn], (v[0], v[1])) * 1000 for pn, v in out.items() if pn in truth and v[2] == c] for c in ("High", "Medium")}
        return {c: dict(n=len(x), median_m=round(float(np.median(x))) if x else None,
                        within_150m=round(float(np.mean(np.array(x) < 150)), 2) if x else None,
                        within_300m=round(float(np.mean(np.array(x) < 300)), 2) if x else None,
                        over_500m=round(float(np.mean(np.array(x) > 500)), 2) if x else None) for c, x in e.items()}
    return out, why

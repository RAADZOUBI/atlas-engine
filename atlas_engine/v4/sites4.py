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
Confidence: High = a pin, two sources agreeing, or OpenStreetMap; Medium = one other named source that passed the checks;
Area = no point of its own: the middle of its development's located phases ("AZIZI VENICE 14-BUILDING G" -> Azizi Venice)
or of its DLD master project (see fill()).
Checked against the Atlas pins (catalogue points for pinned projects, as if there were no pin; 12 Dec 2026): High 14 points,
median 41 m off, 86% within 150 m, none over 500 m; Medium 88 points, median 72 m off, 83% within 150 m, 10% over 500 m.
So the Desk shows a High point as the site (close view) and a Medium point as the area around it (wider view), labelled.
Adding OpenStreetMap's named buildings (12 Dec 2026): alone it was the closest source to the pins (50 points, median 12 m,
92% within 150 m, 2% over 500 m), so OpenStreetMap alone counts as High; High then 54 points, median 36 m, 91% within 150 m.
Area (hold-out: each High project located again from its family or master project with its own data left out):
family 50, median 94 m, 88% within 600 m, 10% over 1 km (developments spread over a big area such as JVC); master project
94, median 374 m, 78% within 600 m, 2% over 1 km. The Desk shows Area as a wide view of the area, never as the building.
"""
import json, math, re, numpy as np, pandas as pd
from atlas_engine.v4.media4 import norm as norm_name

B = "/home/claude/atlas-gps"
NOTE = ("One checked GPS point per DLD project for a satellite view of the site (Mapbox satellite, drawn by the Desk with the "
        "Lens's token). High: an Atlas project pin, two catalogue sources agreeing within 250 m, or OpenStreetMap's named "
        "building. Area: no point of its own; the middle of its development's located phases or of its DLD master project "
        "(checked: 8 in 10 within 600 m), shown as a wide view of the area, not the building. Medium: one catalogue "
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


PHASE = {"phase", "block", "cluster", "building", "bldg", "plot", "wing", "podium", "villa", "villas", "tower", "towers",
         "residence", "residences", "apartment", "apartments", "i", "ii", "iii", "iv", "v", "vi", "first", "second", "third"}
GENERIC = {"al", "el", "the", "dubai", "new", "golden", "royal", "grand", "park", "sky", "city", "green", "gold", "silver",
           "gardens", "garden", "heights", "central", "marina", "village", "boulevard", "avenue", "downtown", "view", "views",
           "hills", "lake", "lakes", "bay", "creek", "palm", "residential", "house", "court", "plaza", "square", "star", "pearl"}


def good_key(k):
    w = k.split()
    rest = [x for x in w if x not in GENERIC]
    return (len(w) >= 2 and sum(len(x) for x in rest) >= 4) or (len(w) == 1 and len(w[0]) >= 7 and not rest == [])


def keys(name):
    """A building name's family keys, most specific first: the name without its phase ("AZIZI VENICE 14-BUILDING G" ->
    "azizi venice"), then its first three, two and one words. A key of 2+ words needs 4+ letters outside common words
    (al, the, park, gardens, ...); a one-word key needs 7+ letters and must not be a common word ("skycourts")."""
    w = norm_name(name).split()
    while w and (w[-1] in PHASE or w[-1].isdigit() or len(w[-1]) <= 2 or re.fullmatch(r"[a-z]?\d+[a-z]?", w[-1])):
        w = w[:-1]
    out = []
    for k in (w, w[:3], w[:2], w[:1]):
        k = " ".join(k)
        if k and good_key(k) and k not in out:
            out.append(k)
    return out


def mid_of(L):
    return (float(np.median([p[0] for p in L])), float(np.median([p[1] for p in L])))


def fill(targets, located, P, cat, master, inside, exclude=None):
    """Area views for projects with no point of their own (Raed, 12 Dec 2026: phases to their master project).
    1. family: projects of the same development in the same DLD area (same family key) that have a point, and catalogue
       points named for the development itself ("Azizi Venice"); kept if they all lie within 600 m of their middle. A key
       that is only the developer's name is skipped; a shortened key (first words) needs at least two points.
    2. master project (the DLD register's master_project_en), same DLD area: 3+ located projects, 80% within 700 m.
    The middle must lie inside the DLD area. exclude: a project whose own data is left out (for the hold-out check)."""
    bld = dict(zip(P.project_number.astype(int), P.building)); area = dict(zip(P.project_number.astype(int), P.area))
    devw = {pn: set(re.sub(r"[^a-z0-9 ]", " ", str(d).lower()).split()) for pn, d in zip(P.project_number.astype(int), P.developer)}
    fam = {}
    for pn, v in located.items():
        if pn != exclude:
            for k in keys(bld.get(pn)):
                fam.setdefault((area[pn], k), []).append((v[0], v[1]))
    ex_norm = norm_name(bld.get(exclude)) if exclude else None
    catk = {}
    for nm, pt, src in cat:
        if ex_norm and norm_name(nm) == ex_norm:
            continue
        kk = keys(nm)
        if kk and len(norm_name(nm).split()) == len(kk[0].split()):  # the catalogue names the development itself
            catk.setdefault(kk[0], []).append(pt)
    mp = {}
    for pn, v in located.items():
        if pn != exclude and master.get(pn):
            mp.setdefault((area[pn], master[pn]), []).append((v[0], v[1]))
    out = {}
    for pn in targets:
        a, got = area[pn], None
        for i, k in enumerate(keys(bld.get(pn))):
            if set(k.split()) <= devw.get(pn, set()):  # a key that is only the developer's name ("binghatti") is no family
                continue
            L = fam.get((a, k), []) + [pt for pt in catk.get(k, []) if inside(a, pt)]
            if i > 0 and len(L) < 2:  # a shortened name needs two points that agree (asking two of every family: no better)
                continue
            if L:
                m = mid_of(L)
                if all(km(m, q) <= 0.6 for q in L) and inside(a, m):
                    got = [round(m[0], 6), round(m[1], 6), "Area", f"the {k.title()} development ({len(L)} point{'s' if len(L) > 1 else ''})"]
                    break
        if not got and master.get(pn):
            L = mp.get((a, master[pn]), [])
            if len(L) >= 3:
                m = mid_of(L)
                if np.mean([km(m, q) <= 0.7 for q in L]) >= 0.8 and inside(a, m):
                    got = [round(m[0], 6), round(m[1], 6), "Area", f"master project {master[pn]} ({len(L)} located projects)"]
        if got:
            out[pn] = got
    return out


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

    cat = []  # every catalogue point with its own name, matched or not (for the families below)

    def put(pn, src, lat, lon, name=None):
        pt = ok_point(lat, lon)
        if pt and name:
            cat.append((name, pt, src))
        if pn is not None and pt and int(pn) in area:
            named.setdefault(int(pn), {}).setdefault(src, pt)

    for r in json.load(open(f"{B}/data/geo/offplan_geocoded.json")):
        if r.get("geocode_source") == "google":
            put(match(r.get("name")), "Google-geocoded off-plan list", r.get("lat"), r.get("lng"), r.get("name"))
    for r in json.load(open(f"{B}/data/geo/dxb_maps (3).json")):
        put(match(r.get("name"), None, r.get("slug")), "DXB Interact map", r.get("lat"), r.get("lng"), r.get("name"))
    for r in json.load(open(f"{B}/data/v4/media/projects_unified_slim.json")):
        put(match(r.get("project_name"), r.get("developer") or r.get("oliva_developer"), r.get("slug")), "combined project list", r.get("lat"), r.get("lng"), r.get("project_name"))
    for r in json.load(open(f"{B}/data/v4/media/bayut_buildings_slim.json")):
        put(match(r.get("building_name"), r.get("developer")), "Bayut building page", r.get("latitude"), r.get("longitude"), r.get("building_name"))
    # OpenStreetMap's named buildings (data/osm/dubai_latest_buildings.csv, a point per building): a project's OSM buildings
    # must sit together (all within 300 m of their middle); names with fewer than 4 letters are not matched
    osm = pd.read_csv(f"{B}/data/osm/dubai_latest_buildings.csv", usecols=["lat", "lon", "name"]).dropna(subset=["name"])
    byp = {}
    for la, lo, nm in zip(osm.lat, osm.lon, osm.name):
        if sum(ch.isalpha() for ch in norm_name(nm)) >= 4:
            pn = match(nm)
            pt = ok_point(la, lo)
            if pt:
                cat.append((nm, pt, "OpenStreetMap"))
            if pn is not None and pt:
                byp.setdefault(int(pn), []).append(pt)
    for pn, L in byp.items():
        m = (float(np.median([p[0] for p in L])), float(np.median([p[1] for p in L])))
        if all(km(m, q) <= 0.3 for q in L):
            put(pn, "OpenStreetMap", *m)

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
                    "dropped_area_unchecked": 0, "dropped_sources_disagree": 0,
                    "osm_alone": 0, "osm_over_disagreeing": 0}
    truth = dict(pins) if validate is True else {}
    for pn, pt in ({} if validate is True else pins).items():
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
        if len(pts) >= 2 and max(km(p, q) for p in pts for q in pts) > 0.25:
            if "OpenStreetMap" in inside:  # the sources disagree: OpenStreetMap is the closest to the pins, kept as Medium
                pt = inside["OpenStreetMap"]
                out[pn] = [round(pt[0], 6), round(pt[1], 6), "Medium", "OpenStreetMap (other sources disagree)"]
                why["osm_over_disagreeing"] += 1
            else:
                why["dropped_sources_disagree"] += 1
            continue
        if len(pts) >= 2:
            pt = (float(np.median([p[0] for p in pts])), float(np.median([p[1] for p in pts])))
            out[pn] = [round(pt[0], 6), round(pt[1], 6), "High", " + ".join(sorted(inside))]
            why["two_sources"] += 1
        elif "OpenStreetMap" in inside:  # alone, it is as close to the pins as two sources agreeing (see the note above)
            pt = inside["OpenStreetMap"]
            out[pn] = [round(pt[0], 6), round(pt[1], 6), "High", "OpenStreetMap"]
            why["osm_alone"] += 1
        else:
            s, pt = sorted(inside.items())[0]
            out[pn] = [round(pt[0], 6), round(pt[1], 6), "Medium", s]
            why["one_source"] += 1
    dld = pd.read_csv(f"{B}/data/dld/projects.csv", usecols=["project_number", "master_project_en"], low_memory=False)
    dld["pn"] = pd.to_numeric(dld.project_number, errors="coerce")
    master = {int(a): b for a, b in zip(dld.pn, dld.master_project_en) if pd.notna(a) and isinstance(b, str) and b.strip()}
    inside = lambda a, pt: a in mid and km(mid[a][0], pt) <= mid[a][1]
    if validate == "fill":  # hold-out: each High project located again from its family or master project, its own data left out
        hi = [pn for pn, v in out.items() if v[2] == "High"]
        e = {"family": [], "master project": []}
        for pn in hi:
            g = fill([pn], out, P, cat, master, inside, exclude=pn).get(pn)
            if g:
                d_ = km((out[pn][0], out[pn][1]), (g[0], g[1])) * 1000
                e["family" if g[3].startswith("the ") else "master project"].append(d_)
        return {c: dict(n=len(x), median_m=round(float(np.median(x))) if x else None,
                        within_300m=round(float(np.mean(np.array(x) < 300)), 2) if x else None,
                        within_600m=round(float(np.mean(np.array(x) < 600)), 2) if x else None,
                        over_1km=round(float(np.mean(np.array(x) > 1000)), 2) if x else None) for c, x in e.items()}
    if not validate:
        F = fill([pn for pn in area if pn not in out], out, P, cat, master, inside)
        why["area_family"] = sum(1 for v in F.values() if v[3].startswith("the "))
        why["area_master_project"] = len(F) - why["area_family"]
        out.update(F)
    if validate:  # how far the catalogue points that pass the checks are from the Atlas pins
        e = {c: [km(truth[pn], (v[0], v[1])) * 1000 for pn, v in out.items() if pn in truth and v[2] == c] for c in ("High", "Medium")}
        for src in sorted({x for d in named.values() for x in d}):  # each source alone, inside the area, not a shared spot
            e["source: " + src] = [km(truth[pn], d[src]) * 1000 for pn, d in named.items() if pn in truth and src in d
                                   and pn not in shared and area[pn] in mid and km(mid[area[pn]][0], d[src]) <= mid[area[pn]][1]]
        return {c: dict(n=len(x), median_m=round(float(np.median(x))) if x else None,
                        within_150m=round(float(np.mean(np.array(x) < 150)), 2) if x else None,
                        within_300m=round(float(np.mean(np.array(x) < 300)), 2) if x else None,
                        over_500m=round(float(np.mean(np.array(x) > 500)), 2) if x else None) for c, x in e.items()}
    return out, why

"""Life Gravity (10 Dec 2026): what a resident can reach from home, from OpenStreetMap.

  python3 -m atlas_engine life          -> out/engine-life.json, out/life_buildings.csv, data/cache/life_area_year.parquet

Sensors: every mapped place in Dubai, sorted into fixed groups (shops for daily needs, cafes, restaurants, services, health,
schools, fitness, parks, beaches, rail and tram stops, bus stops, destinations, hotels, other shops, offices), plus chain
brands. Chains with large site-selection budgets are read as a researched bet on spending and footfall.
Six parts, each measured from a home's GPS point (straight-line distance):
  everyday     daily-needs shops, cafes, restaurants and services within a 10-minute walk (700 m)
  brands       distinct chain brands within 1.5 km, and premium chains against value chains
  leisure      parks, playgrounds and gyms within 700 m; how close the nearest beach is
  access       how close the nearest metro or tram stop is; bus stops within 400 m
  destinations malls, attractions, hotels and marinas within 10 km, each counting less with distance (halves every 2 km)
  family       schools and clinics within 2 km
Life = the average of the six ranks among all scored homes in Dubai that year (0-100). Arrivals = the change in everyday
and brands against two years earlier, ranked. Ranks within each year keep OpenStreetMap's growing coverage from
reading as Life.
History: Geofabrik GCC extracts of 1 January 2014-2026 (data/osm/dubai_<year>_pois.csv) and the latest one.
Areas: a DLD area's homes are its DLD buildings found on the map by name; failing that, the homes inside its map boundary.
"""
import json, os, re
import numpy as np
import pandas as pd

R_EARTH = 6371.0
GROCERY = {"supermarket", "convenience", "greengrocer", "bakery", "butcher", "deli", "grocery", "frozen_food", "seafood",
           "dairy", "pastry", "confectionery", "health_food", "organic"}
SERVICE_SHOP = {"laundry", "dry_cleaning", "hairdresser", "beauty", "chemist", "optician", "massage", "cosmetics"}
NOT_RETAIL = {"car_repair", "car_parts", "tyres", "hardware", "trade", "car", "doityourself", "building_materials", "motorcycle",
              "agrarian", "wholesale", "storage_rental", "fuel", "gas", "yes", "vacant", "boat", "truck"}
PREMIUM = ["spinneys", "waitrose", "arabica", "paul", "five guys", "shake shack", "cheesecake factory", "joe & the juice",
           "bateel", "le pain quotidien", "eataly", "carluccio", "jones the grocer", "kibsons", "bareburger", "pf chang"]
VALUE = ["lulu", "union coop", "nesto", "west zone", "al madina", "grand hypermarket", "day to day", "safeer", "viva",
         "almaya", "al maya", "choithrams", "geant", "ansar"]
PARTS = ["everyday", "brands", "leisure", "access", "destinations", "family"]
SNAPS = list(range(2014, 2027))


def _s(x):
    return "" if pd.isna(x) else str(x)


def classify(p):
    """the sensor group of each mapped place (one group each; chains are read separately)"""
    am, sh, le, to = (p[c].fillna("") for c in ("amenity", "shop", "leisure", "tourism"))
    hc, rw, pt, na = (p[c].fillna("") for c in ("healthcare", "railway", "public_transport", "natural"))
    hw, of = p["highway"].fillna(""), p["office"].fillna("")
    sub = (p.subway.fillna("") + p.light_rail.fillna("") + p.station.fillna("")).str.len() > 0
    rules = [
        ("rail", rw.isin(["station", "halt", "tram_stop"]) | ((pt == "station") & ((rw != "") | sub))),
        ("bus", (hw == "bus_stop") | ((pt == "platform") & (rw == ""))),
        ("beach", (na == "beach") | (le == "beach_resort")),
        ("grocery", sh.isin(GROCERY)),
        ("cafe", (am == "cafe") | (sh == "coffee")),
        ("food", am.isin(["restaurant", "fast_food", "food_court", "ice_cream"])),
        ("health", am.isin(["clinic", "doctors", "dentist", "hospital"]) | hc.isin(["clinic", "hospital", "dentist", "doctor", "centre"])),
        ("service", am.isin(["pharmacy", "bank", "post_office"]) | (hc == "pharmacy") | sh.isin(SERVICE_SHOP)),
        ("school", am.isin(["school", "kindergarten", "childcare", "college", "university"])),
        ("fitness", le.isin(["fitness_centre", "sports_centre"])),
        ("park", le.isin(["park", "playground", "dog_park", "nature_reserve"])),
        ("destination", (sh == "mall") | to.isin(["attraction", "museum", "theme_park", "zoo", "aquarium", "gallery"]) |
                        le.isin(["marina", "golf_course", "water_park", "stadium"]) | am.isin(["cinema", "theatre", "arts_centre", "marketplace"])),
        ("hotel", to.isin(["hotel", "resort"])),
        ("fuel", am == "fuel"),
        ("retail", (sh != "") & ~sh.isin(NOT_RETAIL)),
        ("work", of != ""),
    ]
    return pd.Series(np.select([m for _, m in rules], [n for n, _ in rules], ""), index=p.index)


def chains(p):
    """chain key and tier: brand:wikidata where mapped, else the brand name; English label for tiers"""
    wd = p["brand:wikidata"].fillna("")
    nm = p["brand:en"].fillna(p.brand.fillna("")).str.strip()
    lat = nm.where(nm.str.contains(r"[A-Za-z]", regex=True), "")
    label = lat.groupby(wd).transform(lambda s: s[s != ""].mode().iat[0] if (s != "").any() else "")
    label = label.where(wd != "", lat).str.lower()
    key = wd.where(wd != "", nm.str.lower())
    has = lambda words: label.str.contains(r"(?:^|\b)(?:" + "|".join(re.escape(w) for w in words) + r")\b", regex=True)
    tier = np.where(has(PREMIUM), "premium", np.where(has(VALUE), "value", ""))
    return key, label, pd.Series(tier, index=p.index)


def sensors(B, snap):
    f = f"{B}/data/osm/dubai_{snap}_pois.csv"
    p = pd.read_csv(f, dtype=str, low_memory=False)
    p["lat"], p["lon"] = pd.to_numeric(p.lat), pd.to_numeric(p.lon)
    p["cat"] = classify(p)
    p["chain"], p["chain_label"], p["tier"] = chains(p)
    keep = (p.cat != "") | (p.chain != "")
    return p.loc[keep, ["osm_type", "osm_id", "lat", "lon", "cat", "chain", "chain_label", "tier", "name", "name:en", "timestamp"]].reset_index(drop=True)


def _tree(df):
    from sklearn.neighbors import BallTree
    return BallTree(np.radians(df[["lat", "lon"]].values), metric="haversine") if len(df) else None


def _count(tree, X, km):
    return tree.query_radius(X, r=km / R_EARTH, count_only=True) if tree is not None else np.zeros(len(X))


def _nearest(tree, X):
    return tree.query(X, k=1)[0][:, 0] * R_EARTH if tree is not None else np.full(len(X), 50.0)


def measures(pts, S):
    """the six parts' raw measures at each point (pts: lat, lon) from one snapshot's sensors"""
    X = np.radians(pts[["lat", "lon"]].values)
    T = {c: _tree(S[S.cat.isin(c.split("+"))]) for c in
         ["grocery+cafe+food+service", "park+fitness", "beach", "rail", "bus", "school+health", "destination+hotel"]}
    m = pd.DataFrame(index=pts.index)
    m["everyday_n"] = _count(T["grocery+cafe+food+service"], X, 0.7)
    m["leisure_n"] = _count(T["park+fitness"], X, 0.7)
    m["beach_km"] = _nearest(T["beach"], X)
    m["rail_km"] = _nearest(T["rail"], X)
    m["bus_n"] = _count(T["bus"], X, 0.4)
    m["family_n"] = _count(T["school+health"], X, 2.0)
    D = S[S.cat.isin(["destination", "hotel"])]
    if len(D):
        ind, dist = T["destination+hotel"].query_radius(X, r=10 / R_EARTH, return_distance=True)
        m["dest_pull"] = [np.exp(-np.log(2) * d * R_EARTH / 2.0).sum() for d in dist]
    else:
        m["dest_pull"] = 0.0
    C = S[S.chain != ""].reset_index(drop=True)
    if len(C):
        ind = _tree(C).query_radius(X, r=1.5 / R_EARTH)
        ch, tr = C.chain.values, C.tier.values
        m["brands_n"] = [len(set(ch[i])) for i in ind]
        m["premium_n"] = [int((tr[i] == "premium").sum()) for i in ind]
        m["value_n"] = [int((tr[i] == "value").sum()) for i in ind]
    else:
        m["brands_n"] = m["premium_n"] = m["value_n"] = 0
    return m


def parts(m):
    """the six parts as ranks (0-1) among the points given, and Life"""
    r = lambda s: s.rank(pct=True)
    P = pd.DataFrame(index=m.index)
    P["everyday"] = r(np.log1p(m.everyday_n))
    P["brands"] = r(r(np.log1p(m.brands_n)) + 0.5 * r(m.premium_n - m.value_n))
    P["leisure"] = r(r(np.log1p(m.leisure_n)) + r(-m.beach_km))
    P["access"] = r(r(-m.rail_km) + r(np.log1p(m.bus_n)))
    P["destinations"] = r(m.dest_pull)
    P["family"] = r(np.log1p(m.family_n))
    P["life"] = r(P[PARTS].mean(axis=1))
    return P


# ------------------------------------------------------------------ where each DLD area's homes are
# DLD area names that the map spells differently (one map boundary can hold two DLD areas)
ALIAS = {"Um Suqaim Third": "Umm Suqeim 3", "Um Suqaim First": "Umm Suqeim 1", "Um Suqaim Second": "Umm Suqeim 2",
         "Al Yelayiss 2": "Al Yalayis 2", "Al Yelayiss 1": "Al Yalayis 1", "Trade Center First": "Trade Centre",
         "Trade Center Second": "Trade Centre", "Zaabeel First": "Zabeel", "Zaabeel Second": "Zabeel", "Jumeirah First": "Jumeirah",
         "Jumeirah Second": "Jumeirah", "Al Goze Fourth": "Al Quoz Industrial Area 4", "Al Goze Third": "Al Quoz Industrial Area 3",
         "Al Goze First": "Al Quoz Industrial Area 1", "Al Goze Second": "Al Quoz Industrial Area 2",
         "Ras Al Khor Industrial Second": "Ras Al Khor Industrial 2", "Al Qusais Industrial Second": "Al Qusais Industrial 2"}
ORD = {"first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5", "sixth": "6", "seventh": "7", "eighth": "8"}


def _nm(s):
    s = str(s).lower().replace("'", "").replace("’", "")
    s = re.sub(r"\b(" + "|".join(ORD) + r")\b", lambda m: ORD[m.group(1)], s)
    s = re.sub(r"\bal[\s-]+", "", s)
    s = s.replace("centre", "center").replace("umm ", "um ")
    s = re.sub(r"[^a-z0-9]", "", s)
    for a, b in (("barshaa", "barsha"), ("thanayah", "thanyah"), ("dd", "d"), ("ee", "i"), ("aa", "a"), ("oo", "u"), ("ah", "a")):
        s = s.replace(a, b)
    return s


def area_points(B, areas=None, min_bldgs=5, cap=300):
    """homes per DLD area: DLD buildings found on the map by name (outliers over 3 km from the area's middle dropped);
    areas with fewer than `min_bldgs` found use the homes inside their map boundary"""
    from shapely.geometry import shape, box, Point
    from shapely import STRtree
    t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["area", "bname", "grp", "usage"])
    t = t[(t.grp == "Sales") & (t.usage == "Residential") & t.bname.notna()]
    t["area"] = t.area.str.strip()
    bn = t.groupby(["area", "bname"]).size().reset_index(name="n")
    bn["k"] = bn.bname.map(lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower()))
    ob = pd.read_csv(f"{B}/data/osm/dubai_latest_buildings.csv", dtype={"name": str})
    on = ob[ob.name.notna()].copy()
    on["k"] = on.name.map(lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower()))
    on = on[on.k.str.len() >= 4]
    on = on[on.k.map(on.k.value_counts()) == 1]
    m = bn.merge(on[["k", "lat", "lon"]], on="k").copy()
    out = []
    for a, g in m.groupby("area"):
        mid = g[["lat", "lon"]].median()
        d = np.hypot((g.lat - mid.lat) * 111, (g.lon - mid.lon) * 101)
        g = g[d <= 3]
        if len(g) >= min_bldgs:
            out.append(g.assign(w=g.n, source="dld_buildings")[["area", "lat", "lon", "w", "source"]])
    have = {d.area.iat[0] for d in out}
    gj = json.load(open(f"{B}/data/osm/dubai_latest_bounds.geojson"))
    BX = box(54.85, 24.70, 55.70, 25.45)
    polys = []
    for f in gj["features"]:
        p = f["properties"]
        if p.get("admin_level") not in ("8", "9", "10", "11") and p.get("place") not in ("suburb", "neighbourhood", "quarter", "island"):
            continue
        try:
            s = shape(f["geometry"])
        except Exception:
            continue
        if BX.contains(s.representative_point()) and s.area < 0.02:
            for n in {p.get("name:en"), p.get("name")} - {None, ""}:
                for part in n.split("/"):
                    polys.append((_nm(part), s))
    pk = {}
    for k, s in polys:
        pk.setdefault(k, s)
    homes = ob[ob.building.isin(["house", "residential", "detached", "terrace", "apartments", "semidetached_house", "villa", "yes"])]
    pts = [Point(x, y) for x, y in zip(homes.lon.values, homes.lat.values)]
    tree = STRtree(pts)
    allareas = sorted(set(t.area)) if areas is None else areas
    for a in allareas:
        k = _nm(ALIAS.get(a, a))
        if a in have or k not in pk:
            continue
        idx = tree.query(pk[k], predicate="contains")
        if len(idx) == 0:
            continue
        h = homes.iloc[idx]
        h = h.sample(min(cap, len(h)), random_state=0)
        out.append(pd.DataFrame({"area": a, "lat": h.lat.values, "lon": h.lon.values, "w": 1.0, "source": "map_boundary"}))
    out = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["area", "lat", "lon", "w", "source"])
    try:                                   # the engine's own GPS building keys replace the rest where it has them
        from .run import load_cfg
        from . import registry
        _, eng = load_cfg(B)
        for aid, A in eng.items():
            K = registry.load(B, aid)
            K = K[(K.scope == "scored") & K.lat.notna()]
            for d in A["dld_areas"]:
                if areas is None or d in areas:
                    out = pd.concat([out[out.area != d], pd.DataFrame({"area": d, "lat": K.lat.values, "lon": K.lon.values, "w": 1.0,
                                                                       "source": "engine_keys"})], ignore_index=True)
    except Exception as e:
        print("engine keys not used:", e)
    out["lat"], out["lon"], out["w"] = (pd.to_numeric(out[c], errors="coerce") for c in ("lat", "lon", "w"))
    return out.dropna(subset=["lat", "lon"])


def area_life(pts, S):
    """Life of every area: the weighted mean of its homes' raw measures, then ranked among areas"""
    m = measures(pts, S)
    m["area"], m["w"] = pts.area.values, pts.w.values
    cols = [c for c in m.columns if c not in ("area", "w")]
    A = m.groupby("area").apply(lambda d: pd.Series({c: np.average(d[c], weights=d.w) for c in cols} | {"homes": len(d)}), include_groups=False)
    return A


def history(B, pts, snaps=SNAPS):
    rows = []
    for y in snaps:
        S = sensors(B, y)
        A = area_life(pts, S)
        P = parts(A[[c for c in A.columns if c != "homes"]])
        rows.append(A.join(P).assign(year=y))
    H = pd.concat(rows).reset_index().rename(columns={"index": "area"})
    for c in ("everyday_n", "brands_n"):
        H[c + "_2y"] = H.groupby("area")[c].shift(2)
    H["arrivals"] = (np.log1p(H.everyday_n) - np.log1p(H.everyday_n_2y)) + (np.log1p(H.brands_n) - np.log1p(H.brands_n_2y))
    H["arrivals"] = H.groupby("year").arrivals.rank(pct=True)
    return H


# ------------------------------------------------------------------ the engine's Life outputs
def why(m):
    """one plain line from a point's (or area's) raw measures"""
    bits = [f"{int(round(m.everyday_n))} shops, cafes and services within a 10-minute walk",
            f"{int(round(m.brands_n))} chain brands within 1.5 km"]
    bits.append(f"metro or tram {m.rail_km:.1f} km" if m.rail_km < 3 else "no metro or tram within 3 km")
    if m.beach_km < 3:
        bits.append(f"beach {m.beach_km:.1f} km")
    bits.append(f"{int(round(m.family_n))} schools and clinics within 2 km")
    return " · ".join(bits)


def build(B, cfg, write=True):
    """Life for every located DLD area (with history and arrivals) and every engine building; recorded for the live check"""
    from .run import load_cfg
    from . import registry
    L = cfg["life"]
    snap = L["snapshot"]
    names = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["area", "grp", "usage", "date"])
    names = names[(names.grp == "Sales") & (names.usage == "Residential") & (names.date.dt.year == pd.Timestamp(cfg["data"]["complete_to"]).year)]
    cnt = names.area.str.strip().value_counts()
    areas = sorted(cnt[cnt >= L["min_sales"]].index)
    pts = area_points(B, areas)
    H = history(B, pts, snaps=SNAPS)
    S = sensors(B, snap)
    A = area_life(pts, S)
    P = parts(A[[c for c in A.columns if c != "homes"]])
    A = A.join(P)
    last = H[H.year == H.year.max()].set_index("area")
    A["arrivals"] = last.arrivals.reindex(A.index)
    src = pts.groupby("area").source.first()
    rows = []
    for a, v in A.sort_values("life", ascending=False).iterrows():
        rows.append(dict(area=a, life=round(100 * v.life), **{p: round(100 * v[p]) for p in PARTS},
                         arrivals=None if pd.isna(v.arrivals) else round(100 * v.arrivals), homes_read=int(v.homes), located_by=src.get(a, ""),
                         why=why(v), counts=dict(everyday=round(v.everyday_n, 1), chains=round(v.brands_n, 1), premium=round(v.premium_n, 1),
                                                 value=round(v.value_n, 1), rail_km=round(v.rail_km, 2), beach_km=round(v.beach_km, 2),
                                                 schools_clinics=round(v.family_n, 1))))
    _, eng = load_cfg(B)
    B_rows = []
    for aid, Ar in eng.items():
        K = registry.load(B, aid)
        K = K[(K.scope == "scored") & K.lat.notna()].copy()
        K["lat"], K["lon"] = pd.to_numeric(K.lat), pd.to_numeric(K.lon)
        m = measures(K[["lat", "lon"]].reset_index(drop=True), S)
        pr = parts(m)
        for i, (_, k) in enumerate(K.reset_index(drop=True).iterrows()):
            B_rows.append(dict(area_id=aid, engine_building_key=k.engine_key, dld_project_no=k.dld_project_no,
                               life_in_area=round(100 * pr.life.iat[i]), **{f"{p}_in_area": round(100 * pr[p].iat[i]) for p in PARTS},
                               why=why(m.iloc[i])))
    Bdf = pd.DataFrame(B_rows)
    doc = dict(engine=str(cfg["version"]), data_as_of=str(cfg["data"]["complete_to"]), snapshot=str(snap),
               what=("Life: what a resident can reach from home, from OpenStreetMap. Six parts, each a rank among the areas: "
                     "everyday (daily-needs shops, cafes, restaurants and services within a 10-minute walk), brands (chain brands within "
                     "1.5 km, premium against value chains), leisure (parks, playgrounds and gyms nearby; the nearest beach), access "
                     "(nearest metro or tram; bus stops within 400 m), destinations (malls, attractions, hotels and marinas within 10 km, "
                     "counting less with distance) and family (schools and clinics within 2 km). Life is their average rank, 0-100."),
               arrivals="New shops, cafes, services and chain brands near the area's homes against two years earlier, ranked 0-100.",
               tested=L["tested"], study=L["study"], areas=rows,
               buildings_note=("Engine buildings also get Life ranked within their own area (life_in_area). Inside an area it does not "
                               "predict prices, so it is shown, not scored."),
               notes=[f"{len(rows)} DLD areas with {L['min_sales']}+ home sales this year are located on the map: by their DLD buildings "
                      "found on the map by name, by the map boundary of the same name, or by the engine's own building keys.",
                      "OpenStreetMap is volunteer-mapped; coverage grew from about 7,500 places in Dubai in 2014 to 88,000 now. Ranks "
                      "within each year keep that growth from reading as Life. Before 2018 it is too thin to test.",
                      "Each run is recorded in registry/life_readings.csv and will be checked against what happens."])
    if write:
        json.dump(doc, open(f"{B}/out/engine-life.json", "w"), indent=1, ensure_ascii=False, default=str)
        Bdf.to_csv(f"{B}/out/life_buildings.csv", index=False)
        H.to_parquet(f"{B}/data/cache/life_area_year.parquet")
        rec = pd.DataFrame([dict(as_of=doc["data_as_of"], snapshot=doc["snapshot"], area=r["area"], life=r["life"], arrivals=r["arrivals"],
                                 **{p: r[p] for p in PARTS}) for r in rows])
        f = f"{B}/registry/life_readings.csv"
        if os.path.exists(f):
            old = pd.read_csv(f)
            rec = pd.concat([old[old.as_of != doc["data_as_of"]], rec], ignore_index=True)
        rec.to_csv(f, index=False)
    return doc

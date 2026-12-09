"""Find a location for every project with flat sales but no key (Business Bay, JVC), then key it.

Name sources per DLD project: its DLD sales-building names, the area pack's registration name (English).
Location sources, best first:
  pack     area pack project pins / Active projects lat-lon, joined on the DLD project number (exact)
  osm      Business Bay OSM outlines not yet linked, joined on name (building key, not a pin)
  google   off-plan projects geocoded with Google (scraper, Jul 2026), joined on name
  dxb      DXB Interact project and building points (scraper, Jul 2026), joined on name
A name join needs a strict score of 95+ (whole names, same numbers), a point inside the area, and no other project claiming the same match.
Precision of each point source is measured on projects that already have a key (distance to the key point).
Usage: python3 -I scripts/key_unkeyed.py <atlas_gps_dir> [--apply]
"""
import sys, json, re, math
import numpy as np
import pandas as pd
from rapidfuzz import fuzz
B = sys.argv[1]; APPLY = "--apply" in sys.argv
sys.path.insert(0, B)
from atlas_engine import registry

BOX = {"bb": (25.170, 25.200, 55.250, 55.300), "jvc": (25.040, 25.075, 55.195, 55.230)}
AREA = {"bb": "Business Bay", "jvc": "Al Barsha South Fourth"}
ROMAN = {"i": "1", "ii": "2", "iii": "3", "lll": "3", "iv": "4", "v": "5", "vi": "6"}
def norm(s):
    s = str(s).lower().replace("&", " and ")
    s = re.sub(r"\bby [a-z0-9 &'.-]+$", " ", s)                     # "... by Developer"
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    w = [ROMAN.get(x, x) for x in s.split() if x not in ("the", "llc")]
    return " ".join(w)
def digits(s):
    return set(re.findall(r"\d+", s))
def score(a, b):
    """strict: the whole names must agree (90+) and carry the same numbers (Tower 1 is not Tower 3)"""
    if not a or not b or digits(a) != digits(b):
        return 0.0
    return fuzz.token_sort_ratio(a, b)
def dist_m(a, b, c, d):
    return math.hypot((b - d) * 111320 * math.cos(math.radians(a)), (a - c) * 110574)

t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "ptype", "sub", "date", "pn", "area", "bname"])
t = t[(t.grp == "Sales") & (t.ptype == "Unit") & t["sub"].isin(["Flat", "Hotel Apartment"]) & (t.date <= "2026-05-20")].dropna(subset=["pn"])
K = pd.read_csv(f"{B}/registry/keys.csv", dtype=str).fillna("")

# ---- point sources
pts = []
g = pd.DataFrame(json.load(open(f"{B}/data/geo/offplan_geocoded.json")))
# Google points; a spot shared by 3+ different projects is an area or street centre, not a building: dropped
g = g.dropna(subset=["lat"]); g["cell"] = g.lat.round(4).astype(str) + "," + g.lng.round(4).astype(str)
crowded = g.groupby("cell")["name"].nunique(); g = g[g.cell.map(crowded) < 3]
pts += [dict(src="google", name=r["name"], lat=r.lat, lon=r.lng) for _, r in g.iterrows()]
u = pd.DataFrame(json.load(open(f"{B}/data/geo/projects_unified.json")))
pts += [dict(src="dxb", name=r.project_name, lat=r.lat, lon=r.lng) for _, r in u.iterrows() if pd.notna(r.lat)]
m = pd.DataFrame(json.load(open(f"{B}/data/geo/dxb_maps (3).json")))
pts += [dict(src="dxb", name=r["name"], lat=r.lat, lon=r.lng) for _, r in m.iterrows()]
bg = pd.DataFrame(json.load(open(f"{B}/data/geo/buildings_geocoded.json")))
pts += [dict(src="dxb", name=r.building_name, lat=r.latitude, lon=r.longitude) for _, r in bg.iterrows() if pd.notna(r.latitude)]
PT = pd.DataFrame(pts).dropna(subset=["lat", "lon"]); PT["n"] = PT.name.map(norm)
osm = []
for f in json.load(open(f"{B}/data/osm/bb_osm_all.geojson"))["features"]:
    p = f["properties"]; nm = p.get("name:en") or p.get("name") or ""
    oid = f.get("id") or p.get("osm_id")
    if nm:
        osm.append(dict(osm_id=str(oid).replace("way/", "w").replace("relation/", "r"), name=nm, n=norm(nm)))
OSM = pd.DataFrame(osm)

out = []
for aid in ["bb", "jvc"]:
    lat0, lat1, lon0, lon1 = BOX[aid]
    A = K[(K.area_id == aid) & (K.status == "active")]
    keyed = set(pd.to_numeric(A.dld_project_nos.str.split().explode(), errors="coerce").dropna().astype(int))
    a = t[t.area.astype(str) == AREA[aid]]
    g_ = a.groupby("pn").agg(n_all=("date", "size"), n12=("date", lambda v: int((v > "2025-05-20").sum())))
    todo = g_[(~g_.index.astype(int).isin(keyed)) & (g_.n_all >= 10)]
    pack = f"{B}/data/{aid}"
    act = pd.read_csv(f"{pack}/full/Active projects.csv", dtype=str).fillna("")
    act["pn"] = pd.to_numeric(act["DLD project number"], errors="coerce")
    reg = pd.read_csv(f"{pack}/full/All registration statuses.csv", dtype=str).fillna("")
    reg["pn"] = pd.to_numeric(reg["Project Number"], errors="coerce")
    regname = reg.drop_duplicates("pn").set_index("pn")["Project Name"]
    # precision of each source, measured on projects that already have a key point
    known = A[A.dld_project_no != ""].copy(); known["n"] = known["name"].map(norm)
    prec = {}
    for src, S_ in PT.groupby("src"):
        d = []
        for _, k in known.iterrows():
            if not k.n:
                continue
            sc = S_.n.map(lambda x: score(x, k.n))
            if len(sc) and sc.max() >= 95:
                r = S_.loc[sc.idxmax()]; d.append(dist_m(float(k.lat), float(k.lon), r.lat, r.lon))
        prec[src] = (len(d), float(np.median(d)) if d else np.nan, float(np.mean(np.array(d) < 150)) if d else np.nan)
    print(aid, "point precision on keyed projects (n, median m, share <150 m):", {k: (v[0], round(v[1]), round(v[2], 2)) for k, v in prec.items() if v[0]})
    claimed = {}
    for pn, r in todo.iterrows():
        pn = int(pn)
        names = list(a[a.pn == pn].bname.value_counts().index[:3]) + ([regname[pn]] if pn in regname.index else [])
        names = [n for n in dict.fromkeys(names) if n]
        nn = [norm(n) for n in names if norm(n)]
        row = dict(area=aid, pn=pn, names=" | ".join(names), n12=int(r.n12), n_all=int(r.n_all))
        ap = act[(act.pn == pn) & (act.Latitude != "")]
        if len(ap):
            row.update(src="pack", match=ap["Registered project"].iat[0], score=100, lat=float(ap.Latitude.iat[0]), lon=float(ap.Longitude.iat[0]))
        else:
            best = None
            if aid == "bb" and len(OSM):
                free = set(K[(K.area_id == "bb") & (K.dld_project_no == "")].osm_id)
                O = OSM[OSM.osm_id.isin(free)]
                for n in nn:
                    sc = O.n.map(lambda x: score(x, n))
                    if len(sc) and sc.max() >= 95 and (best is None or sc.max() > best["score"]):
                        o = O.loc[sc.idxmax()]
                        kk = K[K.osm_id == o.osm_id].iloc[0]
                        best = dict(src="osm", match=o["name"], score=float(sc.max()), lat=float(kk.lat), lon=float(kk.lon), osm_id=o.osm_id, key=kk.engine_key)
            if best is None:
                for src in (["dxb", "google"] if aid == "bb" else ["google"]):     # dxb points cover Business Bay only
                    S_ = PT[(PT.src == src) & PT.lat.between(lat0, lat1) & PT.lon.between(lon0, lon1)]
                    for n in nn:
                        sc = S_.n.map(lambda x: score(x, n))
                        if len(sc) and sc.max() >= 95 and (best is None or sc.max() > best["score"]):
                            q = S_.loc[sc.idxmax()]
                            best = dict(src=src, match=q["name"], score=float(sc.max()), lat=float(q.lat), lon=float(q.lon))
                    if best is not None:
                        break
            if best:
                row.update(best)
        if row.get("src") and row["src"] != "pack":
            claim = (row["src"], row["match"], round(row["lat"], 5))
            claimed.setdefault(claim, []).append(pn)
        out.append(row)
    for claim, pns in claimed.items():          # one match claimed by several projects: ambiguous, leave them unkeyed
        if len(pns) > 1:
            for o in out:
                if o["pn"] in pns and o.get("src") == claim[0]:
                    o["ambiguous"] = f"same match claimed by projects {', '.join(map(str, pns))}"
X = pd.DataFrame(out)
X["action"] = np.select([X.src.isna(), X.get("ambiguous", pd.Series([np.nan] * len(X))).notna(), X.src == "osm"],
                        ["no location found", "ambiguous: left unkeyed", "link existing OSM building key"], "new pin key")
X.to_csv(f"{B}/out/unkeyed_projects_locations.csv", index=False)
for aid, g in X.groupby("area"):
    tot = t[(t.area.astype(str) == AREA[aid]) & (t.date > "2025-05-20")].shape[0]
    print(aid, g.action.value_counts().to_dict(), "| 12-month sales by action:", g.groupby("action").n12.sum().to_dict(), "of", tot)
print(X[X.action != "no location found"][["area", "pn", "names", "src", "match", "score", "action"]].head(25).to_string())
print(X[X.action == "no location found"].sort_values("n12", ascending=False)[["area", "pn", "names", "n12"]].head(15).to_string())

if APPLY:
    today = "2026-12-05"
    Kall = pd.read_csv(f"{B}/registry/keys.csv", dtype=str).fillna("")
    for _, r in X[X.action == "link existing OSM building key"].iterrows():
        i = Kall.index[Kall.engine_key == r.key][0]
        Kall.loc[i, ["dld_project_no", "dld_project_nos", "scope", "scope_note", "source"]] = [str(r.pn), str(r.pn), "scored", "",
                                                                                          Kall.loc[i, "source"] + f"; linked by name {today}"]
    registry.save(B, Kall)
    for _, r in X[X.action == "new pin key"].iterrows():
        print(registry.add_project(B, r.area, pn=r.pn, name=r.names.split(" | ")[0], lat=r.lat, lon=r.lon,
                                   source=f"geocoded ({r.src}: {r.match})", today=today))

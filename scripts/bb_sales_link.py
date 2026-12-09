"""Business Bay: attach every DLD sale (2006–Jul 2026, ready and off-plan) to a GPS building outline.
Route 1: building name in the sale -> named building outline (strict name rules; near the project's GPS when it has one).
Route 2: project number -> project link from v3 (building, plot-mate or pin).
Usage: python3 -I bb_sales_link.py <atlas_gps_dir>"""
import sys, json, math, re
import pandas as pd
from rapidfuzz import fuzz
from shapely.geometry import shape, Point

B = sys.argv[1]
src = open(f"{B}/scripts/link_bb_v2.py").read()
ns = {"fuzz": fuzz, "re": re}
exec(src[src.index("GENERIC = {"):src.index("# ---------- footprints")], ns)   # norm / nums / name_score / shares_word
def _shares_word(na, nb):   # also accept letter+digit words such as B2B or D1
    wa = [t for t in na.split() if len(t) >= 3 and any(ch.isalpha() for ch in t)]
    wb = [t for t in nb.split() if len(t) >= 3 and any(ch.isalpha() for ch in t)]
    return any(fuzz.ratio(x, y) >= 85 for x in wa for y in wb)
ns["shares_word"] = _shares_word
name_score = ns["name_score"]

KX, KY = 111320.0 * math.cos(math.radians(25.185)), 111320.0
def dist_m(lat1, lon1, lat2, lon2):
    return math.hypot((lon1 - lon2) * KX, (lat1 - lat2) * KY)

# named outlines (OSM all + pack names)
osm = json.load(open(f"{B}/data/osm/bb_osm_all.geojson"))
pack = {f["id"].replace("bb-", "w"): f["properties"] for f in json.load(open(f"{B}/data/bb/footprints.geojson"))["features"]}
outlines = []
for f in osm["features"]:
    t = f["properties"]
    if "building" not in t and "building:part" not in t:
        continue
    pk = pack.get(f["id"])
    names = [x for x in [t.get("name"), t.get("name:en"), t.get("alt_name"), t.get("old_name"),
                         pk and pk.get("Building or complex"), pk and pk.get("Other mapped name")] if x]
    if not names:
        continue
    c = shape(f["geometry"]).representative_point()
    outlines.append(dict(fid=f["id"], names=list(dict.fromkeys(names)), lat=c.y, lon=c.x))

links = pd.read_csv(f"{B}/out/v3_bb_gps_dld_links.csv")
links["project_number"] = links.project_number.astype(int)
links = links.sort_values("confidence", ascending=False).drop_duplicates("project_number")   # registration list repeats some projects
L = links.set_index("project_number")

sys.path.insert(0, f"{B}/scripts"); from dld_tx import load_tx, COMPLETE_TO
tx = load_tx(B)
tx = tx[pd.to_datetime(tx.instance_date, errors="coerce") <= COMPLETE_TO]      # complete data only
s = tx[(tx.area_name_en == "Business Bay") & (tx.trans_group_en == "Sales")].drop_duplicates("transaction_id").copy()
s["pn"] = pd.to_numeric(s.project_number, errors="coerce")
s["value"] = pd.to_numeric(s.actual_worth, errors="coerce")

# DLD names that differ from the map name; each checked by hand against the DLD project and the outline
ALIASES = {
    "Churchill Tower 1-Commercial": "w1534763983",      # Churchill Executive Tower (offices), project 1178
    "Churchill Tower 2-Residential": "w532853122",      # Churchill Residency, project 1178
    "PARAMOUNT TOWER HOTEL & RESIDENCES": "w341046659", # DAMAC Paramount Hotel & Residence Towers, project 1665
}
pairs = s.groupby(["pn", "building_name_en"], dropna=False).size().reset_index(name="n")
res = []
for _, p in pairs.iterrows():
    bn, pn = p.building_name_en, p.pn
    proj = L.loc[int(pn)] if pd.notna(pn) and int(pn) in L.index else None
    plat = proj.lat if proj is not None and pd.notna(proj.lat) else None
    plon = proj.lng if proj is not None and pd.notna(proj.lng) else None
    best = None
    if bn in ALIASES:
        o = next(x for x in outlines if x["fid"] == ALIASES[bn])
        best = ("building name alias (checked by hand)", 0.9, o)
    elif bn:
        cands = []
        for o in outlines:
            sc = max(name_score(bn, nm)[0] for nm in o["names"])
            if sc >= 92:
                d = dist_m(o["lat"], o["lon"], plat, plon) if plat is not None else None
                cands.append((sc, d, o))
        if cands:
            cands.sort(key=lambda c: (-c[0], c[1] if c[1] is not None else 9e9))
            top = cands[0]
            unique = len(cands) == 1 or cands[1][0] < top[0] - 5 or (top[1] is not None and cands[1][1] is not None and cands[1][1] - top[1] > 150)
            if top[1] is not None and top[1] <= 300 and unique:
                best = ("building name + near project", 0.9, top[2])
            elif top[1] is None and unique:
                best = ("building name only", 0.7, top[2])
    if best:
        method, conf, o = best
        res.append(dict(pn=pn, building_name_en=bn, n=p.n, gps_level="building", method=method, confidence=conf,
                        outline=o["fid"], outline_name=o["names"][0], lat=o["lat"], lon=o["lon"]))
    elif proj is not None and proj.gps_level in ("building", "project pin only"):
        res.append(dict(pn=pn, building_name_en=bn, n=p.n, gps_level=proj.gps_level, method="project link: " + str(proj.method),
                        confidence=proj.confidence, outline=proj.footprint_id if proj.gps_level == "building" else "",
                        outline_name=proj.footprint_name if proj.gps_level == "building" else "", lat=proj.lat, lon=proj.lng))
    else:
        res.append(dict(pn=pn, building_name_en=bn, n=p.n, gps_level="none", method="unmatched", confidence=0.0,
                        outline="", outline_name="", lat=None, lon=None))
R = pd.DataFrame(res)
s = s.merge(R.drop(columns="n"), on=["pn", "building_name_en"], how="left")

def cov(df, mask):
    return round(100 * mask.mean(), 1), round(100 * df.loc[mask, "value"].sum() / df["value"].sum(), 1)

out = {"sales": len(s)}
for reg, g in [("all", s)] + list(s.groupby("reg_type_en")):
    out[reg] = {"n": len(g), "building_pct_rows_value": cov(g, g.gps_level == "building"),
                "any_gps_pct_rows_value": cov(g, g.gps_level.isin(["building", "project pin only"]))}
out["by_method_rows"] = s.method.str.split(":").str[0].value_counts().to_dict()
top_un = s[s.gps_level == "none"].groupby("building_name_en").size().sort_values(ascending=False).head(15)
out["top_unlocated_building_names"] = top_un.to_dict()
R.to_csv(f"{B}/out/bb_sales_building_links.csv", index=False)
json.dump(out, open(f"{B}/out/bb_sales_summary.json", "w"), indent=2, default=str)
print(json.dumps(out, indent=2, default=str))

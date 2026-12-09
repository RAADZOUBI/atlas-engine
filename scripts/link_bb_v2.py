"""Business Bay test: link DLD project numbers (and their sales) to GPS building footprints.

Usage: python3 -I link_bb.py <data_dir> <out_dir>
"""
import sys, json, re, math
import pandas as pd
from rapidfuzz import fuzz
from shapely.geometry import shape, Point

DATA, OUT = sys.argv[1], sys.argv[2]

# ---------- load ----------
fp = json.load(open(f"{DATA}/bb/footprints.geojson"))
reg = pd.read_excel(f"{DATA}/bb/sheet.xlsx", sheet_name="Project register")
hist = pd.read_csv(f"{DATA}/bb/hist/Off-plan registrations.csv")
dld = pd.read_csv(f"{DATA}/dld/projects.csv", encoding="utf-8-sig", low_memory=False)
dld = dld[dld.area_name_en == "Business Bay"]

M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LNG = 111_320.0 * math.cos(math.radians(25.18))

def to_m(geom):
    """Project lon/lat geometry to a local metre grid (fine at district scale)."""
    from shapely.ops import transform  # noqa
    return transform(lambda x, y, z=None: (x * M_PER_DEG_LNG, y * M_PER_DEG_LAT), geom)

GENERIC = {"tower", "towers", "residence", "residences", "residential", "building", "the", "at",
           "hotel", "apartments", "apartment", "llc", "co", "and", "of", "dubai", "project", "plot"}
NUMWORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
            "eight": "8", "nine": "9", "ten": "10", "i": "1", "ii": "2", "iii": "3", "iv": "4", "v": "5"}

def clean(s, drop_by=True):
    s = str(s or "").lower().replace("&", " and ")
    s = re.sub(r"\bbusiness bay\b", " ", s)
    if drop_by:
        s = re.sub(r"\bby [a-z0-9 ]+$", " ", s)      # drop developer suffix "by omniyat"
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return s.split()

def norm(s, drop_by=True):
    toks = [NUMWORDS.get(t, t) for t in clean(s, drop_by) if t not in GENERIC]
    keep = [t for t in toks if len(t) > 1 or t.isdigit()]
    if not any(t.isalpha() for t in keep):
        keep = toks
    return " ".join(keep or toks)

def shares_word(na, nb):
    """At least one real word in common (fuzzy, to survive typos like Mertopolis/Metropolis)."""
    wa = [t for t in na.split() if len(t) >= 3 and any(ch.isalpha() for ch in t)]
    wb = [t for t in nb.split() if len(t) >= 3 and any(ch.isalpha() for ch in t)]
    return any(fuzz.ratio(x, y) >= 85 for x in wa for y in wb)

def nums(s):
    out = set()
    for t in clean(s):
        if t.isdigit(): out.add(t)
        elif t in NUMWORDS: out.add(NUMWORDS[t])
    return out

def name_score(a, b, allow_subset=False, one_word_subset=False):
    """0-100. Phase numbers must agree; a footprint with no number can stand for a numbered phase (complex)."""
    s = 0
    for drop_by in (True, False):
        na, nb = norm(a, drop_by), norm(b, drop_by)
        if not na or not nb or not shares_word(na, nb):
            continue
        s = max(s, fuzz.ratio(na, nb), fuzz.token_sort_ratio(na, nb))
        short = min(na, nb, key=len)
        # subset names only when backed by a pin; a one-word short side only when the pin is inside the footprint
        if allow_subset and (len(short.split()) >= 2 or (one_word_subset and len(short) >= 5)):
            s = max(s, fuzz.token_set_ratio(na, nb) - 5)
    if s == 0:
        return 0, ""
    xa, xb = nums(a), nums(b)
    kind = ""
    if xa and xb and xa != xb:
        return 0, "phase differs"
    if xa != xb:
        kind = "complex"   # one side numbered, the other not
    return s, kind

# ---------- footprints: every OSM building outline (named or not) ----------
osm = json.load(open(f"{DATA}/osm/bb_osm_all.geojson"))
foots, seen = [], set()
def add(fid, name, alt, use, levels, pack_match, geom_json, src):
    g = shape(geom_json)
    if not g.is_valid: g = g.buffer(0)
    foots.append({"fid": fid, "name": name or "", "alt": alt or "", "use": use or "", "levels": levels or "",
                  "pack_match": pack_match, "geom": g, "geom_m": to_m(g),
                  "lat": round(g.centroid.y, 7), "lng": round(g.centroid.x, 7), "src": src})
pack_by_way = {}
for f in fp["features"]:
    pack_by_way[f["id"].replace("bb-", "w")] = f
for f in osm["features"]:
    t = f["properties"]
    if "building" not in t:          # building:part outlines are tower parts; keep them for heights later
        continue
    pk = pack_by_way.get(f["id"])
    alt = " / ".join(x for x in [t.get("alt_name"), t.get("old_name"), t.get("name:en") if t.get("name:en") != t.get("name") else None,
                                   pk["properties"].get("Other mapped name") if pk else None] if x)
    add(f["id"], t.get("name") or (pk["properties"]["Building or complex"] if pk else ""), alt, t.get("building"),
        t.get("building:levels"), str(pk["properties"].get("Project number · name match", "") if pk else "").strip(), f["geometry"], "osm")
    seen.add(f["id"])
for wid, f in pack_by_way.items():   # pack outlines that are groups / not in the OSM pull
    if wid in seen: continue
    p = f["properties"]
    add(f["id"], p.get("Building or complex"), p.get("Other mapped name"), p.get("Use or map class"), p.get("Above-ground levels"),
        str(p.get("Project number · name match", "") or "").strip(), f["geometry"], "pack")
named_idx = [i for i, f in enumerate(foots) if f["name"] or f["alt"]]
pins = reg.dropna(subset=["Latitude", "Longitude"])
pin_count = pins.groupby([pins.Latitude.round(5), pins.Longitude.round(5)]).size().to_dict()

# names each project was filed under in DLD sales (adds aliases)
alias = (hist.dropna(subset=["DLD project number if exact unique area and name"])
             .groupby("DLD project number if exact unique area and name")["Building or project as filed"]
             .agg(lambda s: sorted(set(s))))
alias.index = alias.index.astype(int)
dld_names = dld.set_index("project_number")["project_name"].to_dict()

# ---------- link each registered project ----------
rows = []
for _, r in reg.iterrows():
    pn = int(r["DLD number"])
    names = {str(r["Registered name"])} | set(alias.get(pn, [])) | ({str(dld_names[pn])} if pn in dld_names else set())
    has_pin = pd.notna(r["Latitude"]) and pd.notna(r["Longitude"]) and r["Pin check"] != "Pin outside registered boundary"
    pin = Point(float(r["Longitude"]), float(r["Latitude"])) if has_pin else None
    pin_m = to_m(pin) if pin else None

    cands = []
    for f in (foots[i] for i in named_idx):
        strict = max((name_score(n, x) for n in names for x in (f["name"], f["alt"])), key=lambda t: t[0])
        loose = max((name_score(n, x, True) for n in names for x in (f["name"], f["alt"])), key=lambda t: t[0])
        loose1 = max((name_score(n, x, True, True) for n in names for x in (f["name"], f["alt"])), key=lambda t: t[0])
        d = f["geom_m"].distance(pin_m) if pin_m else None
        inside = bool(pin_m and f["geom_m"].contains(pin_m))
        cands.append((f, strict, loose, d, inside, loose1))

    best = None
    def tag(m, conf, kind):
        return (m + " (complex/phase)", conf - 0.15) if kind == "complex" else (m, conf)
    # A: pin inside footprint and names agree (subset names allowed: the pin backs them up)
    for f, st, lo, d, inside, lo1 in cands:
        if inside and lo1[0] >= 80:
            m, c = tag("A pin inside + name", 0.95, lo1[1]); best = (f, m, c, lo1[0], d); break
    # B: pin within 100 m and names agree
    if not best and pin_m:
        near = sorted([c for c in cands if c[3] is not None and c[3] <= 100 and c[2][0] >= 80], key=lambda c: (-c[2][0], c[3]))
        if near:
            f, st, lo, d, _, _ = near[0]; m, c = tag("B pin near + name", 0.85, lo[1]); best = (f, m, c, lo[0], d)
    # C: name only: strict name equality, unambiguous, no contradicting pin, same phase number
    if not best:
        ranked = sorted(cands, key=lambda c: -c[1][0])
        top, second = ranked[0], ranked[1]
        far_ok = top[3] is None or top[3] <= 300
        if top[1][0] >= 92 and top[1][0] - second[1][0] >= 8 and far_ok and top[1][1] == "":
            f, st, lo, d, _, _ = top; best = (f, "C name only", 0.70, st[0], d)
    # A0 / B0: pin inside or next to an unnamed outline (most new towers are unnamed on OSM)
    if not best and pin_m:
        shared = pin_count.get((round(float(r["Latitude"]), 5), round(float(r["Longitude"]), 5)), 1) > 1
        pen = 0.10 if shared else 0.0
        unnamed = [f for f in foots if not (f["name"] or f["alt"])]
        inside_u = [f for f in unnamed if f["geom_m"].contains(pin_m)]
        if inside_u:
            f = max(inside_u, key=lambda f: f["geom_m"].area)
            best = (f, "A0 pin inside unnamed outline" + (" (shared pin)" if shared else ""), 0.75 - pen, 0, 0)
        else:
            near_u = sorted(((f["geom_m"].distance(pin_m), f) for f in unnamed), key=lambda x: x[0])
            if near_u and near_u[0][0] <= 25:
                d, f = near_u[0]
                best = (f, "B0 pin near unnamed outline" + (" (shared pin)" if shared else ""), 0.65 - pen, 0, d)
    # D: pin inside a footprint, names differ (new name on an old plot, or a phase)
    if not best and pin_m:
        ins = [c for c in cands if c[4]]
        if ins:
            f, st, lo, d, _, _ = ins[0]; best = (f, "D pin inside, name differs", 0.55, lo[0], d)
    row = {
        "project_number": pn, "registered_name": r["Registered name"], "status": r["Registry status"],
        "developer": r["Legal developer"], "units": r["Units"], "plot": r["Plot"],
        "has_pin": has_pin, "pin_check": r["Pin check"],
    }
    if best:
        f, method, conf, ns, d = best
        row.update({"footprint_id": f["fid"], "footprint_name": f["name"], "lat": f["lat"], "lng": f["lng"],
                    "gps_level": "building", "method": method, "confidence": conf,
                    "name_score": round(ns), "pin_to_footprint_m": None if d is None else round(d),
                    "pack_says": f["pack_match"]})
    elif pin:
        row.update({"lat": round(pin.y, 7), "lng": round(pin.x, 7), "gps_level": "project pin only",
                    "method": "E pin, no outline within 25 m", "confidence": 0.45})
    else:
        row.update({"gps_level": "none", "method": "unmatched", "confidence": 0.0})
    row["filed_names"] = " | ".join(sorted(names))
    rows.append(row)

links = pd.DataFrame(rows)

# ---------- sales inherit GPS ----------
h = hist.copy()
h["pn"] = h["DLD project number if exact unique area and name"]
gps = links.set_index("project_number")[["gps_level", "method", "confidence"]]
h = h.join(gps, on="pn")
h["gps_level"] = h["gps_level"].fillna("none (no project number)")

def share(df, mask):
    return round(100 * mask.sum() / len(df), 1), round(100 * df.loc[mask, "Amount AED"].sum() / df["Amount AED"].sum(), 1)

sales_build = share(h, h.gps_level == "building")
sales_any = share(h, h.gps_level.isin(["building", "project pin only"]))

# agreement with the pack's own footprint ↔ project tags (independent check)
chk = links.dropna(subset=["footprint_id"])
chk = chk[chk.pack_says.astype(str).str.len() > 0]
agree = (chk.pack_says.astype(str).str.split(r"[ ,;·]+").apply(lambda xs: xs) )
agree_n = sum(str(pn) in str(ps) for pn, ps in zip(chk.project_number, chk.pack_says))

# footprints that carry no DLD project
used = set(links.footprint_id.dropna())
unused = [f for f in foots if f["fid"] not in used]

summary = {
    "outlines_total": len(foots), "outlines_named": len(named_idx),
    "footprints_linked": len(used),
    "projects_registered": len(links),
    "projects_by_status": links.status.value_counts().to_dict(),
    "projects_by_method": links.method.value_counts().to_dict(),
    "projects_by_method_excl_cancelled": links[links.status != "Cancelled"].method.value_counts().to_dict(),
    "offplan_sales_rows": len(h),
    "sales_on_building_gps_pct_rows_value": sales_build,
    "sales_on_any_gps_pct_rows_value": sales_any,
    "pack_cross_check": {"compared": int(len(chk)), "agree": int(agree_n)},
}
links.to_csv(f"{OUT}/v2_bb_gps_dld_links.csv", index=False)
links[links.method.str.startswith(("unmatched", "E ", "D ")) & (links.status != "Cancelled")] \
    .to_csv(f"{OUT}/v2_bb_fix_list.csv", index=False)
pd.DataFrame([{k: v for k, v in f.items() if k not in ("geom", "geom_m")} for f in unused]).to_csv(f"{OUT}/v2_bb_footprints_without_dld.csv", index=False)
h.groupby(["gps_level"]).agg(rows=("Amount AED", "size"), aed=("Amount AED", "sum")).to_csv(f"{OUT}/v2_bb_sales_coverage.csv")
json.dump(summary, open(f"{OUT}/v2_bb_summary.json", "w"), indent=2, default=str)
print(json.dumps(summary, indent=2, default=str))

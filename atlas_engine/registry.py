"""Key registry: every key the engine scores, in one table, plus the DLD sales-building names joined to building keys.

registry/keys.csv         one row per key (ATL-B- building keys and ATL-P- pin keys); keys never change once given
registry/sales_names.csv  (area, DLD project no., DLD sales building name) -> building key, for building-level measures

Pin keys (a project with no building outline yet): ATL-P- + geohash 9 of the pin. If the cell is taken: geohash 10,
then -1, -2 in order added. A pin key is replaced by building keys once outlines exist (the pin row then gets
status "replaced"; the key itself is never reused).
"""
import os, json
import numpy as np
import pandas as pd

KEY_COLS = ["engine_key", "area_id", "kind", "model_id", "name", "osm_id", "lat", "lon", "key_rule", "dld_project_no",
            "dld_project_nos", "scope", "scope_note", "status", "source", "added"]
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
assert geohash(25.2073746, 55.3425225, 9) == "thrr7kg5w"

def path(B, f):
    return f"{B}/registry/{f}"

def load(B, area_id=None, active_only=True):
    K = pd.read_csv(path(B, "keys.csv"), dtype=str).fillna("")
    if area_id:
        K = K[K.area_id == area_id]
    if active_only:
        K = K[K.status == "active"]
    K["pn"] = pd.to_numeric(K.dld_project_no, errors="coerce")
    return K.reset_index(drop=True)

def sales_names(B, area_id):
    N = pd.read_csv(path(B, "sales_names.csv"), dtype=str).fillna("")
    N = N[N.area_id == area_id]
    return {(int(float(r.pn)), r.building_name_en): r.engine_key for r in N.itertuples()}

def save(B, K):
    K = K[KEY_COLS]
    assert not K.engine_key.duplicated().any(), "duplicate keys"
    K.to_csv(path(B, "keys.csv"), index=False)

# ------------------------------------------------------------------ one-time migration of the Creek and Business Bay keys
def migrate(B):
    os.makedirs(f"{B}/registry", exist_ok=True)
    today = "2026-12-05"
    # Creek Island
    C = pd.read_csv(f"{B}/out/creek/creek-island-engine-keys.csv", dtype=str).fillna("")
    kinds = pd.read_csv(f"{B}/out/creek/creek_island_keys.csv", dtype=str).fillna("").set_index("model_id")
    grp = C.model_id.map(kinds.group); grp[C.model_id == "MISC-2"] = "project"
    scope = np.where(grp != "project", "not_residential", np.where(C.dld_project_no == "", "no_project", "scored"))
    note = np.select([scope == "not_residential", scope == "no_project"],
                     ["not scored: not a residential building", "not scored: hotel, not a DLD project and no DLD sales"], "")
    kc = pd.DataFrame({"engine_key": C.engine_building_key, "area_id": "creek", "kind": "building", "model_id": C.model_id,
                       "name": C.model_id.map(kinds["name"]).fillna(""), "osm_id": C.model_id.map(kinds.osm_way).fillna(""),
                       "lat": C.key_point_lat, "lon": C.key_point_lon, "key_rule": C.key_rule, "dld_project_no": C.dld_project_no,
                       "dld_project_nos": C.dld_project_no, "scope": scope, "scope_note": note, "status": "active",
                       "source": "creek-island-engine-keys v3", "added": today})
    nc = C[(C.dld_sales_building_name != "") & (C.dld_project_no != "")]
    nc = pd.DataFrame({"area_id": "creek", "pn": nc.dld_project_no, "building_name_en": nc.dld_sales_building_name,
                       "engine_key": nc.engine_building_key})
    # Business Bay: the key's main project = its linked project with most flat sales (fixed here, as in scores v0.4)
    K = pd.read_csv(f"{B}/out/bb/business-bay-engine-keys.csv", dtype=str).fillna("")
    import sys; sys.path.insert(0, f"{B}/scripts"); from dld_tx import load_tx
    tx = load_tx(B, ("Business Bay",)); tx["pn"] = pd.to_numeric(tx.project_number, errors="coerce")
    sal = tx[tx.trans_group_en == "Sales"]
    cnt = sal.groupby("pn").size() * 1e-6 + sal[sal.property_sub_type_en.isin(["Flat", "Hotel Apartment"])].groupby("pn").size().reindex(sal.pn.unique()).fillna(0)
    def primary(v):
        ps = [int(float(x)) for x in v.split()] if v else []
        return str(max(ps, key=lambda q: cnt.get(q, 0))) if ps else ""
    pn = K.dld_project_nos.map(primary)
    kb = pd.DataFrame({"engine_key": K.engine_building_key, "area_id": "bb", "kind": "building", "model_id": K.osm_id,
                       "name": K["name"], "osm_id": K.osm_id, "lat": K.key_point_lat, "lon": K.key_point_lon, "key_rule": K.key_rule,
                       "dld_project_no": pn, "dld_project_nos": K.dld_project_nos,
                       "scope": np.where(pn != "", "scored", "unlinked"),
                       "scope_note": np.where(pn != "", "", "not scored: no DLD record linked to this building"),
                       "status": "active", "source": "business-bay-engine-keys v1", "added": today})
    sl = pd.read_csv(f"{B}/out/bb_sales_building_links.csv", dtype=str).fillna("")
    sl["osm"] = sl.outline.str.replace("^bb-", "w", regex=True)
    key_of = K.set_index("osm_id").engine_building_key
    sl = sl[sl.osm.isin(key_of.index) & (sl.pn != "")]
    nb = pd.DataFrame({"area_id": "bb", "pn": sl.pn.map(lambda v: str(int(float(v)))), "building_name_en": sl.building_name_en,
                       "engine_key": sl.osm.map(key_of)}).drop_duplicates(["pn", "building_name_en"], keep="last")
    save(B, pd.concat([kc, kb], ignore_index=True))
    pd.concat([nc, nb], ignore_index=True).to_csv(path(B, "sales_names.csv"), index=False)
    return len(kc), len(kb), len(nc) + len(nb)

# ------------------------------------------------------------------ new keys
def mint_pin(K_all, lat, lon):
    taken = set(K_all.engine_key)
    k9 = f"ATL-P-{geohash(lat, lon, 9)}"
    if k9 not in taken:
        return k9, "geohash-9 (pin)"
    k10 = f"ATL-P-{geohash(lat, lon, 10)}"
    if k10 not in taken:
        return k10, "geohash-10 (pin, shared 9-cell)"
    i = 1
    while f"{k10}-{i}" in taken:
        i += 1
    return f"{k10}-{i}", "geohash-10 + suffix (pin)"

def add_project(B, area_id, pn=None, name="", lat=None, lon=None, source="add-project", residential=None, today=None):
    """Add one project. Returns (key, message). A project already keyed in this area is not added twice."""
    K_all = pd.read_csv(path(B, "keys.csv"), dtype=str).fillna("")
    today = today or str(pd.Timestamp.today().date())
    if pn is not None:
        pn = str(int(pn))
        have = K_all[(K_all.area_id == area_id) & K_all.dld_project_nos.str.split().apply(lambda v: pn in v) & (K_all.status == "active")]
        if len(have):
            return list(have.engine_key), f"already keyed: DLD project {pn} is on {len(have)} key(s)"
    if lat is None or lon is None or pd.isna(lat) or pd.isna(lon):
        return None, "not added: a GPS pin (lat, lon) is needed for a key"
    key, rule = mint_pin(K_all, float(lat), float(lon))
    scope, note = "scored", ""
    if pn is None:
        scope, note = "no_project", "not scored: no DLD project number yet"
    elif residential is False:
        scope, note = "not_residential", "not scored: not a residential project"
    row = dict(engine_key=key, area_id=area_id, kind="pin", model_id=f"P{pn}" if pn else "", name=name, osm_id="",
               lat=f"{float(lat):.7f}", lon=f"{float(lon):.7f}", key_rule=rule, dld_project_no=pn or "", dld_project_nos=pn or "",
               scope=scope, scope_note=note, status="active", source=source, added=today)
    save(B, pd.concat([K_all, pd.DataFrame([row])], ignore_index=True))
    return key, f"added {key} ({rule})"

def add_area_pins(B, area_id, pack_dir, today=None):
    """Key every pinned project in an area pack that is not keyed yet."""
    g = json.load(open(f"{B}/{pack_dir}/project_points.geojson"))
    act = pd.read_csv(f"{B}/{pack_dir}/full/Active projects.csv", dtype=str).fillna("")
    resu = pd.to_numeric(act.set_index("DLD project number")["Registry residential units"], errors="coerce")
    added, skipped = [], []
    for f in g["features"]:
        p, (lon, lat) = f["properties"], f["geometry"]["coordinates"]
        pn = p.get("dld_project_number")
        res = resu.get(pn)
        key, msg = add_project(B, area_id, pn=pn, name=p.get("name", ""), lat=lat, lon=lon, source=f"pack pin ({pack_dir})",
                               residential=(None if pd.isna(res) else bool(res > 0)), today=today)
        (added if msg.startswith("added") else skipped).append((pn, msg))
    return added, skipped

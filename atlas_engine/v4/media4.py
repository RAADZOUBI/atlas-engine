"""Engine v4 media: photos for projects and buildings, and a logo for each developer (Raed, 12 Dec 2026).

Raed's choices: "Developer brochure photos" for projects and buildings; "Logos from their sites" for developers.
Photos: the developers' own marketing images as Raed's scrapes found them (data/v4/media, from the Mac's "Other Sources"):
  Oliva project pages (up to 8 photos a project), DXB Interact / FAM Properties hero images (the combined project list),
  Bayut building photos (Business Bay), and the Lens repo's Business Bay and JVC broker images (tools/photos, by DLD number).
  They are linked where they are hosted, not copied: fine for a private preview; the developers' permission (or our own
  photography) is needed before Atlas is sold. Each photo carries its source. Links are checked in a browser
  (data/v4/media/link_check_*.json); Oliva's images are left out since its image host stopped answering (12 Dec 2026).
Matching to DLD project numbers: by name. A name is lower-cased, "by <developer>" and anything after ":" or "(" dropped,
  punctuation and filler words (the, tower, residences, building, apartments, dubai) removed. A source project is matched
  only when its name points to exactly one engine project, or to several of which exactly one shares a word with the
  source's developer. The Lens's list is matched by DLD number directly.
Logos: the icon of each developer's own website (the DLD developer register's web page), at 128 px through Google's site
  icon service; the Desk falls back to the developer's initials when a site has no icon.
"""
import json, re, ast, hashlib, os, numpy as np, pandas as pd

B = "/home/claude/atlas-gps"
STOP = {"the", "tower", "towers", "residence", "residences", "building", "apartments", "apartment", "dubai", "at", "by", "and"}


def norm(s):
    if not s or not isinstance(s, str):
        return ""
    s = s.lower().replace("&", " and ")
    s = re.split(r"[:(]", s)[0]
    s = re.sub(r"\bby\b.*$", "", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(w for w in s.split() if w not in STOP)


def words(s):
    s = s if isinstance(s, str) else ""
    return set(re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()) - STOP - {"llc", "l", "c", "properties", "real", "estate", "development", "developments", "developers", "developer", "group", "pjsc", "p", "j", "s"}


def build(cfg, out="out/v4"):
    P = pd.read_csv(f"{B}/{out}/projects_v4.csv", usecols=["project_number", "building", "project_name", "developer", "dld_developer_no", "area", "model"])
    P["project_number"] = P.project_number.astype(int)
    idx = {}
    for pn, b in zip(P.project_number, P.building):
        n = norm(b)
        if n:
            idx.setdefault(n, set()).add(pn)
    devw = {pn: words(d) for pn, d in zip(P.project_number, P.developer)}

    def match(name, dev=None, slug=None):
        for n in (norm(name), norm((slug or "").replace("-", " "))):
            c = idx.get(n)
            if not c:
                continue
            if len(c) == 1:
                return next(iter(c))
            w = words(dev)
            hit = [pn for pn in c if w & devw.get(pn, set())]
            if len(hit) == 1:
                return hit[0]
        return None

    photos = {}
    # Link check (12 Dec 2026, data/v4/media/link_check_2026-12-12.json): Oliva's image host did not answer, and Oliva
    # scores off-plan projects itself, so its images are left out; links that failed to load are left out too.
    chk = json.load(open(f"{B}/data/v4/media/link_check_2026-12-12.json"))
    down, dead = set(chk["hosts_down"]), set(chk["dead"])

    def add(pn, urls, src):
        if pn is None:
            return
        for u in urls:
            if not (u and isinstance(u, str) and u.startswith("http")) or u in dead or u.split("/")[2] in down:
                continue
            L = photos.setdefault(int(pn), [])
            if u not in [x[0] for x in L]:
                L.append([u, src])

    M = f"{B}/data/v4/media"
    stat = {}
    o = json.load(open(f"{M}/oliva_photos_slim.json"))
    n0 = 0
    for r in o:
        dev = r.get("developer") or ""
        try:
            di = ast.literal_eval(r["developer_info"]) if isinstance(r.get("developer_info"), str) else (r.get("developer_info") or {})
            dev = dev or (di.get("name", "").split(" - ")[0])
        except Exception:
            pass
        pn = match(r.get("name"), dev, r.get("slug"))
        if pn is not None and r.get("photos"):
            add(pn, r["photos"][:6], "Oliva")
            n0 += 1
    stat["oliva_matched"] = n0
    b = json.load(open(f"{M}/bayut_buildings_slim.json"))
    n0 = 0
    for r in b:
        pn = match(r.get("building_name"), r.get("developer"))
        if pn is not None and (r.get("hero_photo_url") or r.get("photos")):
            add(pn, [r.get("hero_photo_url")] + (r.get("photos") or [])[:3], "Bayut")
            n0 += 1
    stat["bayut_matched"] = n0
    u = json.load(open(f"{M}/projects_unified_slim.json"))
    n0 = 0
    for r in u:
        pn = match(r.get("project_name"), r.get("developer") or r.get("oliva_developer"), r.get("slug"))
        if pn is not None and r.get("hero_image_url"):
            add(pn, [r["hero_image_url"]], "DXB Interact · FAM Properties" if "famproperties" in r["hero_image_url"] else "Oliva")
            n0 += 1
    stat["combined_list_matched"] = n0
    t = pd.read_csv(f"{M}/bb-jvc-sources.tsv", sep="\t", header=None, names=["area", "pn", "kind", "url"])
    t = t[t.kind == "ext"]
    for pn, url in zip(t.pn, t.url):
        if int(pn) in set(P.project_number):
            add(int(pn), [url], "broker site (" + re.sub(r"^https?://([^/]+)/.*$", r"\1", url) + ")")
    stat["lens_list"] = int(len(t))
    for k in photos:
        photos[k] = photos[k][:6]
    from atlas_engine.v4 import sites4
    sites, site_stat = sites4.build(P, match)

    # developer logos: the icon of each developer's own site
    devs = json.load(open(f"{B}/data/dld/developers_2026-12-01.json"))
    site = {}
    for d in devs:
        w = str(d.get("webpage") or "").strip().lower()
        w = re.sub(r"^https?://", "", w).split("/")[0].strip()
        w = re.sub(r"^www\d?\.", "", w)
        if re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)+", w) and "@" not in w and w not in ("none", "nan"):
            try:
                site[int(float(d["developer_number"]))] = w
            except Exception:
                pass
    D = {}
    for no, name in P.dropna(subset=["dld_developer_no"]).groupby("dld_developer_no").developer.first().items():
        no = int(no)
        dom = site.get(no)
        D[no] = [name if isinstance(name, str) else None, dom, f"https://www.google.com/s2/favicons?domain={dom}&sz=128" if dom else None]
    asof = str(cfg["data"]["complete_to"])
    doc = dict(engine="v4-preview", data_as_of=asof, published=str(pd.Timestamp.today().date()),
               what="Photos for projects and buildings and a logo for each developer, for the Desk.",
               photos_note="The developers' own marketing images as published on Bayut, DXB Interact / FAM Properties and broker sites, "
                           "linked where they are hosted; every link was checked on 12 Dec 2026 and the dead ones left out. Oliva's images "
                           "are not used (its image host did not answer). Fine for a private preview; the developers' permission, or our "
                           "own photography, is needed before Atlas is sold.",
               logos_note="The icon of each developer's own website (from the DLD developer register's web page), through Google's site "
                          "icon service. Initials where a site has no icon.",
               projects={str(k): v for k, v in sorted(photos.items())},
               developers={str(k): v for k, v in sorted(D.items())},
               sites_note=sites4.NOTE,
               sites={str(k): v for k, v in sorted(sites.items())},
               pdev={str(int(pn)): int(no) for pn, no in zip(P.project_number, P.dld_developer_no) if pd.notna(no)},
               counts=dict(projects_with_photos=len(photos), photos=sum(len(v) for v in photos.values()),
                           developers=len(D), developers_with_site=sum(1 for v in D.values() if v[1]),
                           sites=len(sites), sites_high=sum(1 for v in sites.values() if v[2] == "High"),
                           projects_with_photo_or_site=len(set(photos) | set(sites)), **stat, sites_check=site_stat))
    json.dump(doc, open(f"{B}/{out}/media_v4.json", "w"), indent=0, ensure_ascii=False)
    return doc


def publish(lens_dir, cfg):
    doc = build(cfg)
    path = os.path.join(lens_dir, "engine-media.json")
    raw = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    open(path, "wb").write(raw)
    mp = os.path.join(lens_dir, "engine-manifest.json")
    man = json.load(open(mp))
    ent = dict(file="engine-media.json", area=None, rows=len(doc["projects"]), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    man["files"] = [f for f in man["files"] if f["file"] != "engine-media.json"] + [ent]
    json.dump(man, open(mp, "w"), indent=1, ensure_ascii=False)
    return doc["counts"], ent


if __name__ == "__main__":
    import sys, yaml
    cfg = yaml.safe_load(open(f"{B}/atlas_engine/config/engine.yaml"))
    if len(sys.argv) > 1:
        print(publish(sys.argv[1], cfg))
    else:
        print(json.dumps(build(cfg)["counts"], indent=1))

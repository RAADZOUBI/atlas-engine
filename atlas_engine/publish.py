"""Publish the engine's files to the app (Atlas Lens, Desk, 3D map).

  python3 -m atlas_engine publish [--to PATH_TO_APP_REPO]

Copies the files the app reads into <app>/data/engine/ and writes engine-manifest.json beside them. The app shows
these files as written: it never computes a score. Nothing is copied unless every file passes its checks (same engine
version, same data date, not empty), so the app never mixes two runs. The git commit and push are done separately.
"""
import hashlib, json, os, shutil
import pandas as pd


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _meta(src):
    """engine version, data date and row count of one output file"""
    if src.endswith(".geojson"):
        g = json.load(open(src))
        a = g.get("atlas", {})
        return a.get("engine_version"), str(a.get("data_as_of")), len(g.get("features", [])), a.get("area")
    if src.endswith(".json"):
        j = json.load(open(src))
        return j.get("engine"), str(j.get("data_as_of")), None, None
    df = pd.read_csv(src)
    return None, None, len(df), None


def run(B, cfg, to=None, today=None):
    P = cfg["publish"]
    app = os.path.abspath(to or os.path.join(B, P["to"]))
    if not os.path.isdir(app):
        raise SystemExit(f"app repo not found: {app}")
    dest = os.path.join(app, P["dir"])
    version, data_as_of = str(cfg["version"]), str(cfg["data"]["complete_to"])
    rows, problems = [], []
    for name, rel in P["files"].items():
        src = os.path.join(B, rel)
        if not os.path.exists(src):
            problems.append(f"{name}: missing ({rel})"); continue
        v, d, n, area = _meta(src)
        if v is not None and v != version:
            problems.append(f"{name}: engine {v}, expected {version}")
        if d is not None and d != data_as_of:
            problems.append(f"{name}: data to {d}, expected {data_as_of}")
        if n == 0:
            problems.append(f"{name}: empty")
        rows.append(dict(file=name, area=area, rows=n, bytes=os.path.getsize(src), sha256=_sha(src), source=rel))
    if problems:
        print("NOT PUBLISHED:")
        for p in problems:
            print("  " + p)
        return None
    os.makedirs(dest, exist_ok=True)
    for r in rows:
        shutil.copyfile(os.path.join(B, r["source"]), os.path.join(dest, r["file"]))
    data = cfg["data"]
    man = dict(
        engine=version,
        data_as_of=data_as_of,
        sales_source=(data.get("full_exports") or [{}])[-1].get("name"),
        rents_as_of=str((data.get("rent_export") or {}).get("date")),
        developers_file=os.path.basename(data.get("developers_file", "")),
        published=str((today or pd.Timestamp.today()).date()),
        note="Written by the Atlas Engine. The app shows these files as written and computes nothing. "
             "Read dates and versions from here, not from text in the app.",
        files=[{k: r[k] for k in ("file", "area", "rows", "bytes", "sha256")} for r in rows],
    )
    json.dump(man, open(os.path.join(dest, "engine-manifest.json"), "w"), indent=1)
    print(f"published {len(rows)} files + engine-manifest.json to {dest} (engine {version}, data to {data_as_of})")
    for r in rows:
        print(f"  {r['file']:28s} {str(r['rows'] or ''):>6s} rows  {r['bytes']/1024:8.0f} KB")
    return man

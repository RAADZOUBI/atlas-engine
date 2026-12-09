"""Data store: every DLD source in one de-duplicated table, checked before anything is scored.

Sources (all in data/):
  dubai/part0-3.csv.gz    four overlapping Dubai-wide snapshots of the DLD export, complete to 20 May 2026
                          (part 0 has the header; parts 1-3 have none)
  dld_raw2/tx_may26_bb_akf.csv   Business Bay + Al Khairan First, 26 May 2026 export (each row repeated)
  dld_raw/tx_{0,4,8}.csv  8 July 2026 export, file 1 of 2 only (about half the rows)
  rent/*.csv              Ejari rent contracts extracted per area
  full exports            whole-Dubai exports listed in engine.yaml data.full_exports (the 1 Dec 2026 export, later
                          API pulls in the same columns): the newest one is the record. It wins every conflict, and an
                          older row it no longer holds (dated up to its own complete-to day) was removed by DLD
                          (a cancelled contract), so it is dropped and counted.
Output: data/store/tx.parquet, data/store/rent.parquet, data/store/manifest.json
"""
import glob, json, os
import numpy as np
import pandas as pd
from . import checks

COLS = ["transaction_id", "trans_group_en", "procedure_name_en", "instance_date", "property_type_en", "property_sub_type_en",
        "property_usage_en", "reg_type_en", "area_name_en", "building_name_en", "project_number", "rooms_en",
        "procedure_area", "actual_worth"]
SHORT = dict(zip(COLS, ["tid", "grp", "proc", "date", "ptype", "sub", "usage", "reg", "area", "bname", "pn", "rooms", "size", "price"]))
CATS = ["grp", "proc", "ptype", "sub", "usage", "reg", "area", "rooms", "src"]

def _tidy(d, src):
    d = d.rename(columns=SHORT)
    stray = int((d.grp == "trans_group_en").sum())
    d = d[d.grp != "trans_group_en"].copy()
    d["date"] = pd.to_datetime(d.date, format="%Y-%m-%d", errors="coerce")
    for c in ("pn", "size", "price"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d["src"] = src
    for c in CATS:
        d[c] = d[c].fillna("").astype("category")
    d["bname"] = d.bname.fillna("")
    return d, stray

def build(B, complete_to, out="data/store", legacy_order=False, full_exports=None):
    parts, info = [], []
    def add(d, src):
        n_raw = len(d)
        d, stray = _tidy(d, src)
        dup = int(d.tid.duplicated().sum())
        d = d.drop_duplicates("tid")
        info.append(dict(source=src, rows_read=n_raw, stray_header_rows=stray, repeated_rows=dup, rows=len(d),
                         areas=int(d.area.nunique()), first=str(d.date.min().date()), last=str(d.date.max().date()),
                         bad_dates=int(d.date.isna().sum())))
        parts.append(d)
    for i in range(4):
        f = f"{B}/data/dubai/part{i}.csv.gz"
        d = pd.read_csv(f, dtype=str, header=0 if i == 0 else None, names=None if i == 0 else COLS, low_memory=False)
        add(d, f"dubai_part{i}")
    add(pd.read_csv(f"{B}/data/dld_raw2/tx_may26_bb_akf.csv", dtype=str, low_memory=False)[COLS], "may26_bb_akf")
    add(pd.concat([pd.read_csv(f"{B}/data/dld_raw/tx_{i}.csv", dtype=str, low_memory=False)[COLS] for i in (0, 4, 8)]), "jul08_file1of2")
    fx = sorted(full_exports or [], key=lambda e: str(e["export_date"]), reverse=True) if not legacy_order else []
    for e in fx:
        files = sorted(glob.glob(f"{B}/{e['files']}"))
        if not files:
            raise FileNotFoundError(f"full export {e['name']}: no files at {e['files']}")
        add(pd.concat([pd.read_csv(f, dtype=str, low_memory=False)[COLS] for f in files]), e["name"])
    # newest snapshot first: DLD corrects rows between exports, and the newest export holds the corrected values.
    # July (8 Jul) > May area extract (26 May) > the Dubai snapshots, larger (later) first
    rank = {e["name"]: j for j, e in enumerate(fx)}          # full exports, newest first
    k = len(rank)
    rank.update({"jul08_file1of2": k, "may26_bb_akf": k + 1} if not legacy_order else {"may26_bb_akf": 0, "jul08_file1of2": 1})
    for j, s_ in enumerate(sorted([i for i in info if i["source"].startswith("dubai")], key=lambda i: -i["rows"])):
        rank[s_["source"]] = k + 2 + j
    for i in info:
        i["priority"] = rank[i["source"]]
    allp = pd.concat(parts, ignore_index=True)
    for c in CATS:
        allp[c] = allp[c].astype(str).astype("category")
    allp["_rank"] = allp.src.astype(str).map(rank)
    allp = allp.sort_values(["_rank"], kind="stable").drop(columns="_rank")
    # the same transaction in two sources should agree on price, size and date; where it does not, the newest wins
    dup = allp[allp.tid.duplicated(keep=False)]
    g = dup.groupby("tid", observed=True).agg(p=("price", "nunique"), s=("size", "nunique"), d=("date", "nunique"),
                                              area=("area", "first"))
    cf = g[(g.p > 1) | (g.s > 1) | (g.d > 1)]
    conflicts = {"total": int(len(cf)), "by_area": {str(k): int(v) for k, v in cf.area.value_counts().items() if v}}
    # coverage: each source vs the union, within its own areas and dates (up to complete_to)
    U = allp.drop_duplicates("tid")
    cov = []
    for src, d in allp.groupby("src", observed=True):
        lo, hi = d.date.min(), min(d.date.max(), complete_to)
        share = d.area.astype(str).value_counts(normalize=True)
        scope_areas = set(share.index) if len(share) > 50 else set(share[share >= 0.01].index)
        u = U[U.area.astype(str).isin(scope_areas) & U.date.between(lo, hi)]
        mine = d[d.area.astype(str).isin(scope_areas) & d.date.between(lo, hi)]
        cov.append(dict(source=src, scope=("Dubai" if len(scope_areas) > 50 else ", ".join(sorted(scope_areas)[:3])),
                        rows_in_scope=len(mine), union_rows_in_scope=len(u), coverage=round(len(mine) / max(len(u), 1), 4)))
    # rows the newest full export no longer holds (DLD removes cancelled contracts): dropped, counted
    removed = {"total": 0}
    if fx:
        newest = fx[0]["name"]; cut = pd.Timestamp(fx[0]["complete_to"])
        keep = set(allp.loc[allp.src.astype(str) == newest, "tid"])
        gone = U[~U.tid.isin(keep) & (U.date <= cut)]
        removed = {"total": int(len(gone)), "newest_export": newest,
                   "by_source": {str(k): int(v) for k, v in gone.src.astype(str).value_counts().items()},
                   "by_group": {str(k): int(v) for k, v in gone.grp.astype(str).value_counts().items()},
                   "by_year": {str(k): int(v) for k, v in gone.date.dt.year.value_counts().sort_index().items()},
                   "top_areas": {str(k): int(v) for k, v in gone.area.astype(str).value_counts().head(10).items()}}
        U = U[~U.tid.isin(set(gone.tid))]
    U = U.drop(columns=[]).reset_index(drop=True)
    U["src"] = U.src.astype(str).astype("category")
    os.makedirs(f"{B}/{out}", exist_ok=True)
    U.to_parquet(f"{B}/{out}/tx.parquet", index=False)
    man = dict(built=str(pd.Timestamp.now().round("s")), complete_to=str(complete_to.date()), rows=len(U),
               sources=info, coverage=cov, conflicting_duplicates=conflicts,
               last_date=str(U.date.max().date()), rows_after_complete_to=int((U.date > complete_to).sum()),
               removed_by_newest_export=removed)
    # rents
    R = []
    for f in sorted(set(sum([a["rents"] for a in _areas(B).values()], []))):
        r = pd.read_csv(f"{B}/{f}", dtype=str, low_memory=False,
                        usecols=["contract_id", "contract_start_date", "area_name_en", "project_number", "property_usage_en",
                                 "contract_reg_type_en", "annual_amount", "actual_area"])
        r["file"] = f; R.append(r)
    R = pd.concat(R, ignore_index=True)
    n0 = len(R); R = R.drop_duplicates("contract_id")
    R = pd.DataFrame({"cid": R.contract_id, "start": pd.to_datetime(R.contract_start_date, format="%Y-%m-%d", errors="coerce"),
                      "area": R.area_name_en.fillna("").astype("category"), "pn": pd.to_numeric(R.project_number, errors="coerce"),
                      "usage": R.property_usage_en.fillna("").astype("category"), "rtype": R.contract_reg_type_en.fillna("").astype("category"),
                      "annual": pd.to_numeric(R.annual_amount, errors="coerce"), "sqm": pd.to_numeric(R.actual_area, errors="coerce")})
    R.to_parquet(f"{B}/{out}/rent.parquet", index=False)
    man["rents"] = dict(rows_read=n0, repeated_contracts=n0 - len(R), rows=len(R),
                        by_area={k: int(v) for k, v in R.area.value_counts().items() if v > 0})
    man["checks"] = checks.check_store(man)
    json.dump(man, open(f"{B}/{out}/manifest.json", "w"), indent=1)
    return man

def _areas(B):
    import yaml
    return yaml.safe_load(open(f"{B}/atlas_engine/config/areas.yaml"))

STORE = "data/store"

def load_tx(B, areas=None, columns=None):
    filt = [("area", "in", list(areas))] if areas else None
    return pd.read_parquet(f"{B}/{STORE}/tx.parquet", filters=filt, columns=columns)

def load_rent(B, areas=None):
    R = pd.read_parquet(f"{B}/{STORE}/rent.parquet")
    return R[R.area.isin(areas)] if areas else R

def manifest(B):
    return json.load(open(f"{B}/{STORE}/manifest.json"))

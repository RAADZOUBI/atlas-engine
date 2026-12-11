"""Every Ejari rent contract in Dubai (data.dubai export of 10 Dec 2026, 11 parts, 10.8M lines) into one clean store.

Output data/v4/store/rent_all.parquet, one row per contract line (contract_id + line_number), with:
  cid line reg(1 new, 2 renew) start end annual amount nprop sqm area_id area master project_no project
  btype ptype sub rooms usage freehold tenant(0 person, 1 company or authority)
Kept: every row with a start date and an annual amount; flags decide use later (residential, single-property,
plausible rent per sq m). Repeated contract lines across parts keep the last copy (newest load).
"""
import glob, json, os, re
import numpy as np, pandas as pd

COLS = {"contract_id": "cid", "line_number": "line", "contract_reg_type_id": "reg", "contract_start_date": "start",
        "contract_end_date": "end", "annual_amount": "annual", "contract_amount": "amount", "no_of_prop": "nprop",
        "actual_area": "sqm", "area_id": "area_id", "area_name_en": "area", "master_project_en": "master",
        "project_number": "project_no", "project_name_en": "project", "ejari_bus_property_type_en": "btype",
        "ejari_property_type_en": "ptype", "ejari_property_sub_type_en": "sub", "property_usage_en": "usage",
        "is_free_hold": "freehold", "tenant_type_id": "tenant", "nearest_metro_en": "metro"}
CAT = ["area", "master", "project", "btype", "ptype", "sub", "usage", "metro"]


def rooms(sub):
    s = str(sub).lower()
    if s.startswith("studio"):
        return 0
    m = re.match(r"^(\d+)\s*bed", s)
    return int(m.group(1)) if m else -1


def build(B, src="data/v4", out="data/v4/store"):
    files = sorted(glob.glob(f"{B}/{src}/rent_contracts_*_00*.csv.gz"))
    parts, n_read = [], 0
    for f in files:
        d = pd.read_csv(f, usecols=list(COLS), low_memory=False).rename(columns=COLS)
        n_read += len(d)
        d["start"] = pd.to_datetime(d["start"], errors="coerce", format="mixed", dayfirst=False)
        d["end"] = pd.to_datetime(d["end"], errors="coerce", format="mixed", dayfirst=False)
        for c in CAT:
            d[c] = d[c].astype("category")
        for c in ("reg", "nprop", "line"):
            d[c] = pd.to_numeric(d[c], errors="coerce").astype("Int16" if c != "nprop" else "Int32")
        d["freehold"] = pd.to_numeric(d["freehold"], errors="coerce").astype("Int8")
        d["tenant"] = pd.to_numeric(d["tenant"], errors="coerce").astype("Int8")
        d["area_id"] = pd.to_numeric(d["area_id"], errors="coerce").astype("Int32")
        d["project_no"] = pd.to_numeric(d["project_no"], errors="coerce").astype("Int64")
        for c in ("annual", "amount", "sqm"):
            d[c] = pd.to_numeric(d[c], errors="coerce").astype("float32")
        d["part"] = int(re.search(r"_(\d{4})\.csv", f).group(1))
        parts.append(d)
        print(os.path.basename(f), len(d), flush=True)
    R = pd.concat(parts, ignore_index=True)
    for c in CAT:
        R[c] = R[c].astype(str).replace({"nan": None}).astype("category")
    n_all = len(R)
    R = R.sort_values("part").drop_duplicates(["cid", "line"], keep="last")
    R = R[R["start"].notna() & R["annual"].notna()].copy()
    R["rooms"] = R["sub"].astype(str).map(rooms).astype("int8")
    R["year"] = R["start"].dt.year.astype("int16")
    R["psm"] = (R["annual"] / R["sqm"].where(R["sqm"] > 5)).astype("float32")
    R["home"] = ((R["usage"] == "Residential") & R["ptype"].isin(["Flat", "Villa", "Studio", "Complex Villas", "Hotel apartments"])
                 & (R["nprop"].fillna(1) == 1)).astype(bool)
    R["ok_rent"] = R["home"] & R["psm"].between(100, 10000)
    os.makedirs(f"{B}/{out}", exist_ok=True)
    R.drop(columns=["part"]).to_parquet(f"{B}/{out}/rent_all.parquet", index=False)
    H = R[R["home"]]
    man = dict(built=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), source="Ejari rent contracts, data.dubai export of 10 Dec 2026 (11 parts)",
               lines_read=int(n_read), repeated_lines=int(n_all - len(R) - int((R['start'].isna() | R['annual'].isna()).sum())),
               rows=int(len(R)), contracts=int(R["cid"].nunique()), first=str(R["start"].min().date()), last=str(R["start"].max().date()),
               homes=int(len(H)), homes_ok_rent=int(R["ok_rent"].sum()), areas=int(R["area"].nunique()), home_areas=int(H["area"].nunique()),
               projects=int(H["project_no"].nunique()), by_year={int(k): int(v) for k, v in H.groupby("year").size().items() if k >= 2010},
               rooms={int(k): int(v) for k, v in H["rooms"].value_counts().items()},
               renew_share=round(float((H["reg"] == 2).mean()), 3), company_tenant_share=round(float((H["tenant"] == 1).mean()), 3))
    json.dump(man, open(f"{B}/{out}/rent_manifest.json", "w"), indent=1)
    return man


if __name__ == "__main__":
    import sys
    print(json.dumps(build(sys.argv[1] if len(sys.argv) > 1 else "."), indent=1))

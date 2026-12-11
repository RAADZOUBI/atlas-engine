"""Service charges per building (DLD project), from the Owners Association budgets (data.dubai, export of 22 Sep 2026).

Each budget line is AED per sq ft per year for one service category of one property group (a building or part of one).
Total charge = the sum of the per-sq-ft categories (maintenance, services, management, reserve fund, utilities,
insurance, master community, improvement, shared services, unit A/C, storage, fire); left out: lump sums (parking,
meter installation), offsets (income, adjustment) and hotel services. Residential and mixed property groups only;
totals outside 3-80 AED/sq ft are dropped as not per-sq-ft.

Matching to DLD project numbers: the budget's project id is the DLD register's project_id for most projects and the
project number for some; each candidate is kept only if its name agrees with the project's building names in the sales
data. Groups without a project ("unspecified") are matched by building name within the same area.
Output: data/v4/store/charges.parquet: project_number, budget_year, charge_aed_sqft, charge_aed_m2, groups, how
"""
import os, re, numpy as np, pandas as pd

SQFT_PER_M2 = 10.7639
PER_SQFT = {"Maintenance", "Services", "Management Services", "Reserved Fund", "Utilities Services", "Insurance", "Master Community",
            "Improvement", "Shared Services", "Unit A/C (Charges)", "Unit A/C (Sq.Ft)", "Storage Units", "Fire Related Provisions"}


def norm(s):
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    s = re.sub(r"\b(tower|towers|building|residence|residences|the|by|phase|plot|block|bldg)\b", " ", s)
    return " ".join(s.split())


def agrees(a, names):
    a = norm(a)
    if not a:
        return False
    toks = [w for w in a.split() if len(w) > 2 and not w.isdigit()] or a.split()
    return any(all(w in n for w in toks[:2]) for n in names)


def build(B, src="data/v4/oa_service_charges_2026-09-22_09-54-37_0001.csv.gz", out="data/v4/store"):
    d = pd.read_csv(f"{B}/{src}", low_memory=False)
    d["cat"] = d.service_category_name_en.astype(str).str.strip()
    d = d[d.cat.isin(PER_SQFT) & d.usage_name_en.isin(["Residential", "Mixed"])]
    g = d.groupby(["property_group_id", "budget_year"]).agg(charge=("service_cost", "sum"), project_id=("project_id", "first"),
                                                             group=("property_group_name_en", "first"), community=("master_community_name_en", "first")).reset_index()
    g = g[g.charge.between(3, 80)]
    t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["pn", "bname", "area"]).dropna(subset=["pn"])
    t["pn"] = t.pn.astype("int64")
    names = t.dropna(subset=["bname"]).groupby("pn").bname.apply(lambda s: {norm(x) for x in s.unique()[:50]})
    reg = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False)
    reg["pid"] = pd.to_numeric(reg.project_id, errors="coerce"); reg["pnum"] = pd.to_numeric(reg.project_number, errors="coerce")
    id2num = reg.dropna(subset=["pid", "pnum"]).drop_duplicates("pid").set_index(reg.dropna(subset=["pid", "pnum"]).drop_duplicates("pid").pid.astype("int64")).pnum.astype("int64")
    oa_name = d.groupby("project_id").project_name.first()
    pick = {}
    for pid in g.project_id.dropna().unique():
        pid = int(pid)
        if pid == -1:
            continue
        nm = oa_name.get(pid, "")
        for cand, how in ((id2num.get(pid), "project id"), (pid, "project number")):
            if cand is not None and cand in names.index and agrees(nm, names[cand]):
                pick[pid] = (int(cand), how)
                break
    g["pn"] = g.project_id.map(lambda x: pick.get(int(x), (None, None))[0] if pd.notna(x) else None)
    g["how"] = g.project_id.map(lambda x: pick.get(int(x), (None, None))[1] if pd.notna(x) else None)
    # unspecified groups: building name within the sales data, unique match only
    bn = t.dropna(subset=["bname"]).assign(n=lambda x: x.bname.map(norm)).drop_duplicates(["n", "pn"])
    uniq = bn.groupby("n").pn.agg(lambda s: s.iloc[0] if s.nunique() == 1 else None).dropna()
    miss = g.pn.isna()
    first_part = g.loc[miss, "group"].astype(str).str.split(" - ").str[0].map(norm)
    g.loc[miss, "pn"] = first_part.map(uniq)
    g.loc[miss & g.pn.notna(), "how"] = "building name"
    m = g.dropna(subset=["pn"]).copy()
    m["pn"] = m.pn.astype("int64")
    c = m.groupby(["pn", "budget_year"]).agg(charge_aed_sqft=("charge", "median"), groups=("charge", "size"), how=("how", "first")).reset_index()
    c["charge_aed_m2"] = c.charge_aed_sqft * SQFT_PER_M2
    c = c.rename(columns={"pn": "project_number"})
    os.makedirs(f"{B}/{out}", exist_ok=True)
    c.to_parquet(f"{B}/{out}/charges.parquet", index=False)
    latest = c.sort_values("budget_year").drop_duplicates("project_number", keep="last")
    return c, dict(groups=int(g.property_group_id.nunique()), groups_matched=int(m.property_group_id.nunique()),
                   projects=int(latest.project_number.nunique()), by_how=latest.how.value_counts().to_dict(),
                   median_aed_sqft=round(float(latest.charge_aed_sqft.median()), 2),
                   latest_years=latest.budget_year.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    import json, sys
    print(json.dumps(build(sys.argv[1] if len(sys.argv) > 1 else ".")[1], indent=1, default=str))

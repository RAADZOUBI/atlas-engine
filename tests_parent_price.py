"""Which parent prices a new launch best? Same launches as the replay test; actual = median AED/sq m of its first 6 months."""
import sys; sys.path.insert(0, ".")
import numpy as np, pandas as pd, json
from atlas_engine import store, run
cfg, areas = run.load_cfg("."); dc = cfg["data"]
X = pd.read_csv("out/replay_new_projects.csv"); X = X.dropna(subset=["actual_ppsm_6m"])
t = store.load_tx(".", columns=["grp", "proc", "ptype", "sub", "reg", "area", "pn", "date", "price", "size"])
for c in ("grp", "proc", "ptype", "sub", "reg", "area"):
    t[c] = t[c].astype(str)
F = t[(t.grp == "Sales") & t.proc.isin(dc["sales_procedures"]) & (t.ptype == "Unit") & t["sub"].isin(dc["residential_sub_types"]) & (t.reg == "Off-Plan Properties")].copy()
F["ppsm"] = F.price / F["size"]; F = F[F["size"].between(*dc["size_sqm"]) & (F.price >= dc["min_price_aed"]) & F.ppsm.between(*dc["ppsm_aed"])]
p = pd.read_csv("data/dld/projects.csv", dtype=str, low_memory=False).fillna(""); p["pn"] = pd.to_numeric(p.project_number, errors="coerce")
dev = p.dropna(subset=["pn"]).drop_duplicates("pn").set_index("pn").developer_number.replace("", np.nan)
F["dev"] = F.pn.map(dev)
AREA = {"bb": "Business Bay", "jvc": "Al Barsha South Fourth", "creek": "Al Khairan First"}
rows = []
for _, r in X.iterrows():
    as_of = pd.Timestamp(r.quarter[:4] + "-" + str(3 * int(r.quarter[-1]) - 2) + "-01") - pd.Timedelta(days=1)
    W = F[(F.date > as_of - pd.Timedelta(days=365)) & (F.date <= as_of) & (F.pn != r.pn)]
    W90 = W[W.date > as_of - pd.Timedelta(days=90)]
    a = W[W.area == AREA[r.area]]; a90 = W90[W90.area == AREA[r.area]]
    d_ = dev.get(float(r.pn))
    da = a[a.dev == d_] if pd.notna(d_) else a.iloc[0:0]
    dd = W[W.dev == d_] if pd.notna(d_) else W.iloc[0:0]
    amed = W.groupby("area").ppsm.median()
    prem = (dd.ppsm / dd.area.map(amed)).median() if len(dd) >= 10 else np.nan
    A90, A365 = a90.ppsm.median(), a.ppsm.median()
    D = da.ppsm.median() if len(da) >= 10 else np.nan
    k = 20; Ds = (len(da) * D + k * A90) / (len(da) + k) if len(da) >= 10 else np.nan
    rows.append(dict(area=r.area, pn=r.pn, actual=r.actual_ppsm_6m, A90=A90, A365=A365, D_area=D, D_shrunk_to_A90=Ds,
                     prem_x_A90=prem * A90 if pd.notna(prem) else np.nan, engine=r.inherited_ppsm, n_dev_area=len(da), n_dev=len(dd)))
R = pd.DataFrame(rows)
def chain(*cols):
    v = R[cols[0]].copy()
    for c in cols[1:]:
        v = v.fillna(R[c])
    return v
R["chain_D_prem_A90"] = chain("D_area", "prem_x_A90", "A90")
R["chain_prem_A90"] = chain("prem_x_A90", "A90")
R["chain_Ds_prem_A90"] = chain("D_shrunk_to_A90", "prem_x_A90", "A90")
out = {}
for c in ["engine", "A90", "A365", "chain_D_prem_A90", "chain_prem_A90", "chain_Ds_prem_A90"]:
    e = (R[c] / R.actual - 1).abs()
    out[c] = dict(n=int(e.notna().sum()), median_abs_err=round(e.median(), 3), within_15=round((e <= 0.15).mean(), 3),
                  rank_corr=round(R[[c, "actual"]].corr("spearman").iloc[0, 1], 3))
print(json.dumps(out, indent=1)); R.to_csv("out/replay_parent_price.csv", index=False)

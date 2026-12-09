"""Atlas Engine v2 — first scoring run (v0) on Creek Island.

Follows the Atlas Engine v2 spec (5 Dec 2026). Peers = the 22 island residential projects and their buildings.
Data: DLD open data export of 8 July 2026 (sales, gifts, mortgages) and Ejari rents; as-of = last DLD sale date.
Every weight below is a starting value except the agreed ones (Market Atlas 45/30/25, Gravity 35/40/25, Gravity <= 30% of Alpha).
Signals that cannot be computed from this data are pending and lower the score's coverage (and so its confidence).

Usage: python3 -I engine_v0.py <atlas_gps_dir> <creek|bb>
"""
import sys, json
import numpy as np
import pandas as pd

B = sys.argv[1]
RUN_DATE = pd.Timestamp("2026-12-05")
VERSION = "2.0.0-draft v0.4"
CFG = {
    "shrink_k": 20, "half_life_days": {"dld": 180, "ejari": 365}, "low_below": 40, "pending_below": 20,
    "market": {"asset": 0.45, "pulse": 0.30, "alpha": 0.25},                  # agreed
    "gravity": {"mass": 0.35, "velocity": 0.40, "resistance": 0.25},         # agreed
    "alpha": {"gravity_gap": 0.10, "fair_value_gap": 0.58, "yield_vs_peers": 0.32},   # Gravity 10% until it passes a backtest (cap 30%)
    "asset": {"price_level": 0.60, "value_growth_3y": 0.40},
    "pulse_activity_pseudo_quarters": 5,
    "pulse": {"activity": 0.70, "price_change": 0.30},                     # set by the Pulse backtest, 5 Dec 2026
    "timing": {"buy_alpha_min": 6.0, "buy_pulse_min": 5.0, "wait_pulse_below": 4.0},
    "zones": [(8, "On Fire"), (6, "Hot"), (4, "Warm"), (2, "Cold"), (0, "Dead")],
}
K_ = CFG["shrink_k"]

# ---------- data ----------
AREA = sys.argv[2] if len(sys.argv) > 2 else "creek"
CONF = {"creek": dict(dld_area="Al Khairan First", pack="creek", out="out/creek/creek-island-scores.csv", prefix="out/creek/creek_engine_v0"),
        "bb": dict(dld_area="Business Bay", pack="bb", out="out/bb/business-bay-scores.csv", prefix="out/bb/bb_engine_v0")}[AREA]
sys.path.insert(0, f"{B}/scripts"); from dld_tx import load_tx, COMPLETE_TO
tx = load_tx(B, (CONF["dld_area"],))
tx["pn"] = pd.to_numeric(tx.project_number, errors="coerce")
tx["date"] = pd.to_datetime(tx.instance_date, errors="coerce")
if AREA == "creek":
    K = pd.read_csv(f"{B}/out/creek/creek-island-engine-keys.csv", dtype=str).fillna("")
    kinds = pd.read_csv(f"{B}/out/creek/creek_island_keys.csv", dtype=str).fillna("").set_index("model_id")
    K["group"] = K.model_id.map(kinds.group); K.loc[K.model_id == "MISC-2", "group"] = "project"
    K["pn"] = pd.to_numeric(K.dld_project_no, errors="coerce")
    NAME_MAP = {(int(r.pn), r.dld_sales_building_name): r.engine_building_key for r in K.itertuples()
                if r.dld_sales_building_name and pd.notna(r.pn)}
    K["name"] = ""
else:
    K = pd.read_csv(f"{B}/out/bb/business-bay-engine-keys.csv", dtype=str).fillna("")
    sl = pd.read_csv(f"{B}/out/bb_sales_building_links.csv", dtype=str).fillna("")
    sl["osm"] = sl.outline.str.replace("^bb-", "w", regex=True)
    key_of = K.set_index("osm_id").engine_building_key
    sl = sl[sl.osm.isin(key_of.index) & (sl.pn != "")]
    NAME_MAP = {(int(float(r.pn)), r.building_name_en): key_of[r.osm] for r in sl.itertuples()}
    sal = tx[tx.trans_group_en == "Sales"]
    cnt = sal.groupby("pn").size() * 1e-6 + sal[sal.property_sub_type_en.isin(["Flat", "Hotel Apartment"])].groupby("pn").size().reindex(sal.pn.unique()).fillna(0)
    MAIN_TYPE = sal.groupby("pn").property_sub_type_en.agg(lambda v: v.replace("", np.nan).dropna().mode().iat[0] if v.replace("", np.nan).notna().any() else "")
    def primary(v):                                   # the key's main project: the linked project with most sales
        ps = [int(float(x)) for x in v.split()] if v else []
        return max(ps, key=lambda q: cnt.get(q, 0)) if ps else np.nan
    K["pn"] = K.dld_project_nos.map(primary)
    K["dld_project_no"] = K.pn.map(lambda q: str(int(q)) if pd.notna(q) else "")
    K["group"] = np.where(K.pn.notna(), "project", "other")
    K["model_id"] = K.osm_id
ISL = sorted(K.pn.dropna().astype(int).unique())
if AREA == "creek":
    MAIN_TYPE = pd.Series(dtype=str)
akf = tx[tx.area_name_en == CONF["dld_area"]]
KEEP = {"Sell", "Sell - Pre registration", "Delayed Sell", "Sale On Payment Plan"}
S = akf[(akf.trans_group_en == "Sales") & akf.procedure_name_en.isin(KEEP) & (akf.property_type_en == "Unit")
        & akf.property_sub_type_en.isin(["Flat", "Hotel Apartment"])].copy()
S["size"] = pd.to_numeric(S.procedure_area, errors="coerce"); S["price"] = pd.to_numeric(S.actual_worth, errors="coerce")
S = S.dropna(subset=["date", "size", "price"]); S["ppsm"] = S.price / S["size"]
S = S[S["size"].between(15, 2000) & (S.price >= 100_000) & S.ppsm.between(2_000, 150_000)]
AS_OF = COMPLETE_TO                      # last day the transactions are complete; later rows are a partial export
S = S[S.date <= AS_OF]
AGE = (RUN_DATE - AS_OF).days
FRESH = {k: 0.5 ** (AGE / v) for k, v in CFG["half_life_days"].items()}

# time index: Al Khairan First residential, 3-month rolling monthly median AED/sq m
S["month"] = S.date.dt.to_period("M")
I = S.groupby("month").ppsm.median().sort_index().rolling(3, min_periods=1).median()
ref = I.loc[(AS_OF - pd.offsets.MonthBegin(1)).to_period("M")]           # last full month before as-of
S["adj"] = S.ppsm * ref / S.month.map(I)
S = S[S.pn.isin(ISL)]
tx = tx[tx.date <= AS_OF]
G = tx[(tx.trans_group_en == "Gifts") & tx.pn.isin(ISL)]
Mo = tx[(tx.trans_group_en == "Mortgages") & tx.pn.isin(ISL)]
SA = tx[(tx.trans_group_en == "Sales") & tx.pn.isin(ISL)]                  # all sales, for rates

R = pd.read_csv(f"{B}/data/rent/rent_bb_akf.csv", dtype=str, low_memory=False).fillna("").drop_duplicates("contract_id")
R["pn"] = pd.to_numeric(R.project_number, errors="coerce")
R = R[R.pn.isin(ISL) & (R.property_usage_en == "Residential")].copy()
R["start"] = pd.to_datetime(R.contract_start_date, errors="coerce")
R["psm"] = pd.to_numeric(R.annual_amount, errors="coerce") / pd.to_numeric(R.actual_area, errors="coerce")
R = R[(R.start <= AS_OF) & R.psm.between(100, 10_000)]

def win(df, col, a, b):                       # rows with a <= days before as-of < b
    d = (AS_OF - df[col]).dt.days
    return df[(d >= a) & (d < b)]

def pct(s):                                    # percentile in peers -> 0..1, NaN stays NaN
    return (s.rank(method="average") - 0.5) / s.notna().sum()

def shrink(x, n, parent):
    return np.where(np.isnan(x), parent, (n * np.nan_to_num(x) + K_ * parent) / (n + K_))

# ---------- measures per project and per DLD sales building name ----------
def measures(df, key):
    y12, d90, prev = win(df, "date", 0, 365), win(df, "date", 0, 90), win(df, "date", 90, 365)
    out = pd.DataFrame({
        "n12": y12.groupby(key).size(), "p12": y12.groupby(key).adj.median(),
        "n90": d90.groupby(key).size(), "p90_raw": d90.groupby(key).ppsm.median(),
        "pprev_raw": prev.groupby(key).ppsm.median(), "n_prev": prev.groupby(key).size()})
    return out.fillna({"n12": 0, "n90": 0, "n_prev": 0})

proj = measures(S, "pn").reindex(ISL)
S["ekey"] = [NAME_MAP.get((int(q), n)) for q, n in zip(S.pn, S.building_name_en)]
bld = measures(S.dropna(subset=["ekey"]), "ekey")
isl_p12 = win(S, "date", 0, 365).adj.median()
isl_ratio = len(win(S, "date", 0, 90)) / (len(win(S, "date", 0, 365)) / 4)
isl_mom = win(S, "date", 0, 90).ppsm.median() / win(S, "date", 90, 365).ppsm.median() - 1

proj["p12_s"] = shrink(proj.p12.values, proj.n12.values, isl_p12)
proj["mom"] = proj.p90_raw / proj.pprev_raw - 1
proj["mom_s"] = shrink(proj.mom.values, proj.n90.values, isl_mom)
c = CFG["pulse_activity_pseudo_quarters"]
proj["act_s"] = (proj.n90 + c * isl_ratio) / (proj.n12 / 4 + c)

# value growth, 3 years (raw AED/sq m, last 12 months vs the 12 months ending 3 years earlier)
y_now = win(S, "date", 0, 365).groupby("pn").ppsm.agg(["median", "size"])
y_old = win(S, "date", 3 * 365, 4 * 365).groupby("pn").ppsm.agg(["median", "size"])
g3 = (y_now["median"] / y_old["median"]) ** (1 / 3) - 1
proj["growth3"] = g3.where((y_now["size"] >= 5) & (y_old["size"] >= 5))

# rents (project): new contracts' median AED/sq m, momentum, yield; renewal share
new = R[R.contract_reg_type_en == "New"]
r90, rprev, r12 = win(new, "start", 0, 90), win(new, "start", 90, 365), win(new, "start", 0, 365)
rm = (r90.groupby("pn").psm.median() / rprev.groupby("pn").psm.median() - 1)
proj["rent_mom"] = rm.where((r90.groupby("pn").size() >= 5) & (rprev.groupby("pn").size() >= 5))
proj["rent_n12"] = r12.groupby("pn").size()
rent12 = r12.groupby("pn").psm.median().where(r12.groupby("pn").size() >= 5)
p12_raw = win(S, "date", 0, 365).groupby("pn").ppsm.median()
proj["yield"] = rent12 / p12_raw
r24 = win(R, "start", 0, 730)
ren = r24.groupby("pn").contract_reg_type_en.agg(lambda x: (x == "Renew").sum() / len(x) if len(x) >= 20 else np.nan)
proj["renewal"] = ren

# Gravity signals (project)
proj["gift_rate"] = (G.groupby("pn").size() / SA.groupby("pn").size()).reindex(ISL).fillna(0)
m24, s24 = win(Mo, "date", 0, 730).groupby("pn").size(), win(SA, "date", 0, 730).groupby("pn").size()
proj["mortgage_share"] = (m24 / s24).reindex(ISL).fillna(0).where(s24.reindex(ISL) >= 10)
n_prev12 = win(S, "date", 365, 730).groupby("pn").size()
p_prev12 = win(S, "date", 365, 730).groupby("pn").ppsm.median()
form = np.log((proj.n12 + 1) / (n_prev12.reindex(ISL).fillna(0) + 1)) - np.log(p12_raw / p_prev12)
proj["formation"] = form.where(n_prev12.reindex(ISL).fillna(0) >= 10)
yr = S.groupby([S.pn, S.date.dt.year]).ppsm.agg(["median", "size"])
def res(pn):
    try:
        a, b = yr.loc[(pn, 2019)], yr.loc[(pn, 2020)]
    except KeyError:
        return np.nan
    return b["median"] / a["median"] - 1 if a["size"] >= 10 and b["size"] >= 10 else np.nan
proj["resist_2020"] = [res(p) for p in ISL]
proj["n24"] = s24.reindex(ISL).fillna(0)

# ---------- engine scores, project level ----------
def combine(parts, weights):
    """weighted mean of present parts (0..1); returns score 0..10 and coverage 0..1"""
    w = np.array(weights, float); P = np.vstack(parts).T
    have = ~np.isnan(P)
    cov = (have * w).sum(1) / w.sum()
    val = np.where(have.any(1), np.nansum(np.nan_to_num(P) * w * have, 1) / np.maximum((have * w).sum(1), 1e-9), np.nan)
    return 10 * val, cov

samp = lambda n: n / (n + K_)
# a shrunk estimate also carries its parent's K_ pseudo-records, so its sample term counts them
samp_shrunk = lambda n: (n + K_) / (n + 2 * K_)
gw = CFG["gravity"]
mass, cov_m = combine([pct(proj.gift_rate).values, pct(proj.renewal).values, np.full(len(ISL), np.nan)], [1, 1, 1])
vel, cov_v = combine([pct(proj.formation).values, pct(proj.mortgage_share).values], [1, 1])
resi, cov_r = combine([pct(proj.resist_2020).values], [1])
dims = np.vstack([mass, vel, resi]) / 10
grav, _ = combine(list(dims), [gw["mass"], gw["velocity"], gw["resistance"]])
cov_g = gw["mass"] * cov_m + gw["velocity"] * cov_v + gw["resistance"] * cov_r
proj["gravity"] = grav
proj["gravity_conf"] = 100 * cov_g * samp(proj.n24.values) * FRESH["dld"]

# Alpha: Gravity Gap (capped at 30%), yield vs peers; fair-value gap pending (no asking prices)
gap = ((pct(proj.gravity) - pct(proj.p12_s)) + 1) / 2
aw = CFG["alpha"]
y_p = pct(proj["yield"]).values
alpha_val = np.where(np.isnan(gap), np.nan, aw["gravity_gap"] * gap) + np.where(np.isnan(y_p), np.nan, (1 - aw["gravity_gap"]) * y_p)
# fair-value gap (beta): developer list prices vs the engine's fair value, off-plan projects with stock left
fv = pd.read_csv(f"{B}/out/alpha_fair_value_gap_offplan.csv"); fv = fv[fv.status == "ok"].drop_duplicates("dld_project_no")
proj["fv_gap"] = fv.set_index("dld_project_no").fair_value_gap_pct.reindex(ISL)
fv_p = pct(proj.fv_gap).values
nong = np.vstack([fv_p, y_p]).T; wn = np.array([aw["fair_value_gap"], aw["yield_vs_peers"]]); hv = ~np.isnan(nong)
nong_val = np.where(hv.any(1), (np.nan_to_num(nong) * wn * hv).sum(1) / np.maximum((wn * hv).sum(1), 1e-9), np.nan)
alpha_val = np.where(np.isnan(gap), nong_val, aw["gravity_gap"] * gap + (1 - aw["gravity_gap"]) * nong_val)
proj["alpha"] = 10 * alpha_val
cov_a = (aw["gravity_gap"] * ~np.isnan(gap.values) + aw["fair_value_gap"] * ~np.isnan(fv_p) + aw["yield_vs_peers"] * ~np.isnan(y_p)) / sum(aw.values())
n_a = np.where(proj.rent_n12.notna(), np.minimum(proj.n12.values, proj.rent_n12.fillna(0).values), proj.n12.values)
proj["alpha_conf"] = 100 * cov_a * samp(n_a) * FRESH["dld"]

# ---------- Risk v1 (project level) ----------
import risk_v1
d_r, off_r, mon_r, model_r = risk_v1.load(B, AS_OF)
insp = pd.read_csv(f"{B}/data/{CONF['pack']}/full/Inspections.csv", dtype=str)
insp["pn"] = pd.to_numeric(insp.project_number, errors="coerce"); insp["date"] = pd.to_datetime(insp.inspection_date, errors="coerce")
insp["pct"] = pd.to_numeric(insp.completion_pct, errors="coerce")
act = pd.read_csv(f"{B}/data/{CONF['pack']}/full/Active projects.csv", dtype=str).fillna("")
act["pn"] = pd.to_numeric(act["DLD project number"], errors="coerce")
filed = pd.to_datetime(act.set_index("pn")["Filed handover"], errors="coerce")
RISK = {}
for pn in ISL:
    if pn in d_r.index and pd.notna(d_r.loc[pn, "handover"]):
        RISK[pn] = ("Low", f"handed over (first ready-home sale {d_r.loc[pn, 'handover'].date()})")
    elif pn in d_r.index and pd.notna(d_r.loc[pn, "launch"]):
        lvl, prob = risk_v1.level(risk_v1.features(pn, d_r, off_r, mon_r, d_r.loc[pn, "launch"] + pd.Timedelta(days=365)), model_r)
        sev, why = risk_v1.severe(insp[insp.pn == pn][["date", "pct"]], filed.get(pn, pd.NaT), RUN_DATE)
        RISK[pn] = ("Severe" if sev else lvl, (why + "; " if why else "") + f"scored one year after launch: {prob:.0%} chance of a late handover")
    else:
        RISK[pn] = ("", "pending: no off-plan launch in the DLD data")

# ---------- rows: one per building key ----------
rows = []
for _, k in K.iterrows():
    row = dict(engine_building_key=k.engine_building_key, model_id=k.model_id, dld_project_no=k.dld_project_no)
    if k.group != "project":
        row["notes"] = "not scored: not a residential building" if AREA == "creek" else "not scored: no DLD record linked to this building"
        rows.append(row); continue
    if np.isnan(k.pn):
        row["notes"] = "not scored: hotel, not a DLD project and no DLD sales"; rows.append(row); continue
    p = proj.loc[int(k.pn)]
    if not (p.n12 > 0):                               # no flat sales in the project in 12 months: nothing to score from
        mt = MAIN_TYPE.get(int(k.pn), "")
        row["notes"] = ("not scored: its DLD project had no flat or hotel-apartment sales in the 12 months to the as-of date"
                        + (f" (DLD units here are mostly: {mt.lower()})" if mt and mt not in ("Flat", "Hotel Apartment") else ""))
        rows.append(row); continue
    own = k.engine_building_key in bld.index and bld.loc[k.engine_building_key, "n12"] > 0
    from_project = ["Alpha", "Gravity"]
    if own:
        b = bld.loc[k.engine_building_key]
        n12, n90 = b.n12, b.n90
        price = float(shrink(np.array([b.p12]), np.array([n12]), p.p12_s)[0])
        mom = b.p90_raw / b.pprev_raw - 1 if b.n90 > 0 and b.n_prev > 0 else np.nan
        mom = float(shrink(np.array([mom]), np.array([n90]), p.mom_s)[0])
        act = (n90 + c * p.act_s) / (n12 / 4 + c)
    else:
        n12, price, mom, act = p.n12, p.p12_s, p.mom_s, p.act_s
        from_project = ["Asset", "Pulse", "Alpha", "Gravity"]
    under_construction = False
    row.update(dict(_price=price, _growth=p.growth3, _act=act, _mom=mom, _rent_mom=p.rent_mom, _n12=n12,
                    _uc=under_construction, gravity_raw=p.gravity, gravity_conf=p.gravity_conf,
                    alpha_raw=p.alpha, alpha_conf=p.alpha_conf, _from=from_project, _own=own))
    rows.append(row)
X = pd.DataFrame(rows)
sc = X[X._price.notna()].copy()

aw2 = CFG["asset"]
asset, cov_as = combine([pct(sc._price).values, pct(sc._growth).values], [aw2["price_level"], aw2["value_growth_3y"]])
sc["asset_raw"] = asset
sc["asset_conf"] = 100 * cov_as * samp_shrunk(sc._n12.values) * FRESH["dld"]
# Pulse: sales activity 70%, price change 30% (rent change and off-plan sell-through dropped by the backtest)
pw = CFG["pulse"]
pulse, cov_pu = combine([pct(sc._act).values, pct(sc._mom).values], [pw["activity"], pw["price_change"]])
present, applicable = cov_pu, 1.0
sc["pulse_raw"] = pulse
sc["pulse_conf"] = 100 * (present / applicable) * samp_shrunk(sc._n12.values) * FRESH["dld"]
mw = CFG["market"]
parts = np.vstack([sc.asset_raw, sc.pulse_raw, sc.alpha_raw]).T
wts = np.array([mw["asset"], mw["pulse"], mw["alpha"]])
have = ~np.isnan(parts)
sc["market_raw"] = (np.nan_to_num(parts) * wts * have).sum(1) / (wts * have).sum(1)
sc["market_conf"] = (np.vstack([sc.asset_conf, sc.pulse_conf, sc.alpha_conf.fillna(0)]).T * wts).sum(1)

def zone(v):
    return next(z for lo, z in CFG["zones"] if v >= lo) if not np.isnan(v) else ""

def timing(r):
    t = CFG["timing"]
    if r.market_conf < CFG["pending_below"] or r.pulse_conf < CFG["pending_below"]:
        return "pending"
    alpha_shown = r.alpha_conf >= CFG["pending_below"]          # Buy needs an Alpha we are willing to show
    if alpha_shown and r.alpha_raw >= t["buy_alpha_min"] and r.pulse_raw >= t["buy_pulse_min"]:
        return "Buy"
    if r.pulse_raw < t["wait_pulse_below"] and r._mom < 0:
        return "Wait"
    return "Hold"
sc["timing"] = sc.apply(timing, axis=1)
NOT_SCORED = X.set_index("engine_building_key")["notes"].dropna().to_dict()
X = X.drop(columns=[c for c in X.columns if c in sc.columns and c not in ("engine_building_key",)], errors="ignore").merge(
    sc, on="engine_building_key", how="left", suffixes=("", "_sc"))

KK = K.set_index("engine_building_key")
out = pd.DataFrame({"engine_building_key": X.engine_building_key, "model_id": X.engine_building_key.map(KK.model_id),
                    "dld_project_no": X.engine_building_key.map(KK.dld_project_no)})
if AREA == "bb":
    out.insert(2, "name", X.engine_building_key.map(KK["name"]))
    out.insert(4, "all_dld_project_nos", X.engine_building_key.map(KK.dld_project_nos))
for s_ in ["market", "asset", "pulse", "alpha", "gravity"]:
    v, cf = X[f"{s_}_raw"].astype(float), X[f"{s_}_conf"].astype(float)
    nm = "market_atlas" if s_ == "market" else s_
    out[nm] = np.where(cf >= CFG["pending_below"], v.round(1), np.nan)
    out[f"{nm}_conf_pct"] = cf.round(0).astype("Int64")
out["pulse_zone"] = [zone(v) if cf >= CFG["pending_below"] else "" for v, cf in zip(X.pulse_raw.astype(float), X.pulse_conf.astype(float))]
out["timing"] = X.timing.fillna("")
out["risk"] = [RISK.get(int(p), ("", ""))[0] if pd.notna(p) and p != "" else "" for p in pd.to_numeric(out.dld_project_no, errors="coerce").fillna(-1).astype(int).where(lambda v: v > 0)]
out["risk_note"] = [RISK.get(int(p), ("", ""))[1] if pd.notna(p) else "" for p in pd.to_numeric(out.dld_project_no, errors="coerce")]

def note(r):
    if r.engine_building_key in NOT_SCORED:
        return NOT_SCORED[r.engine_building_key]
    f = r["_from"] if isinstance(r["_from"], list) else []
    msg = ("no flat or hotel-apartment sales under this building's name in the 12 months to the as-of date: all scores are its project's, repeated on each of its buildings"
           if len(f) == 4 else "Alpha, Gravity and Risk are project scores, repeated on each of the project's buildings")
    pend = [n for n in ["market_atlas", "asset", "pulse", "alpha", "gravity"] if pd.isna(out.loc[r.name, n]) and pd.notna(out.loc[r.name, n + "_conf_pct"])]
    if pend:
        msg += "; pending (confidence under 20%): " + ", ".join(p.replace("_", " ") for p in pend)
    return msg
out["notes"] = X.apply(note, axis=1)
out["data_as_of"] = AS_OF.date().isoformat()
out["run_date"] = RUN_DATE.date().isoformat()
out["engine_version"] = VERSION
out.to_csv(f"{B}/{CONF['out']}", index=False)

log = proj.reset_index().rename(columns={"index": "dld_project_no"})
log.to_csv(f"{B}/{CONF['prefix']}_project_signals.csv", index=False)
summ = {"as_of": str(AS_OF.date()), "age_days": AGE, "freshness": FRESH, "rows": len(out),
        "scored": int(out.market_atlas_conf_pct.notna().sum()),
        "market_atlas_shown": int(out.market_atlas.notna().sum()),
        "timing": out.timing.value_counts().to_dict(),
        "conf_median": {c_: float(out[c_].median()) for c_ in out.columns if c_.endswith("_conf_pct")},
        "signal_coverage_projects": {c_: int(proj[c_].notna().sum()) for c_ in
                                     ["growth3", "rent_mom", "yield", "renewal", "mortgage_share", "formation", "resist_2020"]}}
json.dump(summ, open(f"{B}/{CONF['prefix']}_summary.json", "w"), indent=1, default=str)
print(json.dumps(summ, indent=1, default=str))

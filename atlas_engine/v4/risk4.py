"""Engine v4 Risk: facts, not a forecast, next to every Return; and the Atlas Rating from Return, capped by late handover.

Why facts: studies/risk_2026-12-11 tested ten building and area signals on the 2014-2020 fall (purchases made 2014-2018).
None picked the buildings that lost money in both halves of the fall; Low, Medium and High levels lost money 51%, 49% and
53% of the time. The Return score itself caught losers best (2014-2016 purchases). So Risk is shown as facts a buyer can
weigh, and only one fact, a handover already late, changes the rating (the rule agreed on 5 Dec 2026).

Facts per project (as of the data date):
  late handover   off-plan projects not yet handed over (no ready sale since launch, not finished in the register):
                  months past the filed handover date and % built, from the DLD project register (its own date shown).
                  Severe: 6+ months past while under 90% built. High: 6+ months past, 90%+ built.
  past fall       how far the area's same-building price index fell in 2014-2021, peak to trough, and the building's own
                  fall when it sold in 5+ of those years, with the middle area's fall for comparison (history, not a forecast).
  supply          homes under construction in the area per completed home (DLD project register; handover = first ready
                  sale), with Dubai's figure for comparison. Projects launched after the register's date are not counted.
  developer       projects handed over, projects being built now, how many of those are late, and the median price change
                  of earlier projects from launch-year off-plan price to the first year of ready sales.
Rating: return_score / 10 on the agreed bands (AAA 9+ ... C under 4), so it reads as the project's place among its own
group (ready against ready, off-plan against off-plan); capped at BBB by High and at B by Severe; Low confidence is marked.
"""
import json, os, numpy as np, pandas as pd

ORDER = ["AAA", "AA", "A", "BBB", "BB", "B", "C"]


def _band(x, bands):
    for k in ORDER:
        if x >= bands[k]:
            return k
    return "C"


def _worst_fall(s):
    s = s.dropna()
    if len(s) < 2:
        return np.nan
    i = np.concatenate([[0.0], s.cumsum().values])
    return float(1 - np.exp(-np.max(np.maximum.accumulate(i) - i)))


def build(B, cfg, out="out/v4"):
    asof = pd.Timestamp(cfg["data"]["complete_to"])
    rc, rk = cfg["rating"], cfg["risk"]
    P = pd.read_csv(f"{B}/{out}/return_projects.csv")
    P["project_number"] = P.project_number.astype("int64")

    t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "ptype", "usage", "date", "price", "size", "pn", "area", "reg"])
    t = t[(t.date >= "2003-01-01") & (t.date <= asof)]
    S = t[(t.usage == "Residential") & (t.grp == "Sales") & t.ptype.isin(["Unit", "Villa"]) & t.pn.notna()].copy()
    S["ppsm"] = S.price / S["size"]
    S = S[S.ppsm.between(1500, 150000)]
    S["year"] = S.date.dt.year
    S["area"] = S.area.astype(str).str.strip().str.lower()
    S["pn"] = S.pn.astype("int64")
    S["off"] = S.reg.astype(str) == "Off-Plan Properties"

    reg = pd.read_csv(f"{B}/" + cfg["data"].get("projects_register_v4", "data/dld/projects.csv"), dtype=str, low_memory=False)
    reg["pn"] = pd.to_numeric(reg.project_number, errors="coerce")
    reg = reg.dropna(subset=["pn"]).drop_duplicates("pn")
    reg["pn"] = reg.pn.astype("int64")
    reg = reg.set_index("pn")
    reg_date = pd.to_datetime(reg.load_timestamp, errors="coerce").max().normalize()
    units = pd.to_numeric(reg.no_of_units, errors="coerce").fillna(0) + pd.to_numeric(reg.no_of_villas, errors="coerce").fillna(0)
    started = pd.to_datetime(reg.project_start_date, errors="coerce")
    filed = pd.to_datetime(reg.project_end_date, errors="coerce")
    pct = pd.to_numeric(reg.percent_completed, errors="coerce")
    dev = reg.developer_number
    reg_area = reg.area_name_en.astype(str).str.strip().str.lower()

    first_off = S[S.off].groupby("pn").date.min()
    first_ready = S[~S.off].groupby("pn").date.min()
    handover = first_ready[first_ready > first_off.reindex(first_ready.index).fillna(pd.Timestamp("1900-01-01"))]
    handed = set(first_ready.index) | set(reg.index[reg.project_status == "FINISHED"])

    # ---- late handover (facts from the register)
    live = reg.index[~reg.index.isin(handed) & reg.project_status.isin(["ACTIVE", "PENDING", "NOT_STARTED", "CONDITIONAL_ACTIVATING", "FRIEZED"])]
    months_past = ((asof - filed.reindex(live)).dt.days / 30.44).clip(lower=0)
    late = pd.DataFrame({"months_past_filed": months_past.round(1), "pct_built": pct.reindex(live)})
    m6 = late.months_past_filed >= rk["severe_handover_months"]
    late["late_flag"] = np.where(m6 & (late.pct_built < rk["severe_handover_max_pct"]), "Severe", np.where(m6, "High", ""))

    # ---- past fall 2014-2021 (same-building index)
    ps = S.groupby(["pn", "year"]).ppsm.agg(["median", "size"])
    ps = ps[ps["size"] >= 5]["median"].reset_index()
    ps.columns = ["pn", "year", "sp"]
    d = ps.merge(ps.assign(year=ps.year + 1).rename(columns={"sp": "sp0"}), on=["pn", "year"])
    d["dl"] = np.log(d.sp / d.sp0)
    d = d[d.dl.abs() < 1.0]
    area_of = S.groupby("pn").area.agg(lambda s: s.mode().iat[0])
    d["area"] = d.pn.map(area_of)
    W = list(range(2014, 2022))                      # yearly changes into 2014..2021: the 2013 level to the 2021 level
    Dd = d.groupby("year").dl.median().reindex(W)
    Lg = d[d.year.isin(W)].groupby(["area", "year"]).dl.agg(["median", "size"])
    L = Lg[Lg["size"] >= 3]["median"].unstack().reindex(columns=W)
    area_fall = {a: _worst_fall(r.fillna(Dd)) for a, r in L.iterrows() if r.notna().sum() >= 5}
    typical_fall = float(np.median(list(area_fall.values())))   # the middle area's fall (a Dubai-wide median of changes understates it)
    own = d[d.year.isin(W)].pivot(index="pn", columns="year", values="dl").reindex(columns=W)
    bld_fall = {}
    for pn, r in own.iterrows():
        if r.notna().sum() >= 5:
            a = area_of.get(pn)
            fill = L.loc[a] if a in L.index else Dd
            bld_fall[pn] = _worst_fall(r.fillna(fill).fillna(Dd))

    # ---- supply now
    done = handover[handover <= asof].index.union(reg.index[reg.project_status == "FINISHED"])
    uc = units[(started <= asof) & ~units.index.isin(done) & ~reg.project_status.isin(["FINISHED"])]
    cu = units[units.index.isin(done)]
    uc_a, cu_a = uc.groupby(reg_area).sum(), cu.groupby(reg_area).sum()
    dubai_pipe = float(uc.sum() / cu.sum())

    # ---- developer record
    first_off_y = first_off + pd.DateOffset(years=1)
    a_ = S[S.off].merge(first_off_y.rename("lim"), left_on="pn", right_index=True)
    a_ = a_[a_.date < a_.lim].groupby("pn").ppsm.agg(["median", "size"])
    h1 = handover + pd.DateOffset(years=1)
    b_ = S[~S.off].merge(pd.DataFrame({"h": handover, "lim": h1}), left_on="pn", right_index=True)
    b_ = b_[(b_.date >= b_.h) & (b_.date < b_.lim)].groupby("pn").ppsm.agg(["median", "size"])
    U = a_.join(b_, lsuffix="_off", rsuffix="_rdy", how="inner")
    U = U[(U.size_off >= 5) & (U.size_rdy >= 5)]
    U["uplift"] = np.expm1(np.log(U.median_rdy / U.median_off))
    U["dev"] = dev.reindex(U.index)
    hand_dev = pd.Series(1, index=done).groupby(dev.reindex(done)).sum()
    live_dev = pd.Series(1, index=uc.index).groupby(dev.reindex(uc.index)).sum()
    late_dev = late[late.late_flag != ""].assign(dev=dev.reindex(late.index)).groupby("dev").size()
    up_dev = U.groupby("dev").uplift.agg(["median", "size"])

    # ---- attach
    pn = P.project_number
    P["dld_developer_no"] = pn.map(dev)
    lt = late.reindex(pn.values)
    lt.index = P.index
    is_off = P.model == "off-plan"
    P["months_past_filed_handover"] = lt.months_past_filed.where(is_off)
    P["pct_built"] = lt.pct_built.where(is_off)
    P["late_flag"] = lt.late_flag.where(is_off).fillna("")
    P["area_fall_2014_21"] = P.area.map(area_fall)
    P["building_fall_2014_21"] = pn.map(bld_fall)
    P["typical_area_fall_2014_21"] = round(typical_fall, 4)
    P["area_homes_building"] = P.area.map(uc_a).fillna(0).astype(int)
    P["area_homes_done"] = P.area.map(cu_a).fillna(0).astype(int)
    P["area_supply_ratio"] = (P.area_homes_building / P.area_homes_done.where(P.area_homes_done >= 200)).round(2)
    P["dubai_supply_ratio"] = round(dubai_pipe, 2)
    dv = P.dld_developer_no
    P["dev_handed_over"] = dv.map(hand_dev).fillna(0).astype(int).where(dv.notna())
    P["dev_building_now"] = dv.map(live_dev).fillna(0).astype(int).where(dv.notna())
    P["dev_late_now"] = dv.map(late_dev).fillna(0).astype(int).where(dv.notna())
    P["dev_launch_to_handover_median"] = dv.map(up_dev["median"]).round(3)
    P["dev_launch_to_handover_n"] = dv.map(up_dev["size"]).fillna(0).astype(int).where(dv.notna())

    # ---- rating
    base = [(_band(s / 10, rc["bands"]) if pd.notna(s) else "") for s in P.return_score]
    rating, capped = [], []
    for b, f in zip(base, P.late_flag):
        cap = rc["cap"].get(f) if f else None
        if b and cap and ORDER.index(b) < ORDER.index(cap):
            rating.append(cap)
            capped.append(f"{b} capped at {cap}: handover {f.lower()} late")
        else:
            rating.append(b)
            capped.append("")
    P["rating_before_cap"], P["rating"], P["rating_capped"] = base, rating, capped
    P["rating_note"] = np.where(P.confidence == "Low", "low confidence", "")

    cols = ["project_number", "building", "project_name", "area", "developer", "model", "status", "handover", "return_score",
            "edge_3y", "edge_low", "edge_high", "confidence", "rating", "rating_before_cap", "rating_capped", "rating_note",
            "late_flag", "months_past_filed_handover", "pct_built", "area_fall_2014_21", "building_fall_2014_21",
            "typical_area_fall_2014_21", "area_homes_building", "area_homes_done", "area_supply_ratio", "dubai_supply_ratio",
            "dld_developer_no", "dev_handed_over", "dev_building_now", "dev_late_now", "dev_launch_to_handover_median",
            "dev_launch_to_handover_n"]
    R = P[cols].sort_values(["model", "return_score"], ascending=[False, False])
    R.to_csv(f"{B}/{out}/rated_projects.csv", index=False, float_format="%.4f")
    summ = dict(
        as_of=str(asof.date()), register_date=str(reg_date.date()), projects=len(R),
        rating={m: R[R.model == m].rating.value_counts().reindex(ORDER).fillna(0).astype(int).to_dict() for m in ("ready", "off-plan")},
        capped=int((R.rating_capped != "").sum()),
        late_flag=R[R.model == "off-plan"].late_flag.replace("", "none").value_counts().to_dict(),
        with_area_fall=int(R.area_fall_2014_21.notna().sum()), with_building_fall=int(R.building_fall_2014_21.notna().sum()),
        typical_area_fall_2014_21=round(typical_fall, 3), dubai_supply_ratio=round(dubai_pipe, 2),
        with_developer=int(R.dld_developer_no.notna().sum()),
        register_file=cfg["data"].get("projects_register_v4", "data/dld/projects.csv"),
        register_note=(json.load(open(f"{B}/{out}/register_summary.json"))["note"]
                       if "projects_register_v4" in cfg["data"] and os.path.exists(f"{B}/{out}/register_summary.json") else ""),
        study="studies/risk_2026-12-11.json (the Risk score failed its test; Risk is shown as facts)")
    json.dump(summ, open(f"{B}/{out}/rated_summary.json", "w"), indent=1, default=str)
    return R, summ


if __name__ == "__main__":
    import sys, yaml
    B = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/atlas-gps"
    R, s = build(B, yaml.safe_load(open(f"{B}/atlas_engine/config/engine.yaml")))
    print(json.dumps(s, indent=1, default=str))

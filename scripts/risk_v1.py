"""Atlas Engine v2 — Risk v1 (set by the Risk backtest, 5 Dec 2026).

Scored levels Low / Medium / High from a logistic model fitted on 2010–2016 Dubai launches:
  new developer (no project handed over yet), first-year sales vs units, the area's pipeline (projects launched in the
  last 3 years and not handed over vs projects handed over) and the Dubai price trend over the past year, all measured
  one year after launch. Severe is set only on direct evidence from construction inspections:
  filed handover passed while unfinished, progress flat for 6 months, or the current pace finishing more than 12 months
  after the filed handover.
"""
import json
import numpy as np
import pandas as pd

def load(B, as_of):
    t = pd.read_pickle(f"{B}/data/dubai/tx_dubai_may26.pkl")
    t = t[t.trans_group_en == "Sales"].copy()
    t["date"] = pd.to_datetime(t.instance_date, errors="coerce"); t["pn"] = pd.to_numeric(t.project_number, errors="coerce")
    t = t.dropna(subset=["pn", "date"]); t = t[t.date <= as_of]
    t["area"] = t.area_name_en.str.strip().str.lower()
    off, rdy = t[t.reg_type_en == "Off-Plan Properties"], t[t.reg_type_en == "Existing Properties"]
    d = pd.DataFrame({"first": t.groupby("pn").date.min(), "launch": off.groupby("pn").date.min(),
                      "handover": rdy.groupby("pn").date.min(), "area": t.groupby("pn").area.agg(lambda x: x.mode()[0])})
    p = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False).fillna("")
    p["pn"] = pd.to_numeric(p.project_number, errors="coerce"); p = p.dropna(subset=["pn"]).drop_duplicates("pn").set_index("pn")
    d["dev"] = p.developer_number.reindex(d.index).replace("", np.nan)
    d["units"] = pd.to_numeric(p.no_of_units.reindex(d.index), errors="coerce")
    res = t[t.property_usage_en == "Residential"].copy()
    res["ppsm"] = pd.to_numeric(res.actual_worth, errors="coerce") / pd.to_numeric(res.procedure_area, errors="coerce")
    res = res[res.ppsm.between(1_500, 150_000)]
    mon = res.groupby(res.date.dt.to_period("M")).ppsm.median().rolling(3, min_periods=1).median()
    model = json.load(open(f"{B}/out/backtest_risk.json"))["model"]
    return d, off, mon, model

def features(pn, d, off, mon, T):
    r = d.loc[pn]; known = d[d.launch < T]
    dev_hist = known[(known.dev == r.dev) & (known.index != pn)] if pd.notna(r.dev) else known.iloc[0:0]
    y1 = off[(off.pn == pn) & (off.date < T)].shape[0]
    a = known[known.area == r.area]
    pipeline = ((a.launch >= T - pd.Timedelta(days=3 * 365)) & (a.handover.isna() | (a.handover > T))).sum()
    m0, m1 = mon.get((T - pd.Timedelta(days=365)).to_period("M"), np.nan), mon.get(T.to_period("M") - 1, np.nan)
    return {"dev_new": float((dev_hist.handover < T).sum() == 0),
            "absorb": y1 / r.units if r.units and r.units > 0 else np.nan,
            "pipeline_ratio": pipeline / ((a.handover < T).sum() + 1),
            "market_trend": m1 / m0 - 1 if m0 else np.nan}

def level(f, model):
    z = [((f[k] if pd.notna(f[k]) else model["median_fill"][k]) - model["mean"][k]) / model["sd"][k] for k in model["features"]]
    p = 1 / (1 + np.exp(-(model["weights"][0] + np.dot(model["weights"][1:], z))))
    c1, c2 = model["level_cuts"]
    return ("Low" if p < c1 else "Medium" if p < c2 else "High"), float(p)

def severe(insp, filed_handover, as_of):
    """direct evidence from inspections (date, completion_pct) and the filed handover date"""
    if insp is None or insp.empty:
        return False, ""
    i = insp.sort_values("date"); last = i.iloc[-1]
    if last.pct >= 100:
        return False, "construction 100%"
    if pd.notna(filed_handover) and filed_handover < as_of:
        return True, f"filed handover {filed_handover.date()} passed at {last.pct:.0f}%"
    old = i[i.date <= last.date - pd.Timedelta(days=180)]
    if len(old) and last.pct - old.iloc[-1].pct < 1:
        return True, f"progress flat for 6 months at {last.pct:.0f}%"
    prev = i[i.date <= last.date - pd.Timedelta(days=90)]
    if len(prev):
        rate = (last.pct - prev.iloc[-1].pct) / max((last.date - prev.iloc[-1].date).days, 1)
        if rate > 0 and pd.notna(filed_handover):
            finish = last.date + pd.Timedelta(days=(100 - last.pct) / rate)
            if finish > filed_handover + pd.Timedelta(days=365):
                return True, f"current pace finishes {finish.date()}, over a year after the filed handover"
            return False, f"{last.pct:.0f}% on {last.date.date()}; current pace finishes about {finish:%b %Y} (filed {filed_handover:%b %Y})"
    return False, f"{last.pct:.0f}% on {last.date.date()}"

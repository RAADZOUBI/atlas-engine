"""Gravity v2 study: split Gravity into Money and People, back-test each signal and composite across Dubai.

Panel: the Forward panel (project x quarter end, 2011 onward, target = the project's flat price change over the next
12 months). Signals are rebuilt here from DLD sales, mortgages and gifts known at each quarter end.
Measure: rank correlation of the signal with the target against its area (target minus the area's median target at
that date), averaged per year; years positive; top tenth minus bottom tenth (points).
"""
import numpy as np, pandas as pd, json, sys
B = "/home/claude/atlas-gps"
P = pd.read_parquet(f"{B}/data/cache/forward_panel.parquet")
P["T"] = pd.to_datetime(P["T"])
t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "proc", "date", "reg", "pn", "rooms", "price", "usage"])
t = t[t.pn.notna() & (t.usage == "Residential")].copy()
t["m"] = t.date.dt.to_period("M")
S = t[t.grp == "Sales"]
fam = S.rooms.isin(["2 B/R", "3 B/R", "4 B/R", "5 B/R", "6 B/R", "PENTHOUSE"])
known_rooms = S.rooms.isin(["Studio", "1 B/R", "Single Room"]) | fam
monthly = pd.DataFrame({
    "sales": S.groupby(["pn", "m"]).size(),
    "value": S.groupby(["pn", "m"]).price.sum(),
    "ready": S[S.reg == "Existing Properties"].groupby(["pn", "m"]).size(),
    "fam": S[fam].groupby(["pn", "m"]).size(),
    "rooms_known": S[known_rooms].groupby(["pn", "m"]).size(),
    "mort": t[t.grp == "Mortgages"].groupby(["pn", "m"]).size(),
    "gift": t[t.grp == "Gifts"].groupby(["pn", "m"]).size(),
}).fillna(0)
# rolling sums by project at every month
months = pd.period_range("2008-01", "2026-11", freq="M")
roll = {}
for pn, g in monthly.groupby(level=0):
    g = g.droplevel(0).reindex(months, fill_value=0)
    roll[pn] = pd.concat({"r12": g.rolling(12, min_periods=1).sum(), "r24": g.rolling(24, min_periods=1).sum(),
                          "p12": g.shift(12).rolling(12, min_periods=1).sum()}, axis=1)
R = pd.concat(roll, names=["pn", "m"])

def at(T):
    m = pd.Timestamp(T).to_period("M")
    return R.xs(m, level="m") if m in R.index.get_level_values("m") else None

rows = []
for T, g in P.groupby("T"):
    r = at(T)
    if r is None:
        continue
    r = r.reindex(g.pn.values)
    d = g[["pn", "area_l", "target", "units", "mom_12m", "activity", "sell_through", "mortgage_share", "area_renew_share"]].copy()
    d["T"] = T
    v12, v0 = r[("r12", "value")].values, r[("p12", "value")].values
    n12, n0 = r[("r12", "sales")].values, r[("p12", "sales")].values
    with np.errstate(divide="ignore", invalid="ignore"):
        # Money: deal flow
        d["m_value_growth"] = np.where((v0 > 0) & (n0 >= 10), np.log(np.maximum(v12, 1) / v0), np.nan)
        d["m_count_growth"] = np.where(n0 >= 10, np.log((n12 + 1) / (n0 + 1)), np.nan)
        d["m_activity"] = g.activity.values
        d["m_momentum"] = g.mom_12m.values
        # People: commitment
        s24 = r[("r24", "sales")].values
        d["p_mortgage"] = np.where(s24 >= 10, r[("r24", "mort")].values / s24, np.nan)
        d["p_gift"] = np.where(s24 >= 10, r[("r24", "gift")].values / s24, np.nan)
        rk = r[("r24", "rooms_known")].values
        d["p_family"] = np.where(rk >= 10, r[("r24", "fam")].values / rk, np.nan)
        u = g.units.values
        d["p_turnover"] = np.where((u >= 20) & (g.yrs_since_handover.values >= 1), r[("r12", "ready")].values / u, np.nan)  # Flip
    rows.append(d)
D = pd.concat(rows, ignore_index=True)
D = D[D.target.notna()].copy()
D["tva"] = D.target - D.groupby(["T", "area_l"]).target.transform("median")
D["year"] = D["T"].dt.year
pct = lambda s: s.groupby(D["T"]).rank(pct=True)
D["money"] = pd.concat([pct(D[c]) for c in ["m_value_growth", "m_count_growth", "m_activity"]], axis=1).mean(axis=1)
D["people_keep"] = pd.concat([pct(D.p_mortgage), pct(D.p_gift), pct(D.p_family), 1 - pct(D.p_turnover)], axis=1).mean(axis=1)
D["people_flip"] = pct(D.p_turnover)

def evaluate(col, sign=1):
    out = []
    for y, g in D.groupby("year"):
        x = g[[col, "tva", "T"]].dropna()
        if len(x) < 100:
            continue
        rc = x.groupby("T").apply(lambda h: (sign * h[col]).rank().corr(h.tva.rank()) if len(h) >= 30 else np.nan).mean()
        q = x.groupby("T").apply(lambda h: h[sign * h[col] >= (sign * h[col]).quantile(0.9)].tva.mean() -
                                            h[sign * h[col] <= (sign * h[col]).quantile(0.1)].tva.mean()).mean()
        out.append(dict(year=y, n=len(x), rank=rc, top_minus_bottom_pts=100 * q))
    o = pd.DataFrame(out)
    return dict(signal=col, years=len(o), positive_years=int((o["rank"] > 0).sum()), mean_rank=round(o["rank"].mean(), 3),
                recent3_rank=round(o[o.year >= o.year.max() - 2]["rank"].mean(), 3),
                top_minus_bottom_pts=round(o.top_minus_bottom_pts.mean(), 1), by_year=o.round(3).to_dict("records"))

res = [evaluate(c) for c in ["m_value_growth", "m_count_growth", "m_activity", "m_momentum", "money",
                             "p_mortgage", "p_gift", "p_family", "people_keep", "area_renew_share"]]
res.append(dict(evaluate("p_turnover"), signal="p_turnover (Flip)"))
for r in res:
    print(f"{r['signal']:22s} years {r['years']:2d}  positive {r['positive_years']:2d}  mean rank {r['mean_rank']:+.3f}  "
          f"last 3 yrs {r['recent3_rank']:+.3f}  top-bottom tenth {r['top_minus_bottom_pts']:+.1f} pts")
# hold in a down year: 2020 (T = 2019-12-31) and the 2026 dip (T = 2025-09-30)
for T in ["2019-12-31", "2025-09-30"]:
    g = D[D["T"] == pd.Timestamp(T)]
    print(f"\nnext 12 months from {T}: n={len(g)}, median change {100*g.target.median():.1f}%")
    for c in ["people_keep", "money", "p_mortgage", "p_gift", "p_family", "p_turnover"]:
        x = g[[c, "tva", "target"]].dropna()
        if len(x) < 30:
            continue
        hi, lo = x[x[c] >= x[c].quantile(0.7)], x[x[c] <= x[c].quantile(0.3)]
        print(f"  {c:14s} rank {x[c].rank().corr(x.tva.rank()):+.3f}   top 30% {100*hi.target.median():+.1f}%  bottom 30% {100*lo.target.median():+.1f}%  (n {len(x)})")
json.dump(res, open("/home/claude/study/gravity_split.json", "w"), indent=1, default=str)
D.to_parquet("/home/claude/study/gravity_panel.parquet")

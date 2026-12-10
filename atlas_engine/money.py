"""Money Gravity v1 and the money map (10 Dec 2026): where the money goes.

Money Gravity, per area, from the DLD transactions (the parts that passed their tests, studies/money_ideas_2026-12-10 and
studies/money_types_2026-12-10):
  family transfers  gifts (property handed within families) per finished home, last 2 years
  family share      family homes' share of the area's home sales value, last 2 years: flats of 2 bedrooms or more and
                    villas, against studios and 1-bedroom flats
  family pull       the area's growth in Dubai's family-home money minus its growth in Dubai's investor-unit money
                    (its share of each, last 2 years against the 2 before)
Each is ranked among the areas read; Money = the mean of the three ranks, ranked again (0-100).
Watched, not in the score (they were close but did not pass): land purchases (value, last 2 years against the 2 before) and
the price ripple (neighbours' same-building price change last year, weighted by 1 / (distance² + 1 km²) within 15 km).
Gravity = the mean of the Money, People and Life ranks, ranked again (studies/gravity_full_2026-12-10: equal thirds +0.21,
right 6 of 6 years 2018-2023 over 3 years; the learned phase switch did worse and is not used).

The money map: home sales value by home type, for Dubai by year and for each area this year and last (same months).
"""
import json, os
import numpy as np
import pandas as pd

TYPES = [("studio", "Studios"), ("1br", "1-bedroom flats"), ("2br", "2-bedroom flats"), ("3br", "3-bedroom-plus flats"),
         ("villa", "Villas and townhouses"), ("other_home", "Homes, type not recorded"), ("land", "Land"), ("building", "Whole buildings")]


def _tx(B, end):
    t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "ptype", "usage", "date", "price", "area", "rooms", "size"])
    t = t[(t.date >= "2004-01-01") & (t.date <= end)].copy()
    t["year"] = t.date.dt.year
    t["area"] = t.area.str.strip().str.lower()
    return t


def _homes(t):
    H = t[(t.grp == "Sales") & (t.usage == "Residential") & t.ptype.isin(["Unit", "Villa"])].copy()
    rm = H.rooms.astype(str).str.strip()
    H["fam"] = ((H.ptype == "Unit") & (rm.str.match(r"^[2-9] B/R$") | (rm == "PENTHOUSE"))) | (H.ptype == "Villa")
    H["inv"] = (H.ptype == "Unit") & rm.isin(["Studio", "1 B/R"])
    return H


def signals(B, end, idx, homes):
    """the parts of Money Gravity and the watched signals for every (area, year) in idx; homes = finished homes (same index)"""
    t = _tx(B, end)
    H = _homes(t)
    gs = lambda s: s.reindex(idx).fillna(0)
    two = lambda s: gs(s) + gs(s).groupby(level=0).shift(1).fillna(0)
    prev = lambda s: s.groupby(level=0).shift(2).fillna(0) + s.groupby(level=0).shift(3).fillna(0)
    out = pd.DataFrame(index=idx)
    gifts = t[(t.grp == "Gifts") & (t.usage == "Residential")].groupby(["area", "year"]).size()
    out["gifts_2y"] = two(gifts)
    out["gifts_per_home"] = (out.gifts_2y / homes).where(homes >= 200)
    fv = H[H.fam].groupby(["area", "year"]).price.sum() / 1e6
    iv = H[H.inv].groupby(["area", "year"]).price.sum() / 1e6
    F2, I2 = two(fv), two(iv)
    out["family_aed_m_2y"], out["investor_aed_m_2y"] = F2, I2
    out["family_share"] = (F2 / (F2 + I2)).where((F2 + I2) > 20)
    def share_growth(v):
        s = gs(v)
        a, b = s + s.groupby(level=0).shift(1).fillna(0), prev(s)
        ta, tb = a.groupby(level=1).transform("sum"), b.groupby(level=1).transform("sum")
        return np.log((a / ta + 1e-5) / (b / tb + 1e-5)).where((a + b) > 10)
    out["family_growth"], out["investor_growth"] = share_growth(fv), share_growth(iv)
    out["family_pull"] = out.family_growth - out.investor_growth
    land = t[(t.grp == "Sales") & (t.ptype == "Land")].groupby(["area", "year"]).price.sum() / 1e6
    s = gs(land)
    a, b = s + s.groupby(level=0).shift(1).fillna(0), prev(s)
    out["land_aed_m_2y"] = a
    out["land_growth"] = np.log((a + 1) / (b + 1))
    return out


def ripple(B, momentum, year):
    """neighbours' same-building price change last year, distance-weighted; momentum: Series by area for that year"""
    from . import life
    pts = life.area_points(B)
    pts["area"] = pts.area.str.strip().str.lower()
    C = pts.groupby("area").apply(lambda g: pd.Series({"lat": np.average(g.lat, weights=g.w), "lon": np.average(g.lon, weights=g.w)}),
                                  include_groups=False)
    areas = sorted(set(momentum.index) & set(C.index))
    la, lo = C.loc[areas, "lat"].values, C.loc[areas, "lon"].values
    D = np.hypot((la[:, None] - la[None, :]) * 111.2, (lo[:, None] - lo[None, :]) * 101.0)
    W = np.where((D > 0) & (D <= 15), 1 / (D ** 2 + 1), 0.0)
    m = momentum.reindex(areas)
    ok = m.notna().values
    num, den = W[:, ok] @ m.values[ok], W[:, ok].sum(axis=1)
    return pd.Series(np.where(den > 0, num / np.where(den > 0, den, 1), np.nan), index=areas)


def money_map(B, end, names, areas_read):
    """home sales value by type: Dubai by year (the current year to the data date, with last year's same months), and each
    area this year against the same months last year"""
    end = pd.Timestamp(end)
    raw = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["area"]).area.astype(str).str.strip()
    names = {**raw.groupby(raw.str.lower()).agg(lambda v: v.value_counts().index[0]).to_dict(), **names}
    t = _tx(B, end)
    S = t[t.grp == "Sales"].copy()
    H = _homes(t)
    rm = S.rooms.astype(str).str.strip()
    res_home = (S.usage == "Residential") & S.ptype.isin(["Unit", "Villa"])
    S["type"] = np.select([res_home & (S.ptype == "Unit") & (rm == "Studio"), res_home & (S.ptype == "Unit") & (rm == "1 B/R"),
                           res_home & (S.ptype == "Unit") & (rm == "2 B/R"),
                           res_home & (S.ptype == "Unit") & (rm.str.match(r"^[3-9] B/R$") | (rm == "PENTHOUSE")),
                           res_home & (S.ptype == "Villa"), res_home, S.ptype == "Land", S.ptype == "Building"],
                          [k for k, _ in TYPES], "")
    S = S[S.type != ""]
    doy = end.dayofyear
    same = S.date.dt.dayofyear <= doy
    yrs = list(range(2014, end.year + 1))
    dub = []
    for y in yrs:
        g = S[S.year == y]
        v = (g.groupby("type").price.sum() / 1e9).reindex([k for k, _ in TYPES]).fillna(0)
        n = g.groupby("type").size().reindex([k for k, _ in TYPES]).fillna(0)
        dub.append(dict(year=y, to_date=str(end.date()) if y == end.year else None, aed_bn={k: round(float(v[k]), 2) for k in v.index},
                        sales={k: int(n[k]) for k in n.index}, total_aed_bn=round(float(v.sum()), 1)))
    cy, py = S[S.year == end.year], S[(S.year == end.year - 1) & same]
    def by_area(g):
        return (g.groupby(["area", "type"]).price.sum() / 1e6).unstack(fill_value=0).reindex(columns=[k for k, _ in TYPES], fill_value=0)
    A, P = by_area(cy), by_area(py)
    rows = []
    for a in A.index:
        cur, pre = A.loc[a], P.loc[a] if a in P.index else pd.Series(0.0, index=A.columns)
        tot, ptot = float(cur.sum()), float(pre.sum())
        if tot < 50:                                      # areas with AED 50m+ of sales this year
            continue
        fam = float(cur[["2br", "3br", "villa"]].sum()); inv = float(cur[["studio", "1br"]].sum())
        pfam = float(pre[["2br", "3br", "villa"]].sum()); pinv = float(pre[["studio", "1br"]].sum())
        rows.append(dict(area=names.get(a, a), read=a in areas_read, aed_m={k: round(float(cur[k]), 1) for k in cur.index},
                         total_aed_m=round(tot, 1), last_year_same_months_aed_m=round(ptot, 1),
                         change_pct=round(100 * (tot / ptot - 1), 1) if ptot > 0 else None,
                         family_aed_m=round(fam, 1), investor_aed_m=round(inv, 1),
                         family_change_aed_m=round(fam - pfam, 1), investor_change_aed_m=round(inv - pinv, 1),
                         family_share_pct=round(100 * fam / (fam + inv), 1) if fam + inv > 0 else None))
    rows.sort(key=lambda r: -r["total_aed_m"])
    tops = lambda k, n=10: [r["area"] for r in sorted(rows, key=lambda r: -(r[k] or 0))[:n]]
    lows = lambda k, n=10: [r["area"] for r in sorted(rows, key=lambda r: (r[k] or 0))[:n]]
    return dict(types=[dict(key=k, name=n) for k, n in TYPES], dubai=dub, this_year=end.year,
                months=f"1 Jan to {end.strftime('%-d %b')}", areas=rows,
                movers=dict(family_gain=tops("family_change_aed_m"), investor_gain=tops("investor_change_aed_m"),
                            family_loss=lows("family_change_aed_m")),
                notes=["Home sales value from DLD's registered sales (off-plan and ready), land and whole-building sales; mortgages and "
                       "gifts are not sales and are left out.",
                       "Villas include townhouses: DLD marks only a few hundred sales as townhouses.",
                       "Homes with no bedroom count are mostly villas and plots sold as homes; they are kept apart.",
                       f"This year runs to {end.date()}; each area is compared with the same months last year."])

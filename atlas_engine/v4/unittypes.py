"""Engine v4 unit types: studio, 1-bed, 2-bed, 3-bed and larger inside each building (flats only), as of the data date.

Tested in studies/unit_types_2026-12-11 (signs fixed before the run): inside a building the types move together in price.
The best and worst type typically differ by about 5% over 2 years, and nothing tested (Dubai-wide type pattern, a type
cheaper than usual against its building, a type's rent yield) predicted which way in all three test years. So every type
carries its building's price outlook, Return score and rating, and the type differences shown are measured facts:
  price      sales in 12 months, median AED per m2, size and price; fewer than 3 sales: the building's price per m2 times
             the type's ratio to it, borrowed in order from the building's own last 3 years (3+ sales of the type), the
             area (10+ sales of the type in 12 months), then Dubai; marked estimated, with each step's usual error
  rent       the type's gross yield = the building's yield (already pulled to its area) times a type factor:
             (n x own factor + 10 x area factor) / (n + 10), n = the type's new leases naming the building in 12 months;
             own factor = (type rent / type price) / (building rent / building price); area factor the same for the area
             (Dubai's when the area has under 10 leases of the type)
  net yield  gross yield less the building's service charge per m2 over the type's price per m2
  rent part  3 years of net yield: the type's rent share of a 3-year Return (price part = the building's)
  value      paid against fair for the type's flats valued in 12 months (the engine's fair price model, priced by rooms),
             with the same reading and usual error as the building's Value; under 3 flats valued: no reading
"""
import json, numpy as np, pandas as pd
from .. import value

ERR = {0: 0.066, 1: 0.087, 2: 0.100, 3: 0.110}
TYPE_OF = lambda r: np.select([r == 0, r == 1, r == 2, r >= 3], ["Studio", "1BR", "2BR", "3BR+"], "")


def build(B, cfg, out="out/v4"):
    end = pd.Timestamp(cfg["data"]["complete_to"])
    m12, m36 = end - pd.DateOffset(years=1), end - pd.DateOffset(years=3)
    P = pd.read_csv(f"{B}/{out}/return_projects.csv", usecols=["project_number", "area", "model", "yield", "charge_aed_m2"])
    P["project_number"] = P.project_number.astype("int64")
    P = P.set_index("project_number")

    t = pd.read_parquet(f"{B}/data/store/tx.parquet", columns=["grp", "ptype", "usage", "date", "price", "size", "pn", "area", "rooms"])
    S = t[(t.grp == "Sales") & (t.usage == "Residential") & (t.ptype == "Unit") & (t.date > m36) & (t.date <= end)].copy()
    S["ppsm"] = S.price / S["size"]
    S = S[S.ppsm.between(1500, 150000)]
    S["type"] = TYPE_OF(S.rooms.astype(str).map(value.ROOMS).fillna(-1).values)
    S = S[S.type != ""]
    S["area"] = S.area.astype(str).str.strip().str.lower()
    S12 = S[S.date > m12]
    Sp = S[S.pn.notna()].assign(pn=lambda d: d.pn.astype("int64"))
    Sp12 = Sp[Sp.date > m12]

    # which types each building has (any flat sale of the type in 36 months)
    types = Sp.groupby(["pn", "type"]).size().rename("sales_36m").reset_index()
    types = types[types.pn.isin(P.index)]
    own = Sp12.groupby(["pn", "type"]).agg(sales_12m=("ppsm", "size"), own_aed_m2=("ppsm", "median"), size_m2=("size", "median"), price_aed=("price", "median"))
    bld = Sp12.groupby("pn").ppsm.median().rename("bld_aed_m2")
    ar_t = S12.groupby(["area", "type"]).ppsm.agg(["median", "size"])
    ar_a = S12.groupby("area").ppsm.median()
    ratio_area = (ar_t["median"] / ar_a.reindex(ar_t.index.get_level_values(0)).values).where(ar_t["size"] >= 10)
    ratio_dubai = S12.groupby("type").ppsm.median() / S12.ppsm.median()
    T = types.join(own, on=["pn", "type"]).join(bld, on="pn")
    T["area"] = T.pn.map(P.area)
    T["sales_12m"] = T.sales_12m.fillna(0).astype(int)
    # thin types borrow: own 36-month type ratio in the building, then the area's type ratio, then Dubai's
    o36 = Sp.groupby(["pn", "type"]).ppsm.agg(["median", "size"])
    b36 = Sp.groupby("pn").ppsm.median()
    r36 = (o36["median"] / b36.reindex(o36.index.get_level_values(0)).values).where(o36["size"] >= 3)
    rb = pd.Series(r36.reindex(pd.MultiIndex.from_arrays([T.pn, T.type])).values, index=T.index)
    ra = pd.Series(ratio_area.reindex(pd.MultiIndex.from_arrays([T.area, T.type])).values, index=T.index)
    rd = T.type.map(ratio_dubai)
    est = T.bld_aed_m2 * rb.fillna(ra).fillna(rd)
    est_basis = np.where(rb.notna(), "estimated: building's 3-year type ratio", np.where(ra.notna(), "estimated: area type ratio", "estimated: Dubai type ratio"))
    T["price_basis"] = np.where(T.sales_12m >= 3, "own sales", np.where(est.notna(), est_basis, ""))
    # accuracy of each borrowing step where the type has its own 12-month price (leave-one-out style: own 36-month ratio
    # here includes the 12 months, so it is shown as an upper bound)
    have = T.sales_12m >= 3
    acc = {k: round(float((np.abs(T.bld_aed_m2 * r / T.own_aed_m2 - 1))[have & r.notna()].median()), 4) for k, r in (("building_3y", rb), ("area", ra), ("dubai", rd))}
    T["aed_m2"] = np.where(T.sales_12m >= 3, T.own_aed_m2, est)
    for c in ("size_m2", "price_aed"):
        T[c] = T[c].where(T.sales_12m >= 3)

    # rent: type factor on the building's yield
    R = pd.read_parquet(f"{B}/data/v4/store/rent_all.parquet", columns=["start", "reg", "ok_rent", "psm", "project_no", "rooms", "area"])
    R = R[R.ok_rent & (R.reg == 1) & (R.start > m12) & (R.start <= end) & R.rooms.between(0, 9)].copy()
    R["type"] = TYPE_OF(R.rooms.values)
    R["area"] = R.area.astype(str).str.strip().str.lower()
    art = R.groupby(["area", "type"]).psm.agg(["median", "size"])
    ara = R.groupby("area").psm.median()
    area_yf = ((art["median"] / ar_t["median"].reindex(art.index)) / (ara.reindex(art.index.get_level_values(0)).values / ar_a.reindex(art.index.get_level_values(0)).values)).where(art["size"] >= 10)
    dub_yf = (R.groupby("type").psm.median() / S12.groupby("type").ppsm.median()) / (R.psm.median() / S12.ppsm.median())
    Rp = R[R.project_no.notna()].assign(pn=lambda d: d.project_no.astype("int64"))
    ort = Rp.groupby(["pn", "type"]).psm.agg(["median", "size"])
    ora = Rp.groupby("pn").psm.median()
    k = pd.MultiIndex.from_arrays([T.pn, T.type])
    afac = pd.Series(area_yf.reindex(pd.MultiIndex.from_arrays([T.area, T.type])).values, index=T.index).fillna(T.type.map(dub_yf))
    n = pd.Series(ort["size"].reindex(k).values, index=T.index).fillna(0)
    ofac = (pd.Series(ort["median"].reindex(k).values, index=T.index) / T.own_aed_m2) / (T.pn.map(ora) / T.bld_aed_m2)
    fac = np.where((n > 0) & ofac.notna() & (T.sales_12m >= 3), (n * ofac.fillna(0) + 10 * afac) / (n + 10), afac)
    T["type_leases_12m"] = n.astype(int)
    T["yield_factor"] = np.round(fac, 3)
    T["gross_yield"] = T.pn.map(P["yield"]) * T.yield_factor
    T["charge_aed_m2"] = T.pn.map(P.charge_aed_m2)
    T["net_yield"] = T.gross_yield - T.charge_aed_m2 / T.aed_m2
    T["rent_part_3y_net"] = 3 * T.net_yield
    T["model"] = T.pn.map(P.model)

    # value by type
    D, M = value.models(B, cfg)
    V = D["S"]
    V = V[(V.date > m12) & (V.date <= end) & V.pn.notna()].copy()
    V["reg"] = np.where(V.off.astype(int) == 1, "Off-Plan Properties", "Existing Properties")
    V["sub"] = np.where(V.hotel.astype(int) == 1, "Hotel Apartment", "Flat")
    rint = V.rooms.copy() if V.rooms.dtype != object else V.rooms.map(value.ROOMS)
    inv = {v: k for k, v in value.ROOMS.items()}
    V["rooms"] = V.rooms.map(inv).fillna("Studio") if V.rooms.dtype != object else V.rooms
    fv, lvl = value.value_today(D, M, V, end)
    V["fair"], V["lvl"], V["type"] = fv.values, lvl.values, TYPE_OF(pd.Series(rint).fillna(-1).astype(int).values)
    V = V[V.fair.notna() & (V.type != "")]
    V["pn"] = V.pn.astype("int64")
    g = V.groupby(["pn", "type"])
    rec = V[V.date > end - pd.DateOffset(months=6)].groupby(["pn", "type"]).ppsm.agg(["median", "size"])
    VV = pd.DataFrame({"flats_valued": g.size(), "fair_aed_m2": g.fair.median(), "level": g.lvl.agg(lambda s: int(s.mode().iloc[0]))})
    VV["paid_aed_m2"] = np.where(rec["size"].reindex(VV.index).fillna(0) >= 5, rec["median"].reindex(VV.index), g.ppsm.median())
    VV["value_gap"] = VV.paid_aed_m2 / VV.fair_aed_m2 - 1
    err = VV.level.map(ERR)
    VV["value_reading"] = np.where(VV.flats_valued < 3, "", np.select([VV.value_gap <= -err, VV.value_gap >= err], ["below fair", "above fair"], "about fair"))
    T = T.join(VV[["flats_valued", "fair_aed_m2", "paid_aed_m2", "value_gap", "value_reading"]], on=["pn", "type"])
    T["flats_valued"] = T.flats_valued.fillna(0).astype(int)

    T = T.rename(columns={"pn": "project_number"})
    cols = ["project_number", "type", "model", "area", "sales_36m", "sales_12m", "price_basis", "aed_m2", "size_m2", "price_aed",
            "type_leases_12m", "yield_factor", "gross_yield", "charge_aed_m2", "net_yield", "rent_part_3y_net",
            "flats_valued", "fair_aed_m2", "paid_aed_m2", "value_gap", "value_reading"]
    order = {"Studio": 0, "1BR": 1, "2BR": 2, "3BR+": 3}
    T = T[cols].assign(o=T.type.map(order)).sort_values(["project_number", "o"]).drop(columns="o")
    T.to_csv(f"{B}/{out}/unit_types.csv", index=False, float_format="%.4f")
    ready = T[T.model == "ready"]
    summ = dict(as_of=str(end.date()), rows=len(T), projects=int(T.project_number.nunique()),
                types=T.type.value_counts().to_dict(), price_basis=T.price_basis.replace("", "none").value_counts().to_dict(),
                with_value_reading=int((T.value_reading != "").sum()), estimate_median_error=acc,
                ready_median_net_yield_by_type=ready.groupby("type").net_yield.median().round(4).to_dict(),
                ready_median_gross_yield_by_type=ready.groupby("type").gross_yield.median().round(4).to_dict(),
                study="studies/unit_types_2026-12-11.json (no type signal passed: price outlook is the building's)")
    json.dump(summ, open(f"{B}/{out}/unit_types_summary.json", "w"), indent=1)
    return T, summ


if __name__ == "__main__":
    import sys, yaml
    B = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/atlas-gps"
    T, s = build(B, yaml.safe_load(open(f"{B}/atlas_engine/config/engine.yaml")))
    print(json.dumps(s, indent=1))

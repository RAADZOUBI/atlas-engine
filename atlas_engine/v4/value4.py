"""Engine v4 Value: is a building's price fair today? Built on the engine's tested fair price model (atlas_engine/value.py,
walk-forward 2023-2025: median error 7.4-8.9%, 55-61% of sales within 10%), not a new model.

Checked before adding (11 Dec 2026): rent evidence cannot improve it. The sales the model prices worst (from the area
alone, 10-12% error) are off-plan launches with no leases (0-4% of them have 10+ leases); rent could reach only ~1% of
sales. Bank valuations (DLD, 2,700 unit valuations since June 2025) have no building key: they agree with sale prices by
area (rank 0.89) and sit ~8.5% below them, so they are shown as an area fact (what banks lend against), not used in Value.

Per building (DLD project), as of the data date:
  fair_aed_m2   the median fair price of the flats sold there in the last 12 months, each priced as it stands today
  paid_aed_m2   the median price paid in the last 6 months (12 if fewer than 5 sales)
  value_gap     paid / fair - 1 (negative = recent buyers paid under fair)
  basis         the comparables the fair price rests on, and its usual error from the walk-forward test
  confidence    High: own building or project with same rooms (6 months); Medium: project 12 months; Low: fewer than 3 flats
"""
import json, os, numpy as np, pandas as pd
from .. import value

ERR = {0: 0.066, 1: 0.087, 2: 0.100, 3: 0.110}      # walk-forward median error by comparable level, 2023-2025


def build(B, cfg, out="out/v4"):
    end = pd.Timestamp(cfg["data"]["complete_to"])
    D, M = value.models(B, cfg)
    S = D["S"]
    S = S[(S.date > end - pd.DateOffset(years=1)) & (S.date <= end) & S.pn.notna()].copy()
    S["reg"] = np.where(S.off.astype(int) == 1, "Off-Plan Properties", "Existing Properties")
    S["sub"] = np.where(S.hotel.astype(int) == 1, "Hotel Apartment", "Flat")
    inv = {v: k for k, v in value.ROOMS.items()}
    S["rooms"] = S.rooms.map(inv).fillna("Studio") if S.rooms.dtype != object else S.rooms
    fv, lvl = value.value_today(D, M, S, end)
    S["fair"], S["lvl"] = fv.values, lvl.values
    S = S[S.fair.notna()]
    S["pn"] = S.pn.astype("int64")
    recent = S[S.date > end - pd.DateOffset(months=6)]
    g = S.groupby("pn")
    out_ = pd.DataFrame({"area": g.area.first(), "flats_valued": g.size(), "fair_aed_m2": g.fair.median(),
                         "level": g.lvl.agg(lambda s: int(s.mode().iloc[0]))})
    paid6 = recent.groupby("pn").ppsm.agg(["median", "size"])
    paid12 = g.ppsm.median()
    out_["paid_aed_m2"] = np.where(paid6.reindex(out_.index)["size"].fillna(0) >= 5, paid6.reindex(out_.index)["median"], paid12)
    out_["value_gap"] = out_.paid_aed_m2 / out_.fair_aed_m2 - 1
    out_["usual_error"] = out_.level.map(ERR)
    out_["basis"] = out_.level.map(lambda i: value.BASIS.get(value.LADDER[i][0], ""))
    out_["confidence"] = np.select([out_.flats_valued < 3, out_.level <= 1, out_.level <= 3], ["Low", "High", "Medium"], "Low")
    out_["reading"] = np.select([out_.value_gap <= -out_.usual_error, out_.value_gap >= out_.usual_error], ["below fair", "above fair"], "about fair")
    out_.index.name = "project_number"
    os.makedirs(f"{B}/{out}", exist_ok=True)
    out_.sort_values("value_gap").to_csv(f"{B}/{out}/value_projects.csv", float_format="%.4f")
    summ = dict(as_of=str(end.date()), projects=int(len(out_)), confidence=out_.confidence.value_counts().to_dict(),
                reading=out_.reading.value_counts().to_dict(), median_gap=round(float(out_.value_gap.median()), 4))
    json.dump(summ, open(f"{B}/{out}/value_summary.json", "w"), indent=1)
    return out_, summ

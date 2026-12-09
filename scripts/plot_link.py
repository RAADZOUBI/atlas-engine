"""Attach DLD plot (land) numbers and let projects on the same plot share a located building.
Usage: python3 -I plot_link.py <data_dir> <out_dir>"""
import sys, json, pandas as pd
DATA, OUT = sys.argv[1], sys.argv[2]
l = pd.read_csv(f"{OUT}/v2_bb_gps_dld_links.csv")
a = pd.read_csv(f"{DATA}/bb/full/All registration statuses.csv")[["Project Number", "Land Number", "Total Area"]]
l = l.merge(a, left_on="project_number", right_on="Project Number", how="left").drop(columns="Project Number")
l = l.rename(columns={"Land Number": "dld_land_number", "Total Area": "plot_area_sqm"})
# best located project on each plot (building level, highest confidence)
anchor = (l[l.gps_level == "building"].sort_values("confidence", ascending=False)
          .drop_duplicates("dld_land_number").set_index("dld_land_number"))
gain = 0
for i, r in l.iterrows():
    if r.gps_level == "building" or r.dld_land_number not in anchor.index:
        continue
    s = anchor.loc[r.dld_land_number]
    l.loc[i, ["footprint_id", "footprint_name", "lat", "lng", "gps_level"]] = [s.footprint_id, s.footprint_name, s.lat, s.lng, "building"]
    l.loc[i, "method"] = f"P same plot as {int(s.project_number)} ({s.registered_name})"
    l.loc[i, "confidence"] = round(min(0.8, s.confidence - 0.1), 2)
    gain += 1
l.to_csv(f"{OUT}/v3_bb_gps_dld_links.csv", index=False)
h = pd.read_csv(f"{DATA}/bb/hist/Off-plan registrations.csv")
h = h.join(l.set_index("project_number")["gps_level"], on="DLD project number if exact unique area and name")
b = h.gps_level == "building"; anyg = h.gps_level.isin(["building", "project pin only"])
nc = l[l.status != "Cancelled"]
out = {"projects_gaining_building_via_plot": gain,
       "non_cancelled_by_level": nc.gps_level.value_counts().to_dict(),
       "active_by_level": l[l.status == "Active"].gps_level.value_counts().to_dict(),
       "sales_building_pct_rows_value": [round(100 * b.mean(), 1), round(100 * h.loc[b, "Amount AED"].sum() / h["Amount AED"].sum(), 1)],
       "sales_any_gps_pct_rows_value": [round(100 * anyg.mean(), 1), round(100 * h.loc[anyg, "Amount AED"].sum() / h["Amount AED"].sum(), 1)],
       "plot_gains": l[l.method.astype(str).str.startswith("P ")][["project_number", "registered_name", "status", "method"]].values.tolist()}
json.dump(out, open(f"{OUT}/v3_bb_summary.json", "w"), indent=2, default=str)
print(json.dumps(out, indent=2, default=str))

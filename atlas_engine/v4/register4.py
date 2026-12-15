"""Engine v4 register: the June 2026 DLD Projects register brought up to date with the DLD gateway files of 15 Dec 2026.

Why: data.dubai (the full Projects register) did not load on 14-15 Dec 2026. DLD's own Real Estate Data page (Project tab)
gives the current calendar year only, so Raed downloaded four searches for 2026 (data/dld/gateway_2026-12-15/):
  start_date_2026.csv       projects starting in 2026
  adoption_date_2026.csv    projects approved in 2026
  end_date_2026.csv         projects whose planned handover falls in 2026 (status and % built today)
  completion_date_2026.csv  projects handed over in 2026: every one, so a project open in June that is not here is still open
What it does: starts from data/dld/projects.csv (load date 15 Jun 2026, left untouched) and, for each project in the four
files, takes its status, % built, planned dates, completion date, homes, area and master project; adds projects that the June
copy lacks. A blank in the new files never wipes a June value. % built above 100 is a register error: the June % stays.
What stays at June: % built of projects that are none of the above (mostly handovers planned for 2027 and later).
Writes data/dld/projects_2026-12-15.csv (the June columns, plus `refreshed_by`) and out/v4/register_summary.json.
Used by risk4 (late handovers, supply, developer record) and liquidity4 (homes per project) through
engine.yaml data.projects_register_v4. The Return and Value answers keep reading the June copy, as tested.
"""
import csv, io, json, re
import pandas as pd

B = "/home/claude/atlas-gps"
FILES = [("start_date_2026", "start date in 2026"), ("adoption_date_2026", "approved in 2026"),
         ("end_date_2026", "planned handover in 2026"), ("completion_date_2026", "handed over in 2026")]
MAP = {"PROJECT_STATUS": "project_status", "PERCENT_COMPLETED": "percent_completed", "START_DATE": "project_start_date",
       "END_DATE": "project_end_date", "COMPLETION_DATE": "completion_date", "DEVELOPER_NUMBER": "developer_number",
       "AREA_EN": "area_name_en", "ZONE_EN": "zoning_authority_en", "CNT_LAND": "no_of_lands", "CNT_BUILDING": "no_of_buildings",
       "CNT_VILLA": "no_of_villas", "CNT_UNIT": "no_of_units", "MASTER_PROJECT_EN": "master_project_en",
       "DESCRIPTION_EN": "project_description_en"}
NEW_ONLY = {"PROJECT_EN": "project_name", "DEVELOPER_EN": "developer_name"}   # June names are in Arabic: kept for June rows
LOAD = "2026-12-15 00:00:00.000"


def read(p):
    """One record per project. A few descriptions carry unescaped quotes, which break a CSV reader; for those the first 14
    fields and the last 7 (none of which hold free text) are taken from either end and the description is left out."""
    t = open(p, encoding="utf-8-sig", errors="replace").read()
    head, body = t.split("\n", 1)
    h = [c.strip().strip('"').lstrip("﻿") for c in head.split(",")]
    recs = re.split(r'\n(?="\d+",")', "\n" + body)
    good, bad = [], 0
    for rec in recs:
        rec = rec.strip("\n")
        if not rec:
            continue
        r = next(csv.reader(io.StringIO(rec)), [])
        if len(r) == len(h):
            good.append(dict(zip(h, r)))
            continue
        a = re.match(r'^((?:"[^"]*",){14})', rec)
        z = re.search(r'((?:,"[^"]*"){7})\s*$', rec)
        if a and z:
            lead = [x for x in next(csv.reader(io.StringIO(a.group(1).rstrip(","))))]
            tail = next(csv.reader(io.StringIO(z.group(1).lstrip(","))))
            good.append(dict(zip(h, lead + [""] + tail)))
        else:
            bad += 1
    return good, bad


def day(v):
    return v[:10] if v else v


def build(B=B):
    june = pd.read_csv(f"{B}/data/dld/projects.csv", dtype=str, low_memory=False).fillna("")
    june["pn"] = pd.to_numeric(june.project_number, errors="coerce")
    june = june.dropna(subset=["pn"]).drop_duplicates("pn")
    june["pn"] = june.pn.astype("int64")
    june["refreshed_by"] = ""
    R = {int(r.pn): r.to_dict() for _, r in june.iterrows()}
    cols = [c for c in june.columns if c != "pn"]

    stat = dict(june_projects=len(R), skipped_rows={}, updated=0, added=0, pct_over_100_kept_june=0, by_file={})
    seen = set()
    for f, label in FILES:
        rows, bad = read(f"{B}/data/dld/gateway_2026-12-15/{f}.csv")
        stat["skipped_rows"][f] = bad
        stat["by_file"][f] = len({r["PROJECT_NUMBER"] for r in rows})
        for r in rows:
            try:
                pn = int(r["PROJECT_NUMBER"])
            except ValueError:
                continue
            new = pn not in R
            cur = R.setdefault(pn, {c: "" for c in cols} | {"project_number": str(pn)})
            if new:
                for a, b in NEW_ONLY.items():
                    cur[b] = r.get(a, "").strip()
            for a, b in MAP.items():
                v = (r.get(a) or "").strip()
                if a in ("START_DATE", "END_DATE", "COMPLETION_DATE"):
                    v = day(v)
                if a == "PERCENT_COMPLETED" and v:
                    try:
                        if float(v) > 100:   # a register error: the June value (if any) stays
                            stat["pct_over_100_kept_june"] += 1 if pn not in seen else 0
                            continue
                    except ValueError:
                        v = ""
                if a == "PROJECT_STATUS" or v:   # a blank never wipes a June value; the status always comes from the new file
                    cur[b] = v
            cur["load_timestamp"] = LOAD
            had = cur.get("refreshed_by", "")
            if label not in had:
                cur["refreshed_by"] = f"{had}; {label}" if had else label
            if pn not in seen:
                stat["added" if new else "updated"] += 1
                seen.add(pn)
    out = pd.DataFrame([{c: R[p].get(c, "") for c in cols} for p in sorted(R)])
    out.to_csv(f"{B}/data/dld/projects_2026-12-15.csv", index=False)
    j = june.set_index("pn")
    open_june = j.index[j.project_status.str.upper().isin(["ACTIVE", "PENDING", "NOT_STARTED", "CONDITIONAL_ACTIVATING", "FRIEZED"])]
    st = out.set_index(pd.to_numeric(out.project_number)).project_status
    stat.update(
        register_date="2026-12-15", june_register_date="2026-06-15", projects=len(out),
        open_in_june=len(open_june), open_in_june_refreshed=int(sum(p in seen for p in open_june)),
        open_in_june_now_finished=int(sum(st.get(p) == "FINISHED" for p in open_june)),
        status_now=out.project_status.value_counts().to_dict(),
        note="June register (15 Jun 2026) brought up to date with four DLD gateway searches for 2026 (15 Dec 2026): start, "
             "approval, planned handover and completion dates. Every 2026 handover is in the completion file, so a project open "
             "in June and absent from it is still open; its % built stays at June unless its handover is planned for 2026.")
    json.dump(stat, open(f"{B}/out/v4/register_summary.json", "w"), indent=1)
    return out, stat


if __name__ == "__main__":
    o, s = build()
    print(json.dumps(s, indent=1))

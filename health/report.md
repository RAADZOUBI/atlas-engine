# Atlas Engine health — 2026-12-09

Engine 2.0.0-beta.2; scores dated 2026-11-30 (the last complete DLD day).

## Data sources

| Source | Rows | Complete | Last data | Age (days) | Fresh | Clean | Trust | Grade | Issues |
|---|---|---|---|---|---|---|---|---|---|
| dubai_part0 | 1,710,823 | 99% | 2026-05-18 | 205 | 0.45 | 1.000 | 1.0 | **D** | 1 stray header rows |
| dubai_part1 | 1,703,148 | 99% | 2026-05-20 | 203 | 0.46 | 1.000 | 1.0 | **D** |  |
| dubai_part2 | 1,693,539 | 98% | 2026-05-20 | 203 | 0.46 | 1.000 | 1.0 | **D** |  |
| dubai_part3 | 1,720,356 | 100% | 2026-05-20 | 203 | 0.46 | 1.000 | 1.0 | **D** |  |
| may26_bb_akf | 145,104 | 99% | 2026-05-20 | 203 | 0.46 | 1.000 | 1.0 | **D** | 435,221 repeated rows removed |
| jul08_file1of2 | 73,094 | 50% | 2026-07-07 | 155 | 0.55 | 1.000 | 1.0 | **E** | partial file: holds only part of its scope |
| dec01_dubai | 1,827,117 | 100% | 2026-11-30 | 9 | 0.97 | 1.000 | 1.0 | **A** |  |
| Ejari rent contracts, 8 Dec 2026 export (11 of 11 parts) | 512,965 | 100% | 2026-12-08 | 1 | 1.00 | 0.865 | 1.0 | **B** | 22,129 repeated rows removed (one contract, several lines); areas extracted: Business Bay, Al Barsha South Fourth, Al Khairan First |
| dld_projects (6 Jul 2026 export) | 3,039 | 94% | 2026-07-06 | 156 | 0.74 | 1.000 | 1.0 | **C** | 26 keyed projects missing (registered after the export) |
| creek: Active projects.csv | 17 | 100% | 2026-11-23 | 16 | 0.88 | 1.000 | 0.8 | **C** | single source (continentalclub.ae) |
| creek: Inspections.csv | 101 | 100% | 2026-11-23 | 16 | 0.88 | 1.000 | 0.8 | **C** | single source (continentalclub.ae) |
| creek: Off-plan registrations.csv | 20,642 | 100% | 2026-12-01 | 8 | 0.94 | 1.000 | 0.8 | **B** | single source (continentalclub.ae) |
| bb: Active projects.csv | 50 | 100% | 2026-11-26 | 13 | 0.91 | 1.000 | 0.8 | **C** | single source (continentalclub.ae) |
| bb: Inspections.csv | 332 | 100% | 2026-11-26 | 13 | 0.91 | 1.000 | 0.8 | **C** | single source (continentalclub.ae) |
| bb: Off-plan registrations.csv | 46,217 | 100% | 2026-12-01 | 8 | 0.94 | 1.000 | 0.8 | **B** | single source (continentalclub.ae) |
| jvc: Active projects.csv | 137 | 100% | 2026-11-30 | 9 | 0.93 | 1.000 | 0.8 | **C** | single source (continentalclub.ae) |
| jvc: Inspections.csv | 719 | 100% | 2026-11-30 | 9 | 0.93 | 1.000 | 0.8 | **C** | single source (continentalclub.ae) |
| jvc: Off-plan registrations.csv | 55,242 | 100% | 2026-12-01 | 8 | 0.94 | 1.000 | 0.8 | **B** | single source (continentalclub.ae) |
| OSM outlines: Business Bay |  |  |  |  |  | 1.000 | 0.9 | **A** | OpenStreetMap (ODbL) |
| OSM outlines: Creek Island |  |  |  |  |  | 1.000 | 0.9 | **A** | OpenStreetMap (ODbL) |
| registry: bb | 4,460 | 96% |  |  |  | 1.000 | 1.0 | **A** | keys cover 95% of the DLD area's flat sales in the last 12 months; 31 pin keys; 4318 keys with no DLD project (not residential or not linked) |
| registry: creek | 79 | 28% |  |  |  | 1.000 | 1.0 | **E** | keys cover 28% of the DLD area's flat sales in the last 12 months (Creek Island is part of Al Khairan First); 0 pin keys; 21 keys with no DLD project (not residential or not linked) |
| registry: jvc | 247 | 82% |  |  |  | 1.000 | 1.0 | **B** | keys cover 82% of the DLD area's flat sales in the last 12 months; 247 pin keys; 0 keys with no DLD project (not residential or not linked) |

DLD corrections between snapshots: 617 transactions (the newest snapshot's values are used).

## Last run per area

| Area | Run | Keys | Scored | Market Atlas shown | New projects | Timing | Failed | Warnings | Published |
|---|---|---|---|---|---|---|---|---|---|
| Business Bay | 20261209-225925 | 4460 | 107 | 106 | 1 | {"": 4353, "Hold": 47, "Wait": 44, "Buy": 15, "pending": 1} |  | A2 months | True |
| Creek Island | 20261209-225913 | 79 | 58 | 58 | 0 | {"Hold": 34, "": 21, "Wait": 18, "Buy": 6} |  |  | True |
| Jumeirah Village Circle | 20261209-225938 | 247 | 243 | 238 | 5 | {"Hold": 139, "Wait": 83, "Buy": 16, "pending": 5, "": 4} |  |  | True |

## Accuracy

| Score | Measure | Result | Bar | Status | Note |
|---|---|---|---|---|---|
| Asset | fair value: median error vs the next real sale (%) | 9.9 | 12.0 | ok | 114,589 sales from 2010; 73.9% within 20% |
| Pulse | rank correlation with next-year sales (2020–2025) | 0.33 | 0.2 | ok | right direction in 95% of quarters |
| Risk | separates late from on-time handovers (0.5 = chance), test years | 0.587 | 0.55 | ok | construction-evidence rules not backtested |
| Gravity | beats cheapness and momentum in the 2020 test | 0.0 | 1.0 | below the bar | failed: held at 10% of Alpha until direct commitment data is tested |
| New projects | borrowed price: median error vs first 6 months of sales (%) | 9.1 | 12.0 | ok | 112 launches 2024–25; 75% within 15% |
| Alpha | top-fifth vs bottom-fifth next-year price change |  |  | not tested | needs historical asking prices |
| Fair price (trained) | median error vs the next real sale, Dubai-wide, 7 half-years from 2023 (walk-forward, %) | 8.1 | 9.2 | ok | bar = the comparable ladder it replaced (9.2%); better in 6 of 7 half-years; newest, sales Jun–Nov 2026: 7.7% vs 7.1%, the value used 7.3% — first half-year the model lost to the ladder: in a flat, slowing market it overestimated by about 3%; in Customer Success: Creek 6.1% vs 5.9%, Business Bay 10.9% vs 9.8%, JVC 8.5% vs 8.7% (model vs ladder) |
| Forward Score | rank correlation with the next 12 months' price change vs its area, Dubai-wide, 2017–2025 (walk-forward) | 0.249 | 0.15 | ok | forward v2 (model + cheaper-than-area rule + look-alikes); positive in 9 of 9 years; within an area 0.272; top tenth beat the bottom tenth by 8.2 pts; each project's band held 57% (aim 60%); the market's own move is not predicted |
| Forward Score, live (interim) | rank vs the change vs area so far: prediction of 2026-05-20 checked on 2026-11-30 (6 of 12 months) | 0.162 | 0.15 | ok | 773 projects; Buy 0.8 pts vs Wait -0.2 pts so far; interim, the test is at 12 months |
| Timing (learned) | Buy minus Wait, next 12 months vs area, same Creek/BB/JVC projects at 3 past dates (pts) | 10.3 | 2.3 | ok | bar = the old rule (2.3 pts); learned by date {'2024-05-20': 10.3, '2024-11-20': 14.2, '2025-05-20': 8.4}, rule {'2024-05-20': 11.7, '2024-11-20': 3.2, '2025-05-20': 2.7}; 471 project-dates |
| Learning loop | reviewed predictions: mean rank of the last 4 reviewed quarters | 0.35 | 0.15 | ok | 35 prediction dates reviewed (2017-03-31 to 2025-09-30); bands held 57%; Buy minus Wait 5.2 pts on average; last challenge 2026-12-05: 6 set-ups tested, promoted: none |
| Rating | rank correlation of Market Atlas with the next 12 months' price change (May 2025 → May 2026) | -0.148 | 0.1 | below the bar | does not rise step by step; Asset (price level) runs against growth in both test years; A and above had the fewest falls (2 of 14, none over 5%) |

## Customer Success layer

| Area | Value today vs next real sale (median error) | Within 20% | Checks |
|---|---|---|---|
| Creek Island | 6.1% | 89.1% | C1 ok, C2 ok, C3 ok, C4 ok, C5 ok, C6 ok |
| Business Bay | 10.9% | 77.0% | C1 ok, C2 ok, C3 ok, C4 ok, C5 ok, C6 ok |
| Jumeirah Village Circle | 8.5% | 78.5% | C1 ok, C2 ok, C3 ok, C4 ok, C5 ok, C6 ok |

## Watch flags

411 raised in total, 0 open.

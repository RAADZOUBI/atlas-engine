# Creek Island — building key table (3D map)

Draft v3 · 5 Dec 2026 · v1 from the Creek Island 3D model; engine keys and DLD project, plot and building numbers and sales added by the Atlas Engine; 3D map v3 changes merged (`claude/creek-island-3d-map-v3.md`)

**Purpose.** Every building in the Creek Island 3D map, listed so the Atlas Engine can attach its keys. The 3D map does not make its own keys; it reads the engine's. `Model ID` is only the map's local handle for each 3D building.

**Outlines.** `claude/creek-island-buildings.geojson` holds the same 79 buildings with GPS outlines. The engine checked them against its own copy: all 79 match (centroids within 0.5 m), so v2 changes no outline. The keys, key points and DLD numbers for every Model ID are also in `claude/creek-island-engine-keys.csv`.

**Engine reply.** All 79 buildings have an engine building key. 58 of the 60 project buildings have a DLD project number, covering all 22 residential projects; the 2 hotels have none. Each of those 22 projects has its DLD plot number. 41 buildings have their DLD building number from the DLD buildings registry. DLD sales name the building they happened in, so 15,564 of the 15,577 sales on the island's projects (2006 to July 2026) are attached to a single model building; 12 are The Cove II townhouses, which sit inside the waterfront buildings, and 1 carries no building name.

**Counts.** 79 = 60 project buildings in 24 projects (22 residential + 2 hotels: Vida Creek Harbour, Palace Dubai Creek Harbour) + 19 other structures. The 22 residential projects match the engine's island peer list.

**v3 changes.** MISC-2 is The Bay, 17 Icon Bay's 7-floor block (DLD building 2); its model ID and key are unchanged. 8 floor counts and heights follow the 3D model of 4 Dec. Address Harbour Point and Creek Gate now carry each other's DLD building numbers (see Join cautions).

## Engine building key

- **Format:** `ATL-B-` + the geohash of the building's key point. Geohash 9 is a cell of about 4.8 × 4.3 m here, for example `ATL-B-thrr7kg5w` (The Grand).
- **Key point:** the point deepest inside the building outline, not the centre. An L-shaped or hollow building's centre can fall outside it; this point never does.
- **Stacked buildings:** where a taller building stands on part of an outline (a tower on its podium), the key point is taken from the uncovered part of the lower building's outline, if at least 20 m² is left. The tower keeps its own outline. The Grand's podium point now sits 51 m from the tower's, where the centres were 4.5 m apart. This applied to 11 buildings.
- **Two buildings in one cell:** both take a 10-character geohash (cells about 1.2 × 0.5 m). If they still share a cell, both keep it with a suffix `-1`, `-2` in order of height (lowest first), then footprint area (largest first). No Creek Island building needed this: the closest two key points are 9.5 m apart.
- **Fixed once given:** a key is assigned once and never recomputed, even if the outline is redrawn later. A new building whose cell is already taken follows the two-buildings rule; existing keys never change.
- **Plots:** DLD plot numbers repeat between areas (Business Bay also has a plot 144 and a plot 147), so a plot is identified by DLD area id + plot number. Creek Island is area 447 (Al Khairan First).
- **Plots and pins:** a project with no building yet gets a pin key `ATL-P-` + geohash 9 of its pin, until its building outline exists.
- **Floor keys (planned):** building key + `-F` + the physical level, counted from ground level = `000` (every level above ground, podium and mezzanine levels included; basements `B01`, `B02`), for example `ATL-B-thrr7kg5w-F012`. Each floor key also stores the floor label used in DLD and developer unit numbers (unit 1203 is on label 12), which may skip 13 or name podium levels P1–P4. DLD's floor counts are not used for numbering: they match the model's physical floors on only 3 of 28 island towers, run 1–5 higher on 17 (podium and parking levels counted) and 2–7 lower on 8 (Dubai Creek Residences, Harbour Views). Labels are tied to levels once unit data arrives (DLD API, Makani or floor plans); until then floor keys exist only for physical levels.

## Join cautions

- PAL-POD and PAL-HOTEL share OSM way 662003493: the model split one outline into podium and hotel.
- PAL-T is one model building for two real towers (Palace Residences Towers 1–2); OSM maps them as one part.
- 7 buildings have no OSM outline (traced from Emaar renders or imagery; join by GPS): CW1-POD, CW1-T, CW2-POD, CW2-T, COVE2-B4, COVE2-B6, COVE2-B9. B6 and B9 positions are approximate.
- OSM name tags are wrong on DCRN-T3 and DCRS-T1 (both say "Tower 1 North"). Join on the OSM way ID and position, not the OSM name.
- The Cove II building numbers 5, 10 and 11 are inferred from their order along the quay.
- AHP-PN's project link is not confirmed.
- DLD project no. is now filled for all 22 residential projects. The v1 numbers (5 projects) all agree.
- Dubai Creek Residences North and South are one DLD project (1597) with two plots, 113 and 114. The data does not say which plot is North and which is South, so both rows show `113, 114`.
- The two hotels are not DLD projects. Palace Dubai Creek Harbour's plot (138) is assumed from its shared outline with the Palace Residences podium. Vida Creek Harbour's plot is unknown; it is not the DLD project *Creek Beach - Vida Residences* (2174), which is on Creek Beach.
- DLD building numbers follow the registry's floor counts and the tower names in DLD sales. Harbour Views T1/T2 and Creekside 18 A/B have identical floor counts in DLD, so their numbers follow the tower name (medium).
- DLD's open data has no unit or floor numbers, so the Address Harbour Point and Creek Gate checks below rest on DLD's floor counts and floor areas, DLD's own building records as shown on listings, CTBUH and the model's measured heights.
- **Address Harbour Point (swapped, high):** DLD's record named Tower 1 (58 floors, 596 parking spaces, the hotel's 223 rooms) is DLD building 1, the shorter tower. The north tower is the taller one in the imagery, in CTBUH (Tower 2, 266 m, 66 floors) and on Google's Tower 2 pin. So AHP-T1 (north) takes DLD building 2 and the Tower 2 sales, and AHP-T2 (south) takes building 1 and the Tower 1 sales. The model's names were the wrong way round; the Name column now follows DLD and CTBUH, and the model IDs are unchanged.
- **Address Harbour Point heights:** the model's 284 m and 239 m (4 Dec) are higher than CTBUH's 266 m (66 floors) and 226 m (55 floors).
- **Creek Gate (swapped, medium):** DLD's record named Tower 1 has 37 floors and 69,571 m² of floor area; Tower 2 has 30 floors and 57,836 m². These fit the south tower (CG-T2, 36 floors) and the north tower (CG-T1, 30 floors), so the building numbers and DLD sales names swap. CTBUH and listings call the south tower Tower 2, so DLD's names and the marketing names disagree here; the Name column keeps the marketing names.
- **The Bay (MISC-2, medium):** DLD building 2 of 17 Icon Bay (plot 143), 7 floors, 54 sales. Matched by listings that name the block and by its position, the only unnamed building beside the tower.
- Palace Residences: DLD registers the twin towers as one building (49 floors). Its building 2 has 15 floors and 4 shops; it may be the Palace hotel block, which would put the hotel on plot 138 as assumed.
- The Cove and The Cove II share plot 132, which has 13 DLD buildings. The registry carries no building names, so those 13 numbers are not matched to the 11 model buildings yet.
- Creek Waters 1 and 2 are not in the DLD buildings registry yet (under construction).
- Two outlines cross the island edge by about 75 m² each (CW1-POD, CW2-POD). The island's north-east canal edge is a straight line between mapped points (OSM does not map that edge), so this is the island outline's error, not the buildings'.

## Model frame

Origin 25.2058 N, 55.3455 E; x east, y north, in metres:
x = (lon − 55.3455) × 100720.09 · y = (lat − 25.2058) × 110775.94
three.js viewer: (x, y, z) → (x, z, −y). Island ground at about z = 2 m; water at 0.

## Project buildings (60)

| Model ID | Name | Project | Kind | Floors | Height (m) | OSM way | Lat | Lon | Engine building key | DLD project no. | DLD plot no. | DLD building no. | DLD sales (2006–Jul 2026) | Match | Match confidence | Status | Confidence |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CE-T1 | Creek Edge Tower 1 | Creek Edge | tower | 40 | 165 | 1135572310 | 25.2101658 | 55.3458307 | `ATL-B-thrr7mmec` | 2083 | 117 | 1 | 572 | name | high | Completed | high |
| CE-T2 | Creek Edge Tower 2 | Creek Edge | tower | 20 | 90 | 1135572311 | 25.2097202 | 55.3452647 | `ATL-B-thrr7mm33` | 2083 | 117 | 2 | 282 | name | high | Completed | high |
| CC-T1 | Creek Crescent | Creek Crescent | tower | 22 | 95 | 1490454304 | 25.2099113 | 55.3467750 | `ATL-B-thrr7mq6m` | 2188 | 145 | 1 | 363 | name | high | Completed | high |
| AHP-PN | Address Harbour Point - north low-rise | Address Harbour Point | podium | 5 | 30 | 1135572312 | 25.2097754 | 55.3443139 | `ATL-B-thrr7mk6x` | 1870 | 116 | — | — | name; this block's link to the project is not confirmed in v1 | medium | Completed | low |
| AHP-T1 | Address Harbour Point Tower 2 | Address Harbour Point | tower | 69 | 284 | 753684736 | 25.2095541 | 55.3438531 | `ATL-B-thrr7mk0t` | 1870 | 116 | 2 | 822 | name | high | Completed | high |
| AHP-T2 | Address Harbour Point Tower 1 | Address Harbour Point | tower | 57 | 239 | 753684737 | 25.2088955 | 55.3432506 | `ATL-B-thrr7m5u8` | 1870 | 116 | 1 | 445 | name | high | Completed | high |
| AHP-PW | Address Harbour Point - west podium | Address Harbour Point | podium | 5 | 30 | 1135572313 | 25.2083628 | 55.3429986 | `ATL-B-thrr7m53k` | 1870 | 116 | — | — | name | high | Completed | medium |
| CR-POD | Creek Rise podium | Creek Rise | podium | 3 | 14 | 541342452 | 25.2087453 | 55.3459380 | `ATL-B-thrr7mjke` | 1850 | 131 | 3 | 19 | name | high | Completed | medium |
| CR-T1 | Creek Rise Tower 1 | Creek Rise | tower | 38 | 160 | 1490454286 | 25.2087138 | 55.3463665 | `ATL-B-thrr7mn50` | 1850 | 131 | 1 | 454 | name | high | Completed | high |
| CR-T2 | Creek Rise Tower 2 | Creek Rise | tower | 29 | 125 | 1490454287 | 25.2086366 | 55.3456805 | `ATL-B-thrr7mjdc` | 1850 | 131 | 2 | 356 | name | high | Completed | high |
| IP1-POD | Island Park I | Island Park I | podium | 4 | 16 | 541342455 | 25.2085868 | 55.3448965 | `ATL-B-thrr7mhfz` | 1895 | 144 | 1 | — | name | high | Ready per building directory | medium |
| IP1-T | Island Park I - main block | Island Park I | midrise | 10 | 45 | 1490454288 | 25.2085467 | 55.3447856 | `ATL-B-thrr7mhdw` | 1895 | 144 | 1 | 259 | name | high | Ready per building directory | medium |
| HG-POD | Harbour Gate podium | Harbour Gate | podium | 2 | 10 | 541342450 | 25.2077382 | 55.3472215 | `ATL-B-thrr7kysv` | 1818 | 128 | 3 | 27 | name | high | Completed | high |
| HG-T1 | Harbour Gate Tower 1 | Harbour Gate | tower | 37 | 145 | 1490454291 | 25.2082506 | 55.3469717 | `ATL-B-thrr7mn2k` | 1818 | 128 | 1 | 423 | name | high | Completed | high |
| HG-T2 | Harbour Gate Tower 2 | Harbour Gate | tower | 31 | 125 | 1490454290 | 25.2071838 | 55.3472860 | `ATL-B-thrr7kydr` | 1818 | 128 | 2 | 350 | name | high | Completed | high |
| IP2 | Island Park II | Island Park II | midrise | 10 | 45 | 618747500 | 25.2076612 | 55.3442842 | `ATL-B-thrr7kumm` | 1896 | 141 | 1 | 340 | name (DLD spells Island Park Ii) | high | Ready per building directory | high |
| TG-POD | The Grand podium | The Grand at Dubai Creek Harbour | podium | 3 | 12 | 570444830 | 25.2073983 | 55.3425042 | `ATL-B-thrr7kfcr` | 1983 | 140 | 1 | — | name (DLD: The Grand) | high | Completed | medium |
| TG-T | The Grand | The Grand at Dubai Creek Harbour | tower | 63 | 256 | 753684738 | 25.2073640 | 55.3425286 | `ATL-B-thrr7kg5w` | 1983 | 140 | 1 | 910 | name (DLD: The Grand) | high | Completed | high |
| CH-T1 | Creek Horizon Tower 1 | Creek Horizon | tower | 43 | 161 | 1133800700 | 25.2066050 | 55.3451797 | `ATL-B-thrr7ktnt` | 1772 | 119 | 1 | 462 | name | high | Completed | high |
| CH-T2 | Creek Horizon Tower 2 | Creek Horizon | tower | 40 | 150 | 1126854412 | 25.2070539 | 55.3445301 | `ATL-B-thrr7ku9u` | 1772 | 119 | 2 | 394 | name | high | Completed | medium |
| CH-POD | Creek Horizon podium block | Creek Horizon | podium | 3 | 14 | 1133800701 | 25.2071982 | 55.3449217 | `ATL-B-thrr7kucx` | 1772 | 119 | 3 | 24 | name | high | Completed | medium |
| DCRN-POD | DCR North podium | Dubai Creek Residences North | podium | 3 | 12 | 694283615 | 25.2066083 | 55.3433458 | `ATL-B-thrr7kg8y` | 1597 | 113, 114 | 4 | 26 | name (DLD: The Dubai Creek Residences, one project for North and South) | high | Ready per building directory | medium |
| DCRN-T1 | DCR North Tower 1 | Dubai Creek Residences North | tower | 44 | 136 | 1490454298 | 25.2062178 | 55.3434404 | `ATL-B-thrr7keus` | 1597 | 113, 114 | 1 | 275 | name (DLD: The Dubai Creek Residences, one project for North and South) | high | Ready per building directory | medium |
| DCRN-T2 | DCR North Tower 2 | Dubai Creek Residences North | tower | 38 | 129 | 1150038924 | 25.2067145 | 55.3436151 | `ATL-B-thrr7kspb` | 1597 | 113, 114 | 2 | 242 | name (DLD: The Dubai Creek Residences, one project for North and South) | high | Ready per building directory | high |
| DCRN-T3 | DCR North Tower 3 | Dubai Creek Residences North | tower | 33 | 119 | 1490454299 | 25.2067058 | 55.3428943 | `ATL-B-thrr7kery` | 1597 | 113, 114 | 3 | 159 | name (DLD: The Dubai Creek Residences, one project for North and South) | high | Ready per building directory | high |
| DCRS-POD | DCR South podium | Dubai Creek Residences South | podium | 3 | 12 | 694283616 | 25.2042961 | 55.3433757 | `ATL-B-thrr7k5xz` | 1597 | 113, 114 | 4 | 22 | name (DLD: The Dubai Creek Residences, one project for North and South) | high | Ready per building directory | medium |
| DCRS-T1 | DCR South Tower 1 | Dubai Creek Residences South | tower | 44 | 136 | 1490454297 | 25.2047235 | 55.3434107 | `ATL-B-thrr7k7u7` | 1597 | 113, 114 | 1 | 265 | name (DLD: The Dubai Creek Residences, one project for North and South) | high | Ready per building directory | high |
| DCRS-T2 | DCR South Tower 2 | Dubai Creek Residences South | tower | 38 | 129 | 1490454296 | 25.2041613 | 55.3435932 | `ATL-B-thrr7k7bz` | 1597 | 113, 114 | 2 | 215 | name (DLD: The Dubai Creek Residences, one project for North and South) | high | Ready per building directory | high |
| DCRS-T3 | DCR South Tower 3 | Dubai Creek Residences South | tower | 33 | 118 | 1490454300 | 25.2041565 | 55.3429406 | `ATL-B-thrr7k78b` | 1597 | 113, 114 | 3 | 157 | name (DLD: The Dubai Creek Residences, one project for North and South) | high | Ready per building directory | high |
| VIDA | Vida Creek Harbour (hotel) | Vida Creek Harbour | hotel | 13 | 55 | 498085700 | 25.2054298 | 55.3438014 | `ATL-B-thrr7ks07` |  |  | — | — | no DLD project (hotel) |  | Operating hotel | high |
| HV-POD | Harbour Views podium | Harbour Views | podium | 3 | 12 | 498085698 | 25.2054764 | 55.3452629 | `ATL-B-thrr7kt0x` | 1710 | 106 | 3 | 45 | name | high | Completed | medium |
| HV-T1 | Harbour Views Tower 1 | Harbour Views | tower | 51 | 207 | 1490454285 | 25.2051136 | 55.3449575 | `ATL-B-thrr7kkvy` | 1710 | 106 | 1 | 530 | name | high | Completed | high |
| HV-T2 | Harbour Views Tower 2 | Harbour Views | tower | 51 | 207 | 1490454284 | 25.2058608 | 55.3449465 | `ATL-B-thrr7ksfp` | 1710 | 106 | 2 | 550 | name | high | Completed | high |
| CS18-POD | Creekside 18 podium | Creekside 18 | podium | 3 | 12 | 498085696 | 25.2039968 | 55.3446755 | `ATL-B-thrr7khz0` | 1663 | 115 | 3 | 32 | name | high | Completed | medium |
| CS18-A | Creekside 18 Tower A | Creekside 18 | tower | 37 | 140 | 1490454294 | 25.2043661 | 55.3447403 | `ATL-B-thrr7kk9r` | 1663 | 115 | 1 | 368 | name | high | Completed | high |
| CS18-B | Creekside 18 Tower B | Creekside 18 | tower | 37 | 140 | 1490454295 | 25.2036884 | 55.3443643 | `ATL-B-thrr7kht6` | 1663 | 115 | 2 | 383 | name | high | Completed | high |
| IB17 | 17 Icon Bay | 17 Icon Bay | tower | 43 | 165 | 1126874641 | 25.2034175 | 55.3454803 | `ATL-B-thrr7kjk7` | 1921 | 143 | 1 | 517 | name | high | Completed | high |
| MISC-2 | The Bay (17 Icon Bay) | 17 Icon Bay | podium | 7 | 24 | 1126874640 | 25.2039640 | 55.3455528 | `ATL-B-thrr7kjrs` | 1921 | 143 | 2 | 107 | listing name + only unnamed building beside the tower (3D map v3) | medium | Completed | medium |
| CG-T1 | Creek Gate Tower 1 | Dubai Creek Gate | tower | 30 | 136 | 1126874635 | 25.2063228 | 55.3470725 | `ATL-B-thrr7kwkv` | 1813 | 129 | 2 | 335 | name (DLD: Creek Gate) | high | Completed | medium |
| CG-T2 | Creek Gate Tower 2 | Dubai Creek Gate | tower | 36 | 150 | 1126874634 | 25.2055161 | 55.3466864 | `ATL-B-thrr7kw0j` | 1813 | 129 | 1 | 394 | name (DLD: Creek Gate) | high | Completed | medium |
| PRN | Palace Residences North | Palace Residences North | tower | 35 | 140 | 1490454292 | 25.2057556 | 55.3477923 | `ATL-B-thrr7kx4f` | 2562 | 137 | 1 | 453 | name + v1 table | high | Completed | high |
| PAL-POD | Palace complex podium | Palace Residences | podium | 3 | 12 | 662003493 | 25.2039558 | 55.3471538 | `ATL-B-thrr7knt2` | 2128 | 138 | — | — | name (DLD: Palace Residences - Dubai Creek Harbour) | high | Completed | medium |
| PAL-HOTEL | Palace Dubai Creek Harbour (hotel) | Palace Dubai Creek Harbour | hotel | 12 | 46 | 662003493 | 25.2045847 | 55.3474548 | `ATL-B-thrr7kqex` |  | 138 | 2 | — | no DLD project (hotel) | low | Operating hotel | medium |
| PAL-T | Palace Residences Towers 1-2 | Palace Residences | tower | 44 | 170 | 1357210847 | 25.2039289 | 55.3470176 | `ATL-B-thrr7knrp` | 2128 | 138 | 1 | 1025 | name (DLD: Palace Residences - Dubai Creek Harbour) | high | Completed | medium |
| CP | Creek Palace | Creek Palace Residences | tower | 34 | 116 | 1490454293 | 25.2030994 | 55.3464232 | `ATL-B-thrr7kjcz` | 2191 | 139 | 1 | 536 | name (DLD: Creek Palace) + v1 table | high | Completed | high |
| COVE-B1 | The Cove Building 1 | The Cove | tower | 22 | 95 | 1126837511 | 25.2018254 | 55.3456618 | `ATL-B-thrr77v7u` | 1826 | 132 | — | 196 | name | high | Completed | high |
| COVE-B2 | The Cove Building 2 | The Cove | midrise | 9 | 45 | 1126837510 | 25.2018299 | 55.3450235 | `ATL-B-thrr77ugn` | 1826 | 132 | — | 137 | name | high | Completed | high |
| COVE-B3 | The Cove Building 3 | The Cove | midrise | 7 | 30 | 1126837509 | 25.2009435 | 55.3447232 | `ATL-B-thrr77sv4` | 1826 | 132 | — | 73 | name | high | Completed | high |
| COVE2-B5 | The Cove II Building 5 | The Cove II | midrise | 8 | 40 | 1490454306 | 25.2007973 | 55.3441544 | `ATL-B-thrr77s7u` | 2450 | 132 | — | 97 | name (DLD spells The Cove Ll) + v1 table | high | 100% construction, June 2026 | medium |
| COVE2-B7 | The Cove II Building 7 | The Cove II | midrise | 9 | 40 | 1490454307 | 25.2009064 | 55.3434645 | `ATL-B-thrr77eud` | 2450 | 132 | — | 103 | name (DLD spells The Cove Ll) + v1 table | high | 100% construction, June 2026 | high |
| COVE2-B8 | The Cove II Building 8 | The Cove II | midrise | 9 | 40 | 1490454308 | 25.2011440 | 55.3429281 | `ATL-B-thrr77eqh` | 2450 | 132 | — | 115 | name (DLD spells The Cove Ll) + v1 table | high | 100% construction, June 2026 | high |
| COVE2-B10 | The Cove II Building 10 | The Cove II | midrise | 8 | 40 | 1490454309 | 25.2015531 | 55.3422881 | `ATL-B-thrr77fbg` | 2450 | 132 | — | 101 | name (DLD spells The Cove Ll) + v1 table | high | 100% construction, June 2026 | medium |
| COVE2-B11 | The Cove II Building 11 | The Cove II | midrise | 8 | 40 | 1490454310 | 25.2019277 | 55.3417710 | `ATL-B-thrr77f7q` | 2450 | 132 | — | 104 | name (DLD spells The Cove Ll) + v1 table | high | 100% construction, June 2026 | medium |
| CW1-POD | Creek Waters podium | Creek Waters | podium | 3 | 14 |  | 25.2087484 | 55.3482630 | `ATL-B-thrr7mpk6` | 2614 | 142 | — | — | name + v1 table | high | Under construction | medium |
| CW1-T | Creek Waters Tower | Creek Waters | tower | 52 | 194.8 |  | 25.2083547 | 55.3484488 | `ATL-B-thrr7mp9b` | 2614 | 142 | — | 521 | name + v1 table | high | Under construction | medium |
| CW2-POD | Creek Waters 2 podium and B-block | Creek Waters 2 | podium | 4 | 15 |  | 25.2074038 | 55.3486850 | `ATL-B-thrr7kzev` | 2634 | 147 | — | — | name + v1 table | high | Under construction | medium |
| CW2-T | Creek Waters 2 Tower | Creek Waters 2 | tower | 52 | 194.8 |  | 25.2076686 | 55.3482701 | `ATL-B-thrr7kzmu` | 2634 | 147 | — | 527 | name + v1 table | high | Under construction | medium |
| COVE2-B4 | The Cove II Building 4 | The Cove II | tower | 23 | 84.2 |  | 25.2017693 | 55.3441944 | `ATL-B-thrr77u6f` | 2450 | 132 | — | 195 | name (DLD spells The Cove Ll) + v1 table | high | 100% construction, June 2026 | low |
| COVE2-B6 | The Cove II Building 6 | The Cove II | midrise | 8 | 31.2 |  | 25.2018822 | 55.3436880 | `ATL-B-thrr77ggw` | 2450 | 132 | — | 77 | name (DLD spells The Cove Ll) + v1 table | high | 100% construction, June 2026 | low |
| COVE2-B9 | The Cove II Building 9 | The Cove II | tower | 20 | 72 |  | 25.2021891 | 55.3430675 | `ATL-B-thrr77gt6` | 2450 | 132 | — | 180 | name (DLD spells The Cove Ll) + v1 table | high | 100% construction, June 2026 | low |

## Other structures (19)

| Model ID | Name | Kind | OSM way | Lat | Lon | Engine building key |
|---|---|---|---|---|---|---|
| SALES | Dubai Creek Harbour Sales Centre | lowrise | 521721974 | 25.2028332 | 55.3427762 | `ATL-B-thrr7k53h` |
| MISC-1 | Unidentified building (domed in masterplan render) | lowrise | 1126874637 | 25.2044342 | 55.3461962 | `ATL-B-thrr7kmf7` |
| MISC-3 | Unidentified low-rise | lowrise | 549696290 | 25.2031460 | 55.3426975 | `ATL-B-thrr7k56f` |
| MISC-4 | Pavilion | lowrise | 1126837507 | 25.2013116 | 55.3441662 | `ATL-B-thrr77u27` |
| MISC-5 | Pavilion | lowrise | 1126837508 | 25.2010290 | 55.3444582 | `ATL-B-thrr77swd` |
| KIOSK-0 | Kiosk / utility | kiosk | 1126854407 | 25.2034184 | 55.3451166 | `ATL-B-thrr7kjhd` |
| KIOSK-1 | Kiosk / utility | kiosk | 1126854408 | 25.2050137 | 55.3466579 | `ATL-B-thrr7kqjy` |
| KIOSK-2 | Kiosk / utility | kiosk | 1126854409 | 25.2050728 | 55.3465859 | `ATL-B-thrr7kqnj` |
| KIOSK-3 | Kiosk / utility | kiosk | 1126854410 | 25.2051005 | 55.3466775 | `ATL-B-thrr7kqnr` |
| KIOSK-4 | Kiosk / utility | kiosk | 1126854411 | 25.2048234 | 55.3458125 | `ATL-B-thrr7kmsd` |
| KIOSK-5 | Kiosk / utility | kiosk | 1126854413 | 25.2056609 | 55.3434573 | `ATL-B-thrr7kecs` |
| KIOSK-6 | Kiosk / utility | kiosk | 1126854414 | 25.2055580 | 55.3434492 | `ATL-B-thrr7kec5` |
| KIOSK-7 | Kiosk / utility | kiosk | 1126854415 | 25.2061524 | 55.3441911 | `ATL-B-thrr7kskm` |
| KIOSK-8 | Kiosk / utility | kiosk | 1126854419 | 25.2029874 | 55.3462305 | `ATL-B-thrr7kjfh` |
| KIOSK-9 | Kiosk / utility | kiosk | 1126854426 | 25.2030877 | 55.3428392 | `ATL-B-thrr7k56w` |
| KIOSK-10 | Kiosk / utility | kiosk | 1126874636 | 25.2047425 | 55.3459346 | `ATL-B-thrr7kmsq` |
| KIOSK-11 | Kiosk / utility | kiosk | 1126874638 | 25.2041908 | 55.3456813 | `ATL-B-thrr7km3p` |
| KIOSK-12 | Kiosk / utility | kiosk | 1126874639 | 25.2037396 | 55.3454376 | `ATL-B-thrr7kjq3` |
| KIOSK-13 | Kiosk / utility | kiosk | 1126433757 | 25.2058541 | 55.3485516 | `ATL-B-thrr7kxdf` |

## DLD building counts vs the model

DLD's building count per project, against the model. Podiums are often not counted as separate buildings by DLD, so the column that matters is the model's non-podium count.

| DLD project no. | DLD name | DLD buildings | Model buildings | Model non-podium | Check |
|---|---|---|---|---|---|
| 1597 | The Dubai Creek Residences | 8 | 8 | 6 | model adds a podium |
| 1663 | Creekside 18 | 3 | 3 | 2 | model adds a podium |
| 1710 | Harbour Views | 3 | 3 | 2 | model adds a podium |
| 1772 | Creek Horizon | 3 | 3 | 2 | model adds a podium |
| 1813 | Creek Gate | 3 | 2 | 2 | DLD building 3 is a 1-floor retail block (8 shops) that the model does not have |
| 1818 | Harbour Gate | 3 | 3 | 2 | model adds a podium |
| 1826 | The Cove | 0 | 3 | 3 | DLD lists 0 buildings for The Cove (a gap in DLD's data) |
| 1850 | Creek Rise | 3 | 3 | 2 | model adds a podium |
| 1870 | Address Harbour Point | 2 | 4 | 2 | DLD counts the 2 towers; the model adds 2 low-rise blocks |
| 1895 | Island Park I | 1 | 2 | 1 | matches |
| 1896 | Island Park Ii | 1 | 1 | 1 | matches |
| 1921 | 17 Icon Bay | 2 | 2 | 1 | matches (DLD building 2 is The Bay, MISC-2) |
| 1983 | The Grand | 1 | 2 | 1 | matches |
| 2083 | Creek Edge | 2 | 2 | 2 | matches |
| 2128 | Palace Residences - Dubai Creek Harbour | 2 | 2 | 1 | DLD registers the twin towers as one building; its building 2 is a 15-floor block with shops (possibly the hotel) |
| 2188 | Creek Crescent | 1 | 1 | 1 | matches |
| 2191 | Creek Palace | 1 | 1 | 1 | matches |
| 2450 | The Cove Ll | 13 | 8 | 8 | plot 132 holds 13 DLD buildings for The Cove and The Cove II together; the model has 11 |
| 2562 | Palace Residences - North | 1 | 1 | 1 | matches |
| 2614 | Creek Waters | 1 | 2 | 1 | matches |
| 2634 | Creek Waters 2 | 1 | 2 | 1 | matches |

## Off-plan projects in Al Khairan First not in the model (15)

Every DLD project in the registered area Al Khairan First (Dubai Creek Harbour) that is under 100% construction and not in the model. **None is on the island**; the nearest pins are 119–153 m off its edge, across the north-east canal or the southern lagoon. Pins are catalogue locations (precision varies). *On island* tests the pin against the island outline in `claude/creek-island-outline.geojson`.

| DLD project no. | Project | Construction % | Filed handover | DLD plot no. | Pin lat | Pin lon | Pin key | On island | Pin to island edge (m) |
|---|---|---|---|---|---|---|---|---|---|
| 2882 | Aeon | 95.73 |  | 186 | 25.206405 | 55.351795 | `ATL-P-thrr7s9vy` | No | −262 (outside) |
| 2941 | Oria | 88.74 |  | 281 | 25.2059609 | 55.3520842 | `ATL-P-thrr7sd5m` | No | −302 (outside) |
| 3033 | Valo | 91.16 |  | 279 | 25.208097 | 55.352373 | `ATL-P-thrr7sfrg` | No | −343 (outside) |
| 3104 | Arlo | 71.90 |  | 182 | 25.206699 | 55.350668 | `ATL-P-thrr7s9ps` | No | −146 (outside) |
| 3147 | Palace Residences Creek Blue | 40.18 | 31.03.2029 | 278 | 25.20808 | 55.35008 | `ATL-P-thrr7sbxw` | No | −119 (outside) |
| 3184 | Altus | 86.51 | 31.01.2029 | 284 | 25.207138 | 55.35336 | `ATL-P-thrr7sg44` | No | −418 (outside) |
| 3608 | Altan | 11.06 | 31.07.2029 | 288 | 25.20502 | 55.355738 | `ATL-P-thrr7skvf` | No | −684 (outside) |
| 3609 | Albero | 11.00 | 30.09.2029 | 289 | 25.204736 | 55.356925 | `ATL-P-thrr7smsj` | No | −808 (outside) |
| 3710 | Silva | 10.16 | 30.09.2029 | 296 | 25.203911 | 55.358709 | `ATL-P-thrr7snzr` | No | −1007 (outside) |
| 3744 | Montiva | 13.04 | 30.09.2029 | 295 | 25.20344 | 55.359935 | `ATL-P-thrr7spue` | No | −1141 (outside) |
| 4098 | Lyvia By Palace | 4.77 | 31.07.2029 | 294 | 25.204928 | 55.359044 | `ATL-P-thrr7srjr` | No | −1010 (outside) |
| 4198 | Creek Bay | 0.62 | 30.04.2030 | 341 | 25.199966 | 55.346553 | `ATL-P-thrr77w0k` | No | −153 (outside) |
| 4225 | Creek Haven | 0.87 | 31.03.2030 | 342 | 25.199262 | 55.347495 | `ATL-P-thrr77qu6` | No | −272 (outside) |
| 4448 | Valia | 0.00 | 31.08.2030 | 392 | 25.194722 | 55.359167 | `ATL-P-thrr7dx3f` | No | −1494 (outside) |
| 3229 | Address Residences L Dubai Creek Harbour | 50.10 | 31.01.2029 | 285 |  |  |  | No (from source) |  |

Address Residences (3229) has no pin in the area pack. Emaar places it in a district *near* Creek Island, and listings put it in The Lagoons, so it is marked off the island from those sources.

## Sources and terms

- Outlines: © OpenStreetMap contributors (ODbL). Each building's OSM extract date is in the GeoJSON `outline_source`.
- Heights: 37 from OSM height tags; the rest from published floor counts, brochures, CTBUH, or assumed (`height_source`).
- Confidence = how sure the model is of the building's identity, outline and height.
- Lat/Lon = outline centroid.
- DLD project numbers, plot numbers, construction % and handover dates: DLD registration list in the Al Khairan First area pack (Atlas Drive, snapshot 5 Dec 2026). Building counts: DLD projects open data (July 2026 export). DLD building numbers, floors and parcel ids: DLD buildings registry (8 July 2026 export). Sales: DLD transactions, sales only (mortgages and gifts excluded): the 26 May 2026 export, complete to 20 May 2026, plus the 8 July 2026 export's first file (about half its rows) for 21 May to 7 July. Counts in v2 of this table came from the July file alone and were about half the true numbers.
- Island outline: © OpenStreetMap contributors (ODbL): coastline way 694271219 and water way 1453572761, retrieved 5 Dec 2026, plus a straight north-east canal edge.
- Lat/Lon stay the outline centroid (for joins); the engine key comes from the key point, which is in `claude/creek-island-engine-keys.csv`.
- Address Residences location: emaar.com project page ("nestled in a special district near Creek Island").

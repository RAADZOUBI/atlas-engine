# Business Bay — GPS ↔ DLD links

Draft v2 · 5 Dec 2026 · Atlas Engine · sales recounted on the complete DLD data (v1 used half of it)

**Purpose.** Ties Business Bay's DLD records (projects, sales, rents) to a GPS building outline, so the engine can score at building level. Same chain as Creek Island (`claude/creek-island-key-table.md`): GPS → plot → building → (unit later).

**Files**
- `claude/business-bay-project-links.csv`: one row per DLD project in the Business Bay registration list (203), with its GPS, method, confidence, DLD plot and DLD land number.
- `claude/business-bay-sales-building-links.csv`: one row per (DLD project no., DLD building name) seen in DLD sales, with the outline it is attached to.

**Not done yet.** Business Bay has no engine building keys (`ATL-B-…`) yet. The links point to OSM outline ids (`w…`) and area-pack outline ids (`bb-…`). Minting keys follows the Creek Island rules once the outline set is final.

## Coverage

| Records | Count | On a building outline (rows / value) | On any GPS (rows / value) |
|---|---|---|---|
| DLD sales 2006 to 20 May 2026, all | 95,441 | 74.7% / 61.8% | 83.5% / 75.6% |
| — ready homes | 45,234 | 71.6% / 53.7% | 72.3% / 59.5% |
| — off-plan | 50,207 | 77.4% / 69.7% | 93.7% / 91.1% |
| Off-plan registrations (area pack, to 1 Dec 2026) | 46,217 | 73.9% / 65.8% | 92.8% / 88.1% |
| Rent contracts (Ejari) | 273,859 | 66.5% (62.9% one building, 3.6% the project's buildings) | 67.0% |

Projects (163 not cancelled): 103 on a building outline, 25 on a project pin only (mostly not built yet), 35 with no GPS. Of the 50 active projects: 24 building, 22 pin, 4 none.

Creek Island rents for comparison: 21,560 contracts in Al Khairan First; 85.2% are on island buildings, 14.7% are in projects off the island (Creek Beach).

## How records are linked

**Projects** (registration list → outline):
- A: the project's pin is inside an outline whose name matches (confidence 0.95).
- B: pin within 100 m of a matching outline (0.85; 0.7 for a phase or complex match).
- C: name only, strict (score ≥ 92, clear winner, no conflicting pin within 300 m, no phase mismatch) (0.7).
- A0: pin inside or within 25 m of an unnamed outline (0.75).
- D: pin inside an outline with a different name (0.55).
- P: no own match, but another project on the same DLD plot has one (≤ 0.8).
- E: pin only, no outline within 25 m (0.45).

**Sales** (DLD transactions → outline): DLD sales name the building. That name is matched to a named outline near the project's GPS (0.9), or by name alone when the project has no GPS (0.7). Three names that differ from the map were matched by hand (0.9):

| DLD building name | Outline |
|---|---|
| Churchill Tower 1-Commercial | Churchill Executive (w1534763983) |
| Churchill Tower 2-Residential | Churchill Residency (w532853122) |
| Paramount Tower Hotel & Residences | DAMAC Paramount Hotel & Residence Towers (w341046659) |

Otherwise the sale takes its project's link.

**Rents:** Ejari records carry the DLD project number but no building name, so a rent takes its project's outline. Where a project's sales point to several outlines, the rent is linked to that group (shown as "the project's buildings" above).

## Join cautions

- One OSM outline can carry several DLD buildings or projects: Aykon City 1–3, Bay Square 01–13, Binghatti Skyrise A–C, Damac Towers by Paramount A–D, Al Habtoor City (Amna, Meera, Noura). Building-level detail inside these needs separate outlines.
- Capital Bay A and B link to an outline OSM names "Breeze" (D, 0.55). Luxury Family Residence II links to "Mama Shelter" (D, 0.55). Check both before relying on them.
- 64,423 rents (24%) and 7,285 ready-home sales have no DLD project number. These are older buildings, mostly the ones listed below.

## Biggest gaps (no GPS yet)

Sales by DLD building name: East Heights 1–4 and West Heights 1–6 (4,948 sales, no project number), Bayz Tower 659, Sky Bay Hotel 636, Clover Bay 636, The Residences at Business Central 613, Windsor Manor 571, The One Hotel 504, The Opus by Omniyat 491, XL Tower 468, The Scala Tower 464, Business Tower 439, The Vogue 418, Executive Bay A 399, Water's Edge 389, Fairview 385.

Rents by project: Clover Bay 4,457, Windsor Manor 3,225, Executive Bay B 2,008, XL Tower 1,583, 51@Business Bay 1,369, The Residence at Business Central 1,339, Bayz Tower 1,324, Business Tower 1,240, The Vogue 1,198.

These buildings have no named outline on the map. They need positions from Makani or GeoDubai, or pins placed by hand.

## Sources and terms

- DLD transactions: the 26 May 2026 export, complete to 20 May 2026. The 8 July 2026 export used in v1 holds only its first file, about half of all rows.
- DLD buildings registry and rent contracts (Ejari): DLD open data, 8 July 2026 export.
- Project list, pins, plot numbers and registration history: Business Bay area pack (Atlas Drive, continentalclub.ae source; single source).
- DLD land numbers: DLD registration list in the area pack.
- Outlines: © OpenStreetMap contributors (ODbL), plus area-pack outlines.

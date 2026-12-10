# Atlas Engine 2.0.0-beta.2

One pipeline for every area: load -> link -> score -> check -> publish. Every weight is in `atlas_engine/config/engine.yaml`;
areas are in `atlas_engine/config/areas.yaml`. Python 3.10+, pandas, numpy, pyarrow, pyyaml.

## Layout (paths are relative to this folder)
- `atlas_engine/`        the engine (store, registry, engine, checks, run)
- `registry/keys.csv`    every key (ATL-B- buildings, ATL-P- pins); `registry/sales_names.csv` DLD sales-building names -> keys
- `out/backtest_risk_v11.json`  Risk v1.1 model (v1 kept for the v0.4 regression)
- `scripts/`             earlier one-off scripts (keys, links, backtests)
- `tests_*.py`           regression (v0.4), replay (new projects), parent pricing, bad data
- `data/` is not included: put the sources back under `data/` as listed in `atlas_engine/store.py`
  (dubai/part0-3.csv.gz, dld_raw2/tx_may26_bb_akf.csv, dld_raw/tx_{0,4,8}.csv, rent/*.csv, dld/projects.csv, area packs).

## Commands
    python3 -m atlas_engine build-store                    # combine and check every source -> data/store/
    python3 -m atlas_engine score bb                        # score an area; publishes only if no check fails
    python3 -m atlas_engine add-project bb --pn 4137        # key a new project (pin from the area pack)
    python3 -m atlas_engine add-area-pins jvc               # key every pinned project in an area pack
    python3 -m atlas_engine success bb                      # Customer Success map layer (deals, ROI, ratings) -> out/<area>/
    python3 -m atlas_engine health                          # Health report: source grades, run log, accuracy -> health/report.md
    python3 -m atlas_engine map bb                          # map file for the Lens / 3D map -> out/<area>/<area>-map.geojson
    python3 -m atlas_engine forward [--rebuild]             # Forward v2 (model + rule + look-alikes, per-project band, stage path, learned Timing)
                                                            #   -> out/forward_scores.csv; records predictions and reviews old ones (health/learning_log.csv)
    python3 -m atlas_engine learn                           # learning loop: test alternative set-ups; a proven winner is written into engine.yaml `forward:`
    python3 -m atlas_engine proof                           # every score re-tested on the clean outcome -> out/proof.json, engine-accuracy.json
    python3 -m atlas_engine v3                              # engine v3 side by side: Outlook, odds, rating v3, area layer -> out/v3/
    python3 -m atlas_engine graph                           # the engine as boxes and arrows, with proofs -> out/engine-graph.json (the Desk's Engine tab)
    python3 -m atlas_engine why                             # each published score broken into its parts -> out/engine-why.json (run by today)
    python3 -m atlas_engine life                            # Life Gravity per area and engine building -> out/engine-life.json
    python3 -m atlas_engine phase                           # Dubai market phase and each area's phase reading -> out/engine-phase.json
    python3 -m atlas_engine today                           # the Desk's Yesterday / Today / Tomorrow, with the phase -> out/engine-today.json
    python3 -m atlas_engine publish [--to ../atlas-lens]    # copy the app's files + engine-manifest.json -> <app>/data/engine/
Each run writes runs/<area>/<stamp>/ (scores.csv, project_signals.csv, checks.json, summary.json).


## Where things live (9 Dec 2026)
- Code and outputs: this repo, GitHub `RAADZOUBI/atlas-engine` (private).
- Raw data (DLD sales, Ejari rents, developers, area packs): Google Drive, Atlas / Atlas Engine v2 - data / DLD sources.
  Copy them back under `data/` to run. Cached models (`models/`) are rebuilt on the first run.
- The app (Lens, Desk, 3D map): GitHub `RAADZOUBI/atlas-lens`. It reads `data/engine/` from its own `main`, so files
  pushed to that branch's `main` go live. `publish` checks every file (same engine version, same data date, not empty)
  and copies nothing if one fails. The app reads dates and versions from `engine-manifest.json`.
- Order for new data: build-store -> forward -> score/success/map per area -> health -> today -> publish -> commit and push both repos.
- `today` also runs Atlas Outlook side by side (v3: the 5-sale Forward, v3 tables, engine-outlook.json) while `v3:` is in engine.yaml.
- `proof` (10 Dec 2026) scores the three areas at each new March/September date once (data/cache/proof), re-runs the Forward walk-forward on the clean outcome, and writes engine-accuracy.json from it. Run it after `forward`, before `publish`.
- `life` (10 Dec 2026) reads OpenStreetMap extracts in data/osm (tools/osm/README.md); `phase` adds each area's Life.
- `today` also runs `phase` (10 Dec 2026): the Dubai phase rule and the frozen phase reading, recorded in registry/phase_readings.csv.
- `today` (the Desk's Yesterday / Today / Tomorrow) compares with the previous quarter end, rescored with today's settings and
  data, so a change it lists comes from the market. Ratings move a lot over two months (186 of 400 changed band from 30 Sep
  to 30 Nov, mostly by one notch): a candidate for smoothing.

## v2 intelligence layers (Dec 2026)
- Fair price (atlas_engine/value.py): trained model on every Dubai flat sale, 70/30 with the comparable ladder; Customer Success
  values and "paid vs fair" use it. Models are cached per data date in models/. Test: out/value_walkforward.json.
- Look-alike projects, per-project band, stage price path, learned Timing (atlas_engine/forward.py). Tests: out/forward_walkforward.json,
  tests_timing.py -> out/timing_test.json.
- Learning loop (atlas_engine/learn.py): health/predictions/, health/learning_log.csv, health/challenges.json; promotions edit engine.yaml `forward:` (setup_version +1).
- Settings: engine.yaml `forward:` (blend, look-alikes, band, Timing shares, trees, promotion rule) and `fair_price:` (model share, training start).
- Notes in English and Arabic (atlas_engine/notes.py) in the map files; prompt for Claude in the Lens: atlas_engine/prompts/project_note.md.


## New data (9 Dec 2026)
- Data date 30 Nov 2026: the 1 Dec 2026 Dubai-wide DLD export (data/dec01/tx_dec01_part1-2.csv.gz, the engine's 14 columns) is the
  store's newest source (engine.yaml data.full_exports). The newest full export is the record: it wins conflicts, and older rows it
  no longer holds were removed by DLD (cancelled contracts) and are dropped (check S7). An API pull lands the same way: add an entry.
- The 20 May store is kept in data/store_20260520; the regression test runs on data/store_legacy at its own date (20 May).
- Rents: the 8 Dec 2026 Ejari export (11 parts; the three areas extracted to data/rent/rent_dec08_*.csv.gz, engine.yaml
  data.rent_export); it holds every July contract but 3. The project register is still the 6 Jul 2026 export.
- scripts: atlas_dld_pull.sh (on the Mac, in Downloads) pulls from the Data.Dubai API once client credentials are in place.

- Lens asks (9 Dec 2026): verdict_en / verdict_ar / verdict_flags on every scored key (notes.verdict; map files and the Dubai
  Forward file); out/engine-accuracy.json written by every published run and by the Health report, in the Lens's shape.
- Developer details (shown, not scored): developer_name, developer_registered, developer_licence_expiry from the 1 Dec 2026 DLD
  developers list (engine.yaml data.developers_file).


## Known data quirks (checked 10 Dec 2026)

- Sales store: 5,760 sales dated before 2000 (old DLD registrations, one with a Hijri-era year). No score reads before 2006.
- Project rents: 2,224 leases start after the data date (registered ahead, to 2034). Scoring reads only leases started by the
  scoring date (engine.py).
- Area rent table (data/dubai/rent_area_year.csv): a few rows with years outside 2010-2026 (up to 2204); every reader
  keeps 2008-2026 only. It mixes offices and warehouses with homes: yields outside 2-12% are left out (phase.py). A
  homes-only Ejari export will replace it.

# Atlas Data Hub

A small app on your Mac that pulls Dubai's open data from data.dubai for Atlas, on a schedule. Files go to your Google Drive folder. You run and watch it from a page in your browser at http://127.0.0.1:8765. Only your Mac can open that page.

The data.dubai APIs only answer from inside the UAE. That's why this runs on your Mac and not in the cloud.

## Install (once)

1. Open Terminal and run:

   ```
   bash ~/Downloads/atlas-data-hub/install.sh
   ```

   This copies the app to `~/Library/Application Support/Atlas Data Hub/app`. It also starts the app and sets it to start again whenever you log in. Then it opens the Keys page.
2. **Keys:** paste the application identifier, the client ID and the client secret. Press **Save** on each, then **Test connection**. The keys go into your Mac's Keychain, and the page only ever shows their last 4 characters.
3. **Settings:** check the delivery folder. It should be `…/Google Drive/My Drive/Atlas Data`. Then press **Save**. If macOS blocks it, follow the message on the page: Full Disk Access → add python3.
4. **Datasets:** press **Check all names**. Some names in the starting list are best guesses and may fail. For each one that fails:
   - open its **page** link;
   - log in to data.dubai;
   - go to **Additional Information → Data API → API Access**;
   - copy the entity and the dataset name into **Edit**;
   - press **Check** again.
5. Press **Run what's due**, or **Run** on a single dataset. The first pull of transactions and rent contracts takes hours (about 1,000 records a second at most). It saves as it goes and picks up where it stopped.

## Every day

- **Daily datasets** run at the time set in Settings (02:30 by default). Weekly ones run on Mondays and monthly ones on the 1st.
- **If the Mac was asleep** at that time, they run when it wakes.
- **If a run fails**, it tries again after an hour, up to 3 times. It also shows an alert and a Mac notification.
- **Runs**: the history of every run, its records and its errors.
- **Data**: what each dataset holds, its files and its first 50 records.

## What lands in Drive

```
Atlas Data/
  hub-manifest.json                     every dataset's state, for the Atlas Health engine
  dld_transactions/
    manifest.json                       columns, records, newest date, files with record counts and SHA-256
    parts/2026-12-12_023012.csv.gz      new records since the last run (one file per run)
  dm_communities/
    manifest.json
    latest.csv.gz                       whole table, replaced on each run
```

## Update or remove

- **Update:** put the new folder in Downloads and run `install.sh` again. Your keys, settings and history stay.
- **Remove:** run `bash ~/Downloads/atlas-data-hub/uninstall.sh`. Add `--all` to also remove the history and the keys. Files already in Drive are never touched.
- **Log:** `~/Library/Logs/Atlas Data Hub.log`.

## For development

- `python3 tests/run_tests.py --shots` runs 49 checks against a stand-in data.dubai (`tests/fake_api.py`) and screenshots each tab.
- The code is standard-library Python only (3.7+), so there's nothing to install.

# Atlas Data Hub (v2)

A small app on your Mac that pulls Dubai's open data from data.dubai for Atlas, on a schedule. Files go to your Google Drive folder. You run and watch it from http://127.0.0.1:8765, a page only your Mac can open.

data.dubai's API only answers from inside the UAE, so this runs on your Mac and not in the cloud.

## Install or update

Open Terminal and run:

```
bash ~/Downloads/atlas-data-hub/install.sh
```

It starts the app, sets it to start again whenever you log in, and opens the **Home** page. Updating keeps your token, settings and history.

## Set up (Home page, 4 steps)

1. **Connect.**
   - On data.dubai, open any dataset (for example Rent Contracts) and press **API Access**.
   - Copy the **Access Token** with the copy button next to it, and paste it on the Connection page.
   - Press **Connect**. The hub saves the token and pulls 3 real records to prove it works. One token covers every dataset you have access to.
2. **Folder.** It should be `…/Google Drive/My Drive/Atlas Data`. If macOS blocks it, the page shows how to fix it: Full Disk Access → add python3.
3. **Datasets.** Transactions, rent and population are already in.
   - **To add more:** on each dataset's page, press **API Access** and copy the **API Endpoint**. Paste it into **Add datasets**, or next to the dataset in **Suggested for Atlas**.
   - **Several at once:** you can paste many links together.
4. **Start.** The first pull of transactions and rent takes a few hours. Each one shows % done, records a minute and time left. **Pause** stops a pull, and **Resume** picks it up where it stopped.

If something doesn't work, press **Copy diagnostics** and paste it to Claude. It never includes your token.

## Every day

- **Schedule:** daily datasets run at 02:30 (you can change the time in Settings). Weekly ones run on Mondays and monthly ones on the 1st.
- **Mac asleep:** if the Mac was asleep at that time, they run when it wakes.
- **Failed runs:** a run that fails tries again after an hour, up to 3 times. You get an alert on Home and a Mac notification.
- **Runs tab:** every run with its record counts and errors.
- **Data tab:** what each dataset holds, its files and its first 50 records.

## What lands in Drive

```
Atlas Data/
  hub-manifest.json                     every dataset's state, for the Atlas Health engine
  dld_transactions/
    manifest.json                       columns, records, newest date, files with record counts and SHA-256
    parts/2026-12-12_023012.csv.gz      new records since the last run
  dm_communities/
    manifest.json
    latest.csv.gz                       whole table, replaced on each run
```

## Remove

To remove the app, run:

```
bash ~/Downloads/atlas-data-hub/uninstall.sh
```

Add `--all` to also remove the history and the token. Files already in Drive are never touched. The log is at `~/Library/Logs/Atlas Data Hub.log`.

## For development

Run `python3 tests/run_tests.py --shots` to:

- run 63 checks against a stand-in for data.dubai (`tests/fake_api.py`);
- screenshot every tab.

The hub uses only Python's standard library and runs on Python 3.7 or later.

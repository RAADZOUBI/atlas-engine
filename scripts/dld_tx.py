"""DLD transactions for Business Bay and Al Khairan First, as one de-duplicated table.
- data/dld_raw2/tx_may26_bb_akf.csv: DLD export of 26 May 2026, complete to 20 May 2026 (each row repeated in the file).
- data/dld_raw/tx_{0,4,8}.csv: DLD export of 8 July 2026, file 1 of 2 only (about half of all rows), to 7 July 2026.
Rows after COMPLETE_TO come only from the partial July file."""
import pandas as pd

COMPLETE_TO = pd.Timestamp("2026-05-20")

def load_tx(B, areas=("Business Bay", "Al Khairan First")):
    may = pd.read_csv(f"{B}/data/dld_raw2/tx_may26_bb_akf.csv", dtype=str, low_memory=False)
    jul = pd.concat([pd.read_csv(f"{B}/data/dld_raw/tx_{i}.csv", dtype=str, low_memory=False) for i in (0, 4, 8)])
    may["export"], jul["export"] = "2026-05-26", "2026-07-08 (file 1 of 2)"
    tx = pd.concat([may, jul], ignore_index=True).fillna("")
    tx = tx[tx.area_name_en.isin(areas)].drop_duplicates("transaction_id")
    return tx

"""The hub's memory (a small SQLite file) and the pull itself: what each dataset is, every run, every alert, and the files
delivered for Atlas.

Delivery folder (your Google Drive folder by default), one folder per dataset:
  <dataset>/latest.csv.gz            full datasets: the whole table, replaced on each run
  <dataset>/parts/<date_time>.csv.gz  growing datasets: only the records that are new since the last run
  <dataset>/manifest.json            what is there: columns, rows, date range, files with row counts and SHA-256
  hub-manifest.json                  every dataset's state, for the Atlas Health engine
"""
import csv, datetime as dt, gzip, hashlib, io, json, os, sqlite3, threading, time

from . import client as api

COLS = ["key", "title", "provider", "page", "entity", "name", "mode", "sort", "keys", "overlap_days", "schedule", "enabled",
        "check_status", "check_msg", "check_at", "columns", "rows_total", "last_run_at", "last_status", "last_rows_new",
        "last_max", "resume_page", "why", "added"]


def now():
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def parse_date(v):
    if v is None:
        return None
    s = str(v).strip()
    for f in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d-%m-%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S"):
        try:
            return dt.datetime.strptime(s[:19], f)
        except ValueError:
            pass
    for f in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            return dt.datetime.strptime(s[:10], f)
        except ValueError:
            pass
    return None


class Store:
    def __init__(self, home):
        self.home = home
        os.makedirs(home, exist_ok=True)
        self.path = os.path.join(home, "hub.db")
        self.lock = threading.RLock()
        with self.db() as c:
            c.executescript("""
            create table if not exists settings(k text primary key, v text);
            create table if not exists datasets(key text primary key, title text, provider text, page text, entity text, name text,
              mode text, sort text, keys text, overlap_days integer, schedule text, enabled integer, check_status text,
              check_msg text, check_at text, columns text, rows_total integer, last_run_at text, last_status text,
              last_rows_new integer, last_max text, resume_page integer, why text, added text);
            create table if not exists runs(id integer primary key autoincrement, dataset text, started text, finished text,
              status text, rows_seen integer, rows_new integer, pages integer, file text, error text, trigger text);
            create table if not exists alerts(id integer primary key autoincrement, at text, dataset text, level text, msg text,
              seen integer default 0);
            """)

    def db(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        return c

    # -- settings ---------------------------------------------------------------------------------------------------
    def setting(self, k, default=None):
        with self.db() as c:
            r = c.execute("select v from settings where k=?", (k,)).fetchone()
        return json.loads(r["v"]) if r else default

    def set_setting(self, k, v):
        with self.lock, self.db() as c:
            c.execute("insert or replace into settings values(?,?)", (k, json.dumps(v)))

    # -- datasets ---------------------------------------------------------------------------------------------------
    ORDER = ["Dubai Land Department", "Dubai Municipality", "Dubai Data and Statistics Establishment", "Roads and Transport Authority",
             "Knowledge and Human Development Authority", "Dubai Health Authority", "Dubai Department of Economy and Tourism",
             "Dubai Electricity and Water Authority"]

    def datasets(self):
        with self.db() as c:
            out = [self._ds(r) for r in c.execute("select * from datasets order by added, rowid")]
        rank = {p: i for i, p in enumerate(self.ORDER)}
        return sorted(out, key=lambda d: (not d["enabled"], rank.get(d["provider"], 99)))

    def dataset(self, key):
        with self.db() as c:
            r = c.execute("select * from datasets where key=?", (key,)).fetchone()
        return self._ds(r) if r else None

    @staticmethod
    def _ds(r):
        d = dict(r)
        d["keys"] = json.loads(d["keys"] or "[]")
        d["columns"] = json.loads(d["columns"] or "[]")
        d["enabled"] = bool(d["enabled"])
        return d

    def save_dataset(self, d):
        d = dict(d)
        d.setdefault("added", now())
        d["keys"] = json.dumps(d.get("keys") or [])
        d["columns"] = json.dumps(d.get("columns") or [])
        d["enabled"] = 1 if d.get("enabled", True) else 0
        vals = [d.get(c) for c in COLS]
        with self.lock, self.db() as c:
            c.execute(f"insert or replace into datasets({','.join(COLS)}) values({','.join('?' * len(COLS))})", vals)

    def update(self, key, **kw):
        if "keys" in kw or "columns" in kw:
            for k in ("keys", "columns"):
                if k in kw:
                    kw[k] = json.dumps(kw[k])
        if "enabled" in kw:
            kw["enabled"] = 1 if kw["enabled"] else 0
        with self.lock, self.db() as c:
            c.execute(f"update datasets set {','.join(k + '=?' for k in kw)} where key=?", [*kw.values(), key])

    def delete_dataset(self, key):
        with self.lock, self.db() as c:
            c.execute("delete from datasets where key=?", (key,))

    # -- runs and alerts --------------------------------------------------------------------------------------------
    def start_run(self, key, trigger):
        with self.lock, self.db() as c:
            cur = c.execute("insert into runs(dataset, started, status, trigger, rows_seen, rows_new, pages) values(?,?,?,?,0,0,0)",
                            (key, now(), "running", trigger))
            return cur.lastrowid

    def end_run(self, rid, **kw):
        kw["finished"] = now()
        with self.lock, self.db() as c:
            c.execute(f"update runs set {','.join(k + '=?' for k in kw)} where id=?", [*kw.values(), rid])

    def runs(self, limit=200, key=None):
        with self.db() as c:
            q = "select * from runs" + (" where dataset=?" if key else "") + " order by id desc limit ?"
            return [dict(r) for r in c.execute(q, ((key, limit) if key else (limit,)))]

    def alert(self, key, level, msg):
        with self.lock, self.db() as c:
            c.execute("insert into alerts(at, dataset, level, msg) values(?,?,?,?)", (now(), key, level, msg))

    def alerts(self, unseen_only=False):
        with self.db() as c:
            q = "select * from alerts" + (" where seen=0" if unseen_only else "") + " order by id desc limit 200"
            return [dict(r) for r in c.execute(q)]

    def clear_alerts(self):
        with self.lock, self.db() as c:
            c.execute("update alerts set seen=1")

    def interrupted(self):
        """runs left 'running' by a shutdown are marked as interrupted when the hub starts"""
        with self.lock, self.db() as c:
            c.execute("update runs set status='interrupted', finished=? where status='running'", (now(),))


# -- writing files ------------------------------------------------------------------------------------------------------
class GzCsv:
    def __init__(self, path, columns):
        self.path, self.tmp = path, path + ".part"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.fh = gzip.open(self.tmp, "wt", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.fh, fieldnames=columns, extrasaction="ignore")
        self.w.writeheader()
        self.rows, self.columns = 0, columns

    def write(self, rows):
        for r in rows:
            self.w.writerow({k: ("" if v is None else v) for k, v in r.items()})
        self.rows += len(rows)

    def close(self):
        self.fh.close()
        os.replace(self.tmp, self.path)
        return self.path

    def abort(self):
        try:
            self.fh.close()
            os.remove(self.tmp)
        except OSError:
            pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_manifest(delivery, d, files):
    folder = os.path.join(delivery, d["key"])
    m = dict(dataset=d["key"], title=d["title"], provider=d["provider"], api=f"/open/{d['entity']}/{d['name']}", mode=d["mode"],
             sort=d["sort"], keys=d["keys"], columns=d["columns"], rows_total=d.get("rows_total"), last_max=d.get("last_max"),
             updated=now(), files=files)
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(folder, "manifest.json.part")
    json.dump(m, open(tmp, "w"), indent=1, ensure_ascii=False)
    os.replace(tmp, os.path.join(folder, "manifest.json"))


def read_manifest(delivery, key):
    try:
        return json.load(open(os.path.join(delivery, key, "manifest.json")))
    except (OSError, ValueError):
        return None


def write_hub_manifest(store, delivery):
    out = dict(updated=now(), delivery=delivery, datasets=[
        {k: d.get(k) for k in ("key", "title", "provider", "entity", "name", "mode", "schedule", "enabled", "check_status",
                               "rows_total", "last_run_at", "last_status", "last_rows_new", "last_max")} for d in store.datasets()])
    os.makedirs(delivery, exist_ok=True)
    tmp = os.path.join(delivery, "hub-manifest.json.part")
    json.dump(out, open(tmp, "w"), indent=1, ensure_ascii=False)
    os.replace(tmp, os.path.join(delivery, "hub-manifest.json"))


def preview(delivery, key, n=50):
    """the first rows of the newest file of a dataset"""
    m = read_manifest(delivery, key)
    if not m or not m.get("files"):
        return None
    f = sorted(m["files"], key=lambda x: x.get("written", ""))[-1]
    p = os.path.join(delivery, key, f["name"])
    rows = []
    try:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            r = csv.DictReader(fh)
            for i, row in enumerate(r):
                if i >= n:
                    break
                rows.append(row)
            cols = r.fieldnames or []
    except OSError as e:
        return {"error": str(e)}
    return {"file": f, "columns": cols, "rows": rows}


# -- one pull -----------------------------------------------------------------------------------------------------------
class Puller:
    """pulls one dataset; full: the whole table into latest.csv.gz; incremental: newest first, until it reaches records it
    has already (less an overlap window), into a new part file. A first incremental pull walks the whole history and can
    resume where it stopped."""

    CHUNK_PAGES = 100

    def __init__(self, store, client, delivery, log=lambda *a: None):
        self.s, self.c, self.delivery, self.log = store, client, delivery, log

    def check(self, d):
        rows = self.c.page(d["entity"], d["name"], page=1, size=5)
        cols = list(rows[0].keys()) if rows else []
        msg = f"{len(cols)} columns" if cols else "answered, but no records"
        if d.get("sort") and cols and d["sort"] not in cols:
            msg += f"; the sort column '{d['sort']}' is not among them"
        for k in d.get("keys") or []:
            if cols and k not in cols:
                msg += f"; the key column '{k}' is not among them"
        self.s.update(d["key"], check_status="ok", check_msg=msg, check_at=now(), columns=cols or d.get("columns") or [])
        return {"columns": cols, "rows": rows}

    def run(self, key, trigger="manual"):
        d = self.s.dataset(key)
        rid = self.s.start_run(key, trigger)
        try:
            res = self._full(d, rid) if d["mode"] == "full" else self._incremental(d, rid)
            self.s.end_run(rid, status="ok", **res)
            self.s.update(key, last_run_at=now(), last_status="ok", last_rows_new=res.get("rows_new", 0))
            return res
        except Exception as e:
            msg = str(e)[:500]
            if isinstance(e, PermissionError):
                msg = (f"macOS won't let the hub write to the delivery folder ({self.delivery}). System Settings → Privacy & "
                       "Security → Full Disk Access: add python3, or choose another folder in Settings.")
            self.s.end_run(rid, status="failed", error=msg)
            self.s.update(key, last_run_at=now(), last_status="failed")
            self.s.alert(key, "error", f"{d['title']}: {msg}")
            raise
        finally:
            try:
                write_hub_manifest(self.s, self.delivery)
            except OSError:
                pass

    def _schema(self, d, cols):
        old = set(d.get("columns") or [])
        if old and set(cols) != old:
            added, gone = sorted(set(cols) - old), sorted(old - set(cols))
            self.s.alert(d["key"], "warning", f"{d['title']}: columns changed" + (f"; new: {', '.join(added)}" if added else "")
                         + (f"; gone: {', '.join(gone)}" if gone else ""))
        self.s.update(d["key"], columns=cols)
        d["columns"] = cols

    def _full(self, d, rid):
        folder = os.path.join(self.delivery, d["key"])
        out, rows, pages = None, 0, 0
        order = (d.get("keys") or [None])[0]
        try:
            p = 1
            while True:
                batch = self.c.page(d["entity"], d["name"], page=p, size=api.PAGE, order_by=order, order_dir="asc" if order else None)
                pages += 1
                if not batch:
                    break
                if out is None:
                    self._schema(d, list(batch[0].keys()))
                    out = GzCsv(os.path.join(folder, "latest.csv.gz"), d["columns"])
                out.write(batch)
                rows += len(batch)
                self.s.end_run(rid, status="running", rows_seen=rows, pages=pages) if pages % 10 == 0 else None
                if len(batch) < api.PAGE:
                    break
                p += 1
        except Exception:
            if out:
                out.abort()
            raise
        prev = d.get("rows_total") or 0
        if out is None:
            raise api.ApiError("the dataset answered with no records")
        path = out.close()
        if prev and rows < 0.9 * prev:
            self.s.alert(d["key"], "warning", f"{d['title']}: {rows:,} records, down from {prev:,} last time")
        f = dict(name="latest.csv.gz", rows=rows, bytes=os.path.getsize(path), sha256=sha256(path), written=now())
        self.s.update(d["key"], rows_total=rows)
        d["rows_total"] = rows
        write_manifest(self.delivery, d, [f])
        return dict(rows_seen=rows, rows_new=rows - prev if prev else rows, pages=pages, file=f["name"])

    def _incremental(self, d, rid):
        """newest first by the date column. A normal run stops once a page reaches records older than the look-back
        window (the newest date seen, or today if that is later in the future, less overlap_days); records inside the window
        that were already delivered are skipped by their key columns. A first run walks the whole history, saving a part
        file every CHUNK_PAGES pages, and resumes from its last saved page if it is stopped."""
        folder = os.path.join(self.delivery, d["key"])
        ovf = os.path.join(self.s.home, "overlap", d["key"] + ".json")
        try:
            seen = json.load(open(ovf))                    # key -> date, for records inside the look-back window
        except (OSError, ValueError):
            seen = {}
        ov = dt.timedelta(days=int(d.get("overlap_days") or 14))
        today = dt.datetime.now()
        lo_of = lambda m: (min(m, today) if m else today) - ov
        resuming = bool(d.get("resume_page"))
        last = parse_date(d.get("last_max"))
        first_run = last is None or resuming
        cutoff = None if first_run else lo_of(last)
        kcols, scol = d.get("keys") or [], d["sort"]
        stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
        p = int(d["resume_page"]) if resuming else 1
        out, pages, seen_n, new_n, mx, keep = None, 0, 0, 0, last, {}
        files = list((read_manifest(self.delivery, d["key"]) or {}).get("files") or [])
        fmt = lambda t: t.strftime("%Y-%m-%d %H:%M:%S") if t else None

        def close_chunk():
            nonlocal out
            if out is not None:
                if out.rows:
                    path = out.close()
                    files.append(dict(name=os.path.relpath(path, folder), rows=out.rows, bytes=os.path.getsize(path),
                                      sha256=sha256(path), written=now()))
                else:
                    out.abort()
                out = None

        def save_window():
            lo = lo_of(mx).strftime("%Y-%m-%d")
            w = {k: v for k, v in {**seen, **keep}.items() if v >= lo}
            os.makedirs(os.path.dirname(ovf), exist_ok=True)
            tmp = ovf + ".part"
            json.dump(w, open(tmp, "w"))
            os.replace(tmp, ovf)
            return w

        try:
            while True:
                batch = self.c.page(d["entity"], d["name"], page=p, size=api.PAGE, order_by=scol, order_dir="desc")
                pages += 1
                if not batch:
                    break
                if pages == 1:
                    self._schema(d, list(batch[0].keys()))
                new, pmin = [], None
                for r in batch:
                    t = parse_date(r.get(scol))
                    if t is not None:
                        pmin = t if pmin is None or t < pmin else pmin
                        mx = t if mx is None or t > mx else mx
                    k = "|".join(str(r.get(c, "")) for c in kcols) if kcols else json.dumps(r, sort_keys=True, default=str)
                    if k in seen or k in keep:
                        continue
                    if cutoff is not None and t is not None and t < cutoff:
                        continue
                    new.append(r)
                    if t is not None and t >= lo_of(mx):
                        keep[k] = t.strftime("%Y-%m-%d")
                seen_n += len(batch)
                if new:
                    if out is None:
                        name = f"{stamp}_p{p:05d}" if first_run else stamp
                        path = os.path.join(folder, "parts", name + ".csv.gz")
                        n = 1
                        while os.path.exists(path):
                            n += 1
                            path = os.path.join(folder, "parts", f"{name}-{n}.csv.gz")
                        out = GzCsv(path, d["columns"])
                    out.write(new)
                    new_n += len(new)
                if first_run and pages % self.CHUNK_PAGES == 0:     # save as it goes, so a stopped first pull resumes
                    close_chunk()
                    seen = save_window()
                    keep = {}
                    self.s.update(d["key"], resume_page=p + 1, last_max=fmt(mx), rows_total=(d.get("rows_total") or 0) + new_n)
                    write_manifest(self.delivery, {**d, "rows_total": (d.get("rows_total") or 0) + new_n, "last_max": fmt(mx)}, files)
                if pages % 10 == 0:
                    self.s.end_run(rid, status="running", rows_seen=seen_n, rows_new=new_n, pages=pages)
                if len(batch) < api.PAGE:
                    break
                if cutoff is not None and pmin is not None and pmin < cutoff:
                    break
                p += 1
        except Exception:
            if out is not None:          # drop the unfinished part: the next run reads it again from the last saved point
                out.abort()
            raise
        close_chunk()
        save_window()
        total = (d.get("rows_total") or 0) + new_n
        self.s.update(d["key"], rows_total=total, resume_page=None, last_max=fmt(mx))
        d.update(rows_total=total, last_max=fmt(mx))
        write_manifest(self.delivery, d, files)
        return dict(rows_seen=seen_n, rows_new=new_n, pages=pages, file=files[-1]["name"] if new_n and files else None)

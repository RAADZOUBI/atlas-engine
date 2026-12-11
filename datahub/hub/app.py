"""Atlas Data Hub: a small local app that pulls Dubai's open data for Atlas every day, and a page to run and watch it.

  python3 -m hub            serves http://127.0.0.1:8765 (only this Mac can open it) and runs the schedule

Pages (static/index.html) talk to /api/*. Keys live in the macOS Keychain (secrets_store); state in hub.db (store);
files go to the delivery folder (your Google Drive folder by default).
"""
import collections, datetime as dt, glob, json, os, platform, queue, re, subprocess, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from . import client as api, secrets_store as keys
from .store import SCHEMA, Store, Puller, preview, read_manifest, write_hub_manifest, now

VERSION = "2.2.0"
HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.environ.get("ATLAS_HUB_HOME") or os.path.expanduser("~/Library/Application Support/Atlas Data Hub")
PORT = int(os.environ.get("ATLAS_HUB_PORT", "8765"))
LINK = re.compile(r"(?:https?://)?(?:stg-)?apis\.data\.dubai/(?:open|secure/ddads/openapi/1\.0\.0)/([A-Za-z0-9_\-]+)/([A-Za-z0-9_\-\.]+)")
PROVIDERS = {"dld": "Dubai Land Department", "dm": "Dubai Municipality", "rta": "Roads and Transport Authority",
             "khda": "Knowledge and Human Development Authority", "dha": "Dubai Health Authority",
             "det": "Dubai Department of Economy and Tourism", "dewa": "Dubai Electricity and Water Authority",
             "stats": "Dubai Data and Statistics Establishment", "dsc": "Dubai Data and Statistics Establishment"}


def drive_folders():
    """Google Drive for desktop's folders on this Mac, for the delivery choice"""
    out = []
    for g in sorted(glob.glob(os.path.expanduser("~/Library/CloudStorage/GoogleDrive-*"))):
        for sub in ("My Drive", "Shared drives"):
            p = os.path.join(g, sub)
            if os.path.isdir(p):
                out.append(p)
    for p in ("~/Google Drive/My Drive", "~/Google Drive", "/Volumes/GoogleDrive/My Drive"):   # older Drive apps
        p = os.path.expanduser(p)
        if os.path.isdir(p) and p not in out and not any(o.startswith(p + "/") for o in out):
            out.append(p)
    return out


def default_delivery():
    d = drive_folders()
    return os.path.join(d[0], "Atlas Data") if d else os.path.expanduser("~/Atlas Data")


def folder_check(path):
    """can the hub write there? (ok, message)"""
    try:
        os.makedirs(path, exist_ok=True)
        t = os.path.join(path, ".atlas-hub-write-test")
        with open(t, "w") as fh:
            fh.write("ok")
        os.remove(t)
        return True, "writable"
    except PermissionError:
        return False, ("macOS won't let the hub write here. Open System Settings → Privacy & Security → Full Disk Access, "
                       "add python3, then press Check folder again.")
    except OSError as e:
        return False, f"can't write here: {e.strerror or e}"


def notify(title, msg):
    if sys.platform == "darwin":
        try:
            subprocess.run(["osascript", "-e", f'display notification {json.dumps(msg[:200])} with title {json.dumps(title)}'],
                           capture_output=True, timeout=5)
        except Exception:
            pass


def humanize(entity, name):
    n = re.sub(r"-open-api$", "", name)
    n = re.sub(rf"^{re.escape(entity)}_", "", n)
    return n.replace("_", " ").strip().capitalize() or name


class Hub:
    def __init__(self, home=HOME):
        self.home = home
        self.s = Store(home)
        self.s.interrupted()
        self.catalog = json.load(open(os.path.join(HERE, "catalog.json")))["datasets"]
        if self.s.setting("delivery") is None:
            self.s.set_setting("delivery", default_delivery())
        for k, v in (("run_time", "02:30"), ("env", "prod"), ("notify", True)):
            if self.s.setting(k) is None:
                self.s.set_setting(k, v)
        self.migrate()
        self.q, self.queued, self.running = queue.Queue(), set(), None
        self.progress, self.stopping = {}, set()
        self.errors = collections.deque(maxlen=60)
        self.lock = threading.Lock()
        self._client = None
        self.last_connect = None
        self.speed = None

    def migrate(self):
        """v1 loaded 33 datasets with guessed API names; v2 keeps only confirmed names and anything that has run or checked
        ok. The rest become suggestions, added by pasting their API Endpoint link."""
        confirmed = {d["key"] for d in self.catalog if d.get("confirmed")}
        if (self.s.setting("schema") or 1) < SCHEMA:
            gone = []
            for d in self.s.datasets():
                if d["key"] in confirmed:
                    self.s.update(d["key"], confirmed=True, **({} if d.get("check_status") == "ok" else {"check_status": "confirmed name"}))
                elif not d.get("confirmed") and not d.get("rows_total") and d.get("check_status") != "ok" and d.get("last_status") != "ok":
                    self.s.delete_dataset(d["key"])         # v1's guessed names, including the ones it ran and failed with no keys
                    gone.append(d["key"])
            if gone:
                with self.s.lock, self.s.db() as c:
                    q = ",".join("?" * len(gone))
                    c.execute(f"delete from runs where dataset in ({q})", gone)
                    c.execute(f"delete from alerts where dataset in ({q})", gone)
            self.s.set_setting("schema", SCHEMA)
        with self.s.lock, self.s.db() as c:            # v1 ran every dataset with no keys; those alerts are noise now
            c.execute("update alerts set seen=1 where msg like '%Keys missing%' or msg like '%No access token yet%'")
        have = {d["key"] for d in self.s.datasets()}
        if not self.s.setting("seeded"):
            for c in self.catalog:
                if c.get("confirmed") and c["key"] not in have:
                    self.add_from_catalog(c)
            self.s.set_setting("seeded", True)

    def add_from_catalog(self, c, entity=None, name=None, status=None):
        d = {k: v for k, v in c.items() if k != "confirmed"}
        d.update(overlap_days=c.get("overlap_days", 14), enabled=True, confirmed=bool(c.get("confirmed")) or bool(entity),
                 check_status=status or ("confirmed name" if c.get("confirmed") else "not checked"))
        if entity:
            d.update(entity=entity, name=name)
        self.s.save_dataset(d)
        return d

    def log_error(self, where, e):
        self.errors.append(f"{now()} {where}: {type(e).__name__}: {str(e)[:300]}")

    # -- the API client follows the chosen server and the keys -------------------------------------------------------
    def client(self):
        base = api.PROD if self.s.setting("env") == "prod" else api.STAGING
        base = os.environ.get("ATLAS_HUB_API_BASE", base)
        if self._client is None or self._client.base != base:
            self._client = api.Client(base, lambda n: keys.get(self.home, n),
                                      min_interval=float(os.environ.get("ATLAS_HUB_MIN_INTERVAL", "1.05")),
                                      retry_wait=float(os.environ.get("ATLAS_HUB_RETRY_WAIT", "5")),
                                      timeout=float(os.environ.get("ATLAS_HUB_TIMEOUT", "60")))
        self._client.paging = self.s.setting("paging") or "page"
        return self._client

    def on_progress(self, key, **kw):
        p = self.progress.setdefault(key, {"t0": time.time()})
        if kw.get("phase") == "pulling" and p.get("phase") != "pulling":
            p["t0"] = time.time()
        p.update(kw, at=time.time())

    def puller(self):
        return Puller(self.s, self.client(), self.s.setting("delivery"), progress=self.on_progress,
                      stop=lambda k: k in self.stopping)

    # -- connecting ----------------------------------------------------------------------------------------------------
    def connect_test(self):
        """a real data call (a few records) on up to two datasets, so 'connected' means data actually comes back"""
        c = self.client()
        m = c.mode()
        if m is None:
            return {"ok": False, "mode": None, "message": "No access token saved yet.", "results": []}
        ds = [d for d in self.s.datasets() if d["enabled"]]
        ds.sort(key=lambda d: (d["key"] not in ("dld_rent_contracts", "dld_transactions"), d["check_status"] != "ok"))
        out, kinds = [], set()
        for d in ds[:2]:
            try:
                rows = c.page(d["entity"], d["name"], page=1, size=3)
                cols = list(rows[0].keys()) if rows else []
                self.s.update(d["key"], check_status="ok", check_msg=f"{len(cols)} columns", check_at=now(), columns=cols or d["columns"])
                out.append({"key": d["key"], "title": d["title"], "ok": True, "msg": f"data came back: {len(rows)} sample records, {len(cols)} columns"})
            except api.ApiError as e:
                kinds.add(e.kind)
                out.append({"key": d["key"], "title": d["title"], "ok": False, "msg": str(e)})
                if e.kind == "name":
                    self.s.update(d["key"], check_status="failed", check_msg=str(e)[:300], check_at=now())
            if out and out[-1]["ok"] is False and kinds & {"network", "auth"}:
                break
        ok = any(r["ok"] for r in out)
        if ok:
            self.s.set_setting("connected_at", now())
            self.s.set_setting("auth_ok", True)
            msg = "Connected: data.dubai answered with real records."
            try:
                msg += " " + self.detect_paging(next(d for d in ds if d["key"] == next(r["key"] for r in out if r["ok"])))
            except api.ApiError as e:
                msg += f" (Couldn't check paging: {e})"
        elif "network" in kinds:
            msg = out[0]["msg"]
        elif "auth" in kinds and m == "client":
            msg = ("data.dubai refused the client credentials. Check them under Advanced, or remove them to use the access "
                   "token. " + out[0]["msg"])
        elif "auth" in kinds:
            msg = ("data.dubai refused the token. Copy the Access Token again from a dataset's API Access popup (the copy button "
                   "next to it) and press Connect. " + out[0]["msg"])
        elif not out:
            msg = "Add a dataset first (Datasets → paste its API Endpoint link)."
        else:
            msg = "The token was accepted, but the dataset names failed: " + "; ".join(r["msg"] for r in out)
        if not ok and kinds & {"auth", "keys"}:
            self.s.set_setting("auth_ok", False)
        self.last_connect = {"at": now(), "ok": ok, "mode": m, "message": msg, "results": out}
        return self.last_connect

    # -- speed test: which kinds of call data.dubai answers in time, so big pulls use a way that works ------------------
    def speedtest(self, key):
        d = self.s.dataset(key)
        st = {"running": True, "dataset": key, "title": d["title"], "started": now(), "results": []}
        self.speed = st
        c = self.client()                     # shared client: shares the one-call-a-second pace with any running pull
        date = d.get("sort") or ""
        since = (dt.datetime.now() - dt.timedelta(days=10)).strftime("%Y-%m-%d")
        tests = [("10 records", dict(page=1, size=10)),
                 ("1,000 records", dict(page=1, size=1000)),
                 ("100 records, page 50", dict(page=50, size=100)),
                 ("1,000 records, page 50", dict(page=50, size=1000))]
        if date:
            tests += [(f"100 newest by {date}", dict(page=1, size=100, order_by=date, order_dir="desc")),
                      (f"1,000 newest by {date}", dict(page=1, size=1000, order_by=date, order_dir="desc")),
                      (f"{date} since {since} (filter)", dict(page=1, size=1000, flt=f"{date}>='{since}'"))]
        for k in d.get("keys") or []:
            tests.append((f"1,000 newest by {k}", dict(page=1, size=1000, order_by=k, order_dir="desc")))
            break
        for name, kw in tests:
            t = time.time()
            r = {"name": name}
            try:
                rows = c.page(d["entity"], d["name"], **kw)
                r.update(ok=True, rows=len(rows))
                if date and rows and date in rows[0]:
                    vals = [str(x.get(date, ""))[:19] for x in rows]
                    r["dates"] = f"{min(vals)} → {max(vals)}"
            except api.ApiError as e:
                r.update(ok=False, error=str(e)[:160])
            r["secs"] = round(time.time() - t, 1)
            st["results"].append(r)
        st.update(running=False, finished=now())
        self.s.set_setting("speedtest", st)

    def detect_paging(self, d):
        """pages 1 and 2 must differ; if the API ignores page/pageSize, switch to limit/offset and check again"""
        c = self.client()
        for mode in ("page", "offset"):
            c.paging = mode
            a = c.page(d["entity"], d["name"], page=1, size=3)
            b = c.page(d["entity"], d["name"], page=2, size=3)
            if len(a) < 3 or (b and a != b) or not b:
                self.s.set_setting("paging", mode)
                return "Paging works" + (" (limit/offset)." if mode == "offset" else ".")
        c.paging = "page"
        self.s.set_setting("paging", "page")
        return "Warning: pages 1 and 2 came back the same both ways; big pulls may repeat records."

    # -- adding datasets by their API Endpoint links -------------------------------------------------------------------
    def add_links(self, text, for_key=None):
        found = []
        for m in LINK.finditer(text or ""):
            if m.groups() not in found:
                found.append(m.groups())
        if not found:
            raw = (text or "").strip().strip("/")
            if re.fullmatch(r"[A-Za-z0-9_\-]+/[A-Za-z0-9_\-\.]+", raw):
                found = [tuple(raw.split("/"))]
        if not found:
            raise ValueError("No API Endpoint link found. On the dataset page press API Access, then copy the API Endpoint "
                             "(it starts with https://apis.data.dubai/open/).")
        results = []
        for entity, name in found:
            have = next((d for d in self.s.datasets() if (d["entity"], d["name"]) == (entity, name)), None)
            if have:
                key, added = have["key"], False
                if not have["enabled"]:
                    self.s.update(key, enabled=True)
            else:
                cat = None
                if for_key and len(found) == 1:
                    cat = next((c for c in self.catalog if c["key"] == for_key), None)
                cat = cat or next((c for c in self.catalog if (c["entity"], c["name"]) == (entity, name)), None)
                if cat and self.s.dataset(cat["key"]) is None:
                    key = cat["key"]
                    self.add_from_catalog(cat, entity, name, status="not checked")
                else:
                    key = re.sub(r"[^A-Za-z0-9_]", "_", re.sub(r"-open-api$", "", name))[:60]
                    while self.s.dataset(key) is not None:
                        key += "_2"
                    self.s.save_dataset(dict(key=key, title=humanize(entity, name), provider=PROVIDERS.get(entity, entity.upper()),
                                             page="", entity=entity, name=name, mode="full", sort="", keys=[], overlap_days=14,
                                             schedule="monthly", enabled=True, confirmed=True, check_status="not checked",
                                             why="Added from its API Endpoint link."))
                added = True
            d = self.s.dataset(key)
            try:
                res = self.puller().check(d)
                results.append({"key": key, "title": d["title"], "added": added, "ok": True,
                                "msg": f"works · {len(res['columns'])} columns"})
            except api.ApiError as e:
                self.s.update(key, check_status="failed", check_msg=str(e)[:300], check_at=now())
                results.append({"key": key, "title": d["title"], "added": added, "ok": False, "msg": str(e)})
        return results

    def suggestions(self):
        have = {d["key"] for d in self.s.datasets()} | {(d["entity"], d["name"]) for d in self.s.datasets()}
        return [{k: c.get(k) for k in ("key", "title", "provider", "page", "why")} for c in self.catalog
                if c["key"] not in have and (c["entity"], c["name"]) not in have]

    # -- the queue: one dataset at a time, so the 60-a-minute limit holds ---------------------------------------------
    def enqueue(self, key, trigger):
        d = self.s.dataset(key)
        if not d or d["paused"]:
            return False
        with self.lock:
            if key in self.queued or self.running == key:
                return False
            self.queued.add(key)
        self.q.put((key, trigger))
        return True

    def pause(self, key):
        self.s.update(key, paused=True)
        with self.lock:
            self.queued.discard(key)
            if self.running == key:
                self.stopping.add(key)

    def resume(self, key):
        self.s.update(key, paused=False)
        return self.enqueue(key, "resume")

    def worker(self):
        while True:
            key, trigger = self.q.get()
            with self.lock:
                if key not in self.queued:            # paused or removed while waiting
                    continue
                self.queued.discard(key)
                self.running = key
            self.progress.pop(key, None)
            try:
                d = self.s.dataset(key)
                if d and not d["paused"]:
                    self.puller().run(key, trigger)
            except Exception as e:
                self.log_error(key, e)
                if isinstance(e, api.ApiError) and e.kind in ("auth", "keys"):
                    self.s.set_setting("auth_ok", False)
                if self.s.setting("notify"):
                    notify("Atlas Data Hub", f"{key}: {e}")
            finally:
                with self.lock:
                    self.running = None
                    self.stopping.discard(key)
                self.progress.pop(key, None)

    # -- the schedule ---------------------------------------------------------------------------------------------------
    def last_slot(self, schedule, t=None):
        t = t or dt.datetime.now()
        hh, mm = [int(x) for x in (self.s.setting("run_time") or "02:30").split(":")]
        today = t.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if schedule == "daily":
            return today if t >= today else today - dt.timedelta(days=1)
        if schedule == "weekly":                        # Mondays
            s = today - dt.timedelta(days=today.weekday())
            return s if t >= s else s - dt.timedelta(days=7)
        if schedule == "monthly":                       # the 1st
            s = today.replace(day=1)
            return s if t >= s else (s - dt.timedelta(days=1)).replace(day=1)
        return None

    def next_slot(self, d):
        if not d["enabled"] or d["paused"] or d["schedule"] in (None, "", "manual"):
            return None
        ls = self.last_slot(d["schedule"])
        last = dt.datetime.strptime(d["last_run_at"], "%Y-%m-%d %H:%M:%S") if d.get("last_run_at") else None
        if last is None or last < ls:
            return "due now"
        nxt = {"daily": ls + dt.timedelta(days=1), "weekly": ls + dt.timedelta(days=7)}.get(d["schedule"])
        if d["schedule"] == "monthly":
            nxt = (ls.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
        return nxt.strftime("%Y-%m-%d %H:%M")

    def due(self, unfinished=False):
        """what the schedule should run now; with unfinished=True (the Start / Run what's due buttons) also every dataset
        that has never pulled successfully, whatever the schedule says"""
        out = []
        for d in self.s.datasets():
            if not d["enabled"] or d["paused"]:
                continue
            if unfinished and d.get("last_status") != "ok":
                out.append(d["key"])
                continue
            if d["schedule"] in (None, "", "manual"):
                continue
            slot = self.last_slot(d["schedule"])
            last = dt.datetime.strptime(d["last_run_at"], "%Y-%m-%d %H:%M:%S") if d.get("last_run_at") else None
            if last is None or last < slot or d.get("resume_page"):
                out.append(d["key"])
            elif d.get("last_status") == "failed" and (dt.datetime.now() - last) > dt.timedelta(hours=1) \
                    and self.failures_since(d["key"], slot) < 3:
                out.append(d["key"])
        return out

    def failures_since(self, key, slot):
        return sum(1 for r in self.s.runs(50, key) if r["status"] == "failed" and r["started"] >= slot.strftime("%Y-%m-%d %H:%M:%S"))

    def scheduler(self):
        while True:
            try:
                if keys.status(self.home)["_mode"] and self.s.setting("auth_ok"):
                    for k in self.due():
                        self.enqueue(k, "schedule")
            except Exception as e:
                self.log_error("scheduler", e)
            time.sleep(30)

    # -- what the page sees --------------------------------------------------------------------------------------------
    def live(self, key):
        p = self.progress.get(key)
        if not p:
            return None
        out = {k: p.get(k) for k in ("phase", "seen", "base", "expected", "pages")}
        el = max(time.time() - p.get("t0", time.time()), 0.001)
        seen = p.get("seen") or 0
        out["per_min"] = round(seen / el * 60) if el > 3 and seen else None
        exp, done = p.get("expected"), (p.get("base") or 0) + seen
        if exp:
            out["pct"] = min(100, round(done / exp * 100, 1))
            out["eta_s"] = round((exp - done) / (seen / el)) if seen and el > 3 and exp > done else None
        return out

    def setup(self, ds, ks, runs):
        dv = self.s.setting("delivery")
        fc = self.s.setting("delivery_check") or {}
        return [
            {"id": "connect", "done": bool(ks["_mode"] and self.s.setting("connected_at") and self.s.setting("auth_ok")), "title": "Connect to data.dubai"},
            {"id": "folder", "done": bool(fc.get("ok") and fc.get("path") == dv), "title": "Choose where files go"},
            {"id": "datasets", "done": any(d["enabled"] and d["check_status"] == "ok" for d in ds), "title": "Pick datasets"},
            {"id": "run", "done": any(r["status"] == "ok" for r in runs) or any(d.get("last_status") == "ok" for d in ds),
             "title": "Start the first run"}]

    def state(self):
        ds = self.s.datasets()
        runs = self.s.runs(80)
        ks = keys.status(self.home)
        for d in ds:
            d["queued"] = d["key"] in self.queued
            d["running"] = self.running == d["key"]
            d["live"] = self.live(d["key"]) if d["running"] else None
            d["next_slot"] = self.next_slot(d)
        return dict(version=VERSION, now=now(),
                    settings={k: self.s.setting(k) for k in ("delivery", "run_time", "env", "notify", "connected_at", "delivery_check", "auth_ok", "paging")},
                    drive_folders=drive_folders(), keys=ks, datasets=ds, runs=runs, suggestions=self.suggestions(),
                    alerts=self.s.alerts(), queue=list(self.queued), running=self.running, home=self.home,
                    setup=self.setup(ds, ks, runs), last_connect=self.last_connect,
                    speedtest=self.speed or self.s.setting("speedtest"))

    def diagnostics(self):
        ks = keys.status(self.home)
        st = self.state()
        L = [f"Atlas Data Hub {VERSION} · diagnostics · {now()}",
             f"System: macOS {platform.mac_ver()[0] or platform.platform()} · Python {platform.python_version()} ({sys.executable})",
             f"Connection: {ks['_mode'] or 'none'} · token {'set' if ks['bearer_token']['set'] else 'not set'} · client ID "
             f"{'set' if ks['client_id']['set'] else 'not set'} · secret {'set' if ks['client_secret']['set'] else 'not set'} · "
             f"identifier {'set' if ks['app_identifier']['set'] else 'not set'} · keys in {ks['_backend']}",
             f"Server: {self.s.setting('env')} ({self.client().base}) · last connected {self.s.setting('connected_at') or 'never'} · "
             f"auth {'ok' if self.s.setting('auth_ok') else 'not ok'} · paging {self.s.setting('paging') or 'page'}"]
        if self.last_connect:
            L.append(f"Last Connect: {self.last_connect['message']}")
            L += [f"  {'ok ' if r['ok'] else 'ERR'} {r['title']}: {r['msg']}" for r in self.last_connect["results"]]
        fc = self.s.setting("delivery_check") or {}
        L.append(f"Delivery: {self.s.setting('delivery')} · {fc.get('msg', 'not checked')} · Drive folders found: {len(drive_folders())}")
        L.append(f"Schedule: {self.s.setting('run_time')} · running: {self.running or 'none'} · queued: {', '.join(self.queued) or 'none'}")
        L.append("Datasets:")
        for d in st["datasets"]:
            L.append(f"  {'on ' if d['enabled'] else 'off'} {d['key']} · {d['entity']}/{d['name']} · {d['mode']} · name {d['check_status']}"
                     f"{' (' + (d['check_msg'] or '')[:160] + ')' if d['check_status'] == 'failed' else ''} · last {d['last_status'] or 'never'}"
                     f" {d['last_run_at'] or ''} · {d['rows_total'] or 0} rows{' · paused' if d['paused'] else ''}"
                     f"{' · resume page ' + str(d['resume_page']) if d['resume_page'] else ''}")
        L.append("Recent runs:")
        for r in st["runs"][:15]:
            L.append(f"  {r['started']} {r['dataset']} {r['status']} read {r['rows_seen']} new {r['rows_new']} pages {r['pages']}"
                     f"{' · ' + r['error'][:200] if r['error'] else ''}")
        sp = self.speed or self.s.setting("speedtest")
        if sp:
            L.append(f"Speed test ({sp['title']}, {sp.get('started')}{', still running' if sp.get('running') else ''}):")
            L += [f"  {r['name']}: {r['secs']} s · " + (f"{r['rows']} rows{' · ' + r['dates'] if r.get('dates') else ''}" if r.get("ok") else r.get("error", ""))
                  for r in sp["results"]]
        if self.errors:
            L.append("Errors:")
            L += ["  " + e for e in list(self.errors)[-15:]]
        return "\n".join(L)


# -- the web side --------------------------------------------------------------------------------------------------------
HUB = None
ICON = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#0B0E13"/>'
        '<path d="M8 24 16 7l8 17" fill="none" stroke="#1A56DB" stroke-width="3"/><path d="M11 18h10" stroke="#E6EAF0" stroke-width="2.4"/></svg>')


class Handler(BaseHTTPRequestHandler):
    server_version = "AtlasDataHub/" + VERSION

    def log_message(self, *a):
        pass

    def _ok_host(self):                                  # only this Mac, by its own address (no DNS rebinding)
        h = (self.headers.get("Host") or "").split(":")[0]
        return h in ("127.0.0.1", "localhost")

    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if not self._ok_host():
            return self._send(403, {"error": "open the hub at http://127.0.0.1:%d" % PORT})
        u = urlparse(self.path)
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, open(os.path.join(HERE, "static", "index.html"), "rb").read(), "text/html; charset=utf-8")
            if u.path == "/favicon.svg":
                return self._send(200, ICON.encode(), "image/svg+xml")
            if u.path == "/api/state":
                return self._send(200, HUB.state())
            if u.path == "/api/diagnostics":
                return self._send(200, HUB.diagnostics().encode(), "text/plain; charset=utf-8")
            if u.path.startswith("/api/preview/"):
                key = u.path.split("/")[-1]
                dv = HUB.s.setting("delivery")
                return self._send(200, {"preview": preview(dv, key), "manifest": read_manifest(dv, key), "runs": HUB.s.runs(30, key)})
        except Exception as e:
            HUB.log_error(u.path, e)
            traceback.print_exc()
            return self._send(500, {"error": str(e)[:300]})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        if not self._ok_host() or self.headers.get("X-Atlas-Hub") != "1":
            return self._send(403, {"error": "refused"})
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._send(400, {"error": "bad request"})
        p = urlparse(self.path).path
        try:
            return self._send(200, self.route(p, body))
        except (api.ApiError, ValueError, KeyError, RuntimeError) as e:
            HUB.log_error(p, e)
            return self._send(200, {"ok": False, "error": str(e) if not isinstance(e, KeyError) else f"missing {e}"})
        except Exception as e:
            HUB.log_error(p, e)
            traceback.print_exc()
            return self._send(500, {"ok": False, "error": str(e)[:300]})

    @staticmethod
    def speed_running():
        return bool(HUB.speed and HUB.speed.get("running"))

    def route(self, p, b):
        s = HUB.s
        if p == "/api/connect":
            tok = (b.get("token") or "").strip().strip("'\"")
            saved = None
            if tok:
                if len(tok) < 8:
                    raise ValueError("That's too short to be an access token. Use the copy button next to Access Token in the popup.")
                saved = keys.put(HUB.home, "bearer_token", tok)
                if keys.get(HUB.home, "bearer_token") != tok:
                    raise RuntimeError("The token didn't save. Press Copy diagnostics and send them to Claude.")
            HUB._client = None
            res = HUB.connect_test()
            return {**res, "saved_in": saved, "keys": keys.status(HUB.home)}
        if p == "/api/keys":
            for k, v in (b.get("set") or {}).items():
                if v:
                    keys.put(HUB.home, k, str(v))
            for k in b.get("remove") or []:
                keys.remove(HUB.home, k)
            HUB._client = None
            return {"ok": True, "keys": keys.status(HUB.home)}
        if p == "/api/settings":
            for k in ("delivery", "run_time", "env", "notify"):
                if k in b:
                    v = b[k]
                    if k == "delivery":
                        v = os.path.expanduser(str(v).strip())
                        ok, msg = folder_check(v)
                        s.set_setting("delivery_check", {"ok": ok, "msg": msg, "path": v, "at": now()})
                        if not ok:
                            raise ValueError(msg)
                    if k == "run_time":
                        dt.datetime.strptime(v, "%H:%M")
                    s.set_setting(k, v)
            HUB._client = None
            try:
                write_hub_manifest(s, s.setting("delivery"))
            except OSError:
                pass
            return {"ok": True}
        if p == "/api/dataset/add_links":
            return {"ok": True, "results": HUB.add_links(b.get("text"), b.get("for_key"))}
        if p == "/api/dataset/save":
            d = b["dataset"]
            key = (d.get("key") or "").strip()
            if not re.fullmatch(r"[A-Za-z0-9_]+", key) or not d.get("entity") or not d.get("name"):
                raise ValueError("a dataset needs a short key (letters, numbers, _), the entity and the API name")
            old = s.dataset(key) or {}
            merged = {**old, **d}
            if old and (old.get("entity"), old.get("name")) != (d.get("entity"), d.get("name")):
                merged.update(check_status="not checked", check_msg=None)
            merged.setdefault("check_status", "not checked")
            merged["keys"] = [k.strip() for k in (d.get("keys") if isinstance(d.get("keys"), list) else str(d.get("keys") or "").split(",")) if k.strip()]
            s.save_dataset(merged)
            return {"ok": True}
        if p == "/api/dataset/toggle":
            s.update(b["key"], enabled=bool(b["enabled"]))
            return {"ok": True}
        if p == "/api/dataset/delete":
            HUB.pause(b["key"])
            s.delete_dataset(b["key"])
            return {"ok": True}
        if p == "/api/dataset/check":
            d = s.dataset(b["key"])
            try:
                res = HUB.puller().check(d)
                return {"ok": True, "columns": res["columns"], "rows": res["rows"][:5]}
            except api.ApiError as e:
                if e.kind == "name":
                    s.update(d["key"], check_status="failed", check_msg=str(e)[:300], check_at=now())
                raise
        if p == "/api/check_all":
            out = {}
            for d in s.datasets():
                if not d["enabled"]:
                    continue
                try:
                    HUB.puller().check(d)
                    out[d["key"]] = "ok"
                except api.ApiError as e:
                    if e.kind == "name":
                        s.update(d["key"], check_status="failed", check_msg=str(e)[:300], check_at=now())
                    out[d["key"]] = str(e)[:300]
                    if e.kind in ("network", "auth", "keys"):
                        break
            return {"ok": True, "results": out}
        if p == "/api/run":
            if not keys.status(HUB.home)["_mode"]:
                raise ValueError("Connect first: paste the Access Token on the Connection page.")
            keys_ = b.get("keys") or ([b["key"]] if b.get("key") else HUB.due(unfinished=True))
            return {"ok": True, "queued": [k for k in keys_ if HUB.enqueue(k, b.get("trigger", "manual"))]}
        if p == "/api/speedtest":
            if self.speed_running():
                raise ValueError("A speed test is already running.")
            d = s.dataset(b.get("key") or "dld_transactions")
            if not d:
                raise ValueError("Pick a dataset.")
            threading.Thread(target=HUB.speedtest, args=(d["key"],), daemon=True).start()
            return {"ok": True}
        if p == "/api/pause":
            HUB.pause(b["key"])
            return {"ok": True}
        if p == "/api/resume":
            return {"ok": True, "queued": HUB.resume(b["key"])}
        if p == "/api/alerts/clear":
            s.clear_alerts()
            return {"ok": True}
        if p == "/api/open":
            path = s.setting("delivery")
            if b.get("key"):
                path = os.path.join(path, b["key"])
            if sys.platform == "darwin" and os.path.isdir(path):
                subprocess.run(["open", path])
            return {"ok": True, "path": path}
        raise ValueError("unknown action")


def main():
    global HUB
    HUB = Hub()
    dv = HUB.s.setting("delivery")
    ok, msg = folder_check(dv)
    HUB.s.set_setting("delivery_check", {"ok": ok, "msg": msg, "path": dv, "at": now()})
    threading.Thread(target=HUB.worker, daemon=True).start()
    if os.environ.get("ATLAS_HUB_NO_SCHEDULE") != "1":
        threading.Thread(target=HUB.scheduler, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Atlas Data Hub {VERSION}: http://127.0.0.1:{PORT}  (data: {HUB.home})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

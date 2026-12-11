"""Atlas Data Hub: a small local app that pulls Dubai's open data for Atlas every day, and a page to run and watch it.

  python3 -m hub            serves http://127.0.0.1:8765 (only this Mac can open it) and runs the schedule

Pages (static/index.html) talk to /api/*. Keys live in the macOS Keychain (secrets_store); state in hub.db (store);
files go to the delivery folder (your Google Drive folder by default).
"""
import datetime as dt, glob, json, os, queue, subprocess, sys, threading, time, traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from . import client as api, secrets_store as keys
from .store import Store, Puller, preview, read_manifest, write_hub_manifest, now

VERSION = "1.0.0"
HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.environ.get("ATLAS_HUB_HOME") or os.path.expanduser("~/Library/Application Support/Atlas Data Hub")
PORT = int(os.environ.get("ATLAS_HUB_PORT", "8765"))


def drive_folders():
    """Google Drive for desktop's folders on this Mac, for the delivery choice"""
    out = []
    for g in sorted(glob.glob(os.path.expanduser("~/Library/CloudStorage/GoogleDrive-*"))):
        for sub in ("My Drive", "Shared drives"):
            p = os.path.join(g, sub)
            if os.path.isdir(p):
                out.append(p)
    return out


def default_delivery():
    d = drive_folders()
    return os.path.join(d[0], "Atlas Data") if d else os.path.expanduser("~/Atlas Data")


def notify(title, msg):
    if sys.platform == "darwin":
        try:
            subprocess.run(["osascript", "-e", f'display notification {json.dumps(msg[:200])} with title {json.dumps(title)}'],
                           capture_output=True, timeout=5)
        except Exception:
            pass


class Hub:
    def __init__(self, home=HOME):
        self.home = home
        self.s = Store(home)
        self.s.interrupted()
        if self.s.setting("delivery") is None:
            self.s.set_setting("delivery", default_delivery())
        for k, v in (("run_time", "02:30"), ("env", "prod"), ("notify", True)):
            if self.s.setting(k) is None:
                self.s.set_setting(k, v)
        if not self.s.datasets():
            self.load_catalog()
        self.q, self.queued, self.running = queue.Queue(), set(), None
        self.progress = {}
        self.lock = threading.Lock()
        self._client = None

    # -- the API client follows the chosen environment and the keys ---------------------------------------------------
    def client(self):
        base = api.PROD if self.s.setting("env") == "prod" else api.STAGING
        base = os.environ.get("ATLAS_HUB_API_BASE", base)
        if self._client is None or self._client.base != base:
            self._client = api.Client(base, lambda n: keys.get(self.home, n),
                                      min_interval=float(os.environ.get("ATLAS_HUB_MIN_INTERVAL", "1.05")),
                                      retry_wait=float(os.environ.get("ATLAS_HUB_RETRY_WAIT", "5")))
        return self._client

    def puller(self):
        return Puller(self.s, self.client(), self.s.setting("delivery"))

    def load_catalog(self):
        cat = json.load(open(os.path.join(HERE, "catalog.json")))
        have = {d["key"] for d in self.s.datasets()}
        n = 0
        for d in cat["datasets"]:
            if d["key"] in have:
                continue
            d = dict(d)
            d.setdefault("overlap_days", 14)
            d["enabled"] = True
            d["check_status"] = "confirmed name" if d.pop("confirmed", False) else "not checked"
            self.s.save_dataset(d)
            n += 1
        return n

    # -- the queue: one dataset at a time, so the 60-a-minute limit holds ---------------------------------------------
    def enqueue(self, key, trigger):
        with self.lock:
            if key in self.queued or self.running == key:
                return False
            self.queued.add(key)
        self.q.put((key, trigger))
        return True

    def worker(self):
        while True:
            key, trigger = self.q.get()
            with self.lock:
                self.queued.discard(key)
                self.running = key
            try:
                d = self.s.dataset(key)
                if d:
                    res = self.puller().run(key, trigger)
                    if trigger == "schedule" and self.s.setting("notify") and res.get("rows_new"):
                        pass
            except Exception as e:
                if self.s.setting("notify"):
                    notify("Atlas Data Hub", f"{key}: {e}")
            finally:
                with self.lock:
                    self.running = None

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
            if t >= s:
                return s
            prev = (s - dt.timedelta(days=1)).replace(day=1)
            return prev
        return None

    def due(self):
        out = []
        for d in self.s.datasets():
            if not d["enabled"] or d["schedule"] in (None, "", "manual"):
                continue
            slot = self.last_slot(d["schedule"])
            last = dt.datetime.strptime(d["last_run_at"], "%Y-%m-%d %H:%M:%S") if d.get("last_run_at") else None
            if last is None or last < slot:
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
                for k in self.due():
                    self.enqueue(k, "schedule")
            except Exception:
                traceback.print_exc()
            time.sleep(30)

    # -- what the page sees --------------------------------------------------------------------------------------------
    def state(self):
        ds = self.s.datasets()
        runs = self.s.runs(60)
        live = {r["dataset"]: r for r in runs if r["status"] == "running"}
        for d in ds:
            d["queued"] = d["key"] in self.queued
            d["running"] = self.running == d["key"]
            d["live"] = live.get(d["key"])
            d["next_slot"] = None
            if d["enabled"] and d["schedule"] not in (None, "", "manual"):
                ls = self.last_slot(d["schedule"])
                nxt = {"daily": ls + dt.timedelta(days=1), "weekly": ls + dt.timedelta(days=7)}.get(d["schedule"])
                if d["schedule"] == "monthly":
                    nxt = (ls.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
                d["next_slot"] = nxt.strftime("%Y-%m-%d %H:%M") if nxt else None
        return dict(version=VERSION, now=now(), settings={k: self.s.setting(k) for k in ("delivery", "run_time", "env", "notify")},
                    drive_folders=drive_folders(), keys=keys.status(self.home), datasets=ds, runs=runs,
                    alerts=self.s.alerts(), queue=list(self.queued), running=self.running, home=self.home)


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
        if u.path in ("/", "/index.html"):
            return self._send(200, open(os.path.join(HERE, "static", "index.html"), "rb").read(), "text/html; charset=utf-8")
        if u.path == "/favicon.svg":
            return self._send(200, ICON.encode(), "image/svg+xml")
        if u.path == "/api/state":
            return self._send(200, HUB.state())
        if u.path.startswith("/api/preview/"):
            key = u.path.split("/")[-1]
            return self._send(200, {"preview": preview(HUB.s.setting("delivery"), key), "manifest": read_manifest(HUB.s.setting("delivery"), key),
                                    "runs": HUB.s.runs(30, key)})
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
        except (api.ApiError, ValueError, KeyError) as e:
            return self._send(200, {"ok": False, "error": str(e) if not isinstance(e, KeyError) else f"missing {e}"})
        except Exception as e:
            traceback.print_exc()
            return self._send(500, {"ok": False, "error": str(e)[:300]})

    def route(self, p, b):
        s = HUB.s
        if p == "/api/keys":
            for k, v in (b.get("set") or {}).items():
                if v:
                    keys.put(HUB.home, k, str(v).strip())
            for k in b.get("remove") or []:
                keys.remove(HUB.home, k)
            HUB._client = None
            return {"ok": True, "keys": keys.status(HUB.home)}
        if p == "/api/keys/test":
            c = HUB.client()
            c.token(force=True)
            h = c.health()
            return {"ok": True, "health": h}
        if p == "/api/settings":
            for k in ("delivery", "run_time", "env", "notify"):
                if k in b:
                    v = b[k]
                    if k == "delivery":
                        v = os.path.expanduser(str(v).strip())
                        try:                                   # prove the hub can write there before saving it
                            os.makedirs(v, exist_ok=True)
                            t = os.path.join(v, ".atlas-hub-write-test")
                            open(t, "w").write("ok")
                            os.remove(t)
                        except PermissionError:
                            raise ValueError(f"macOS won't let the hub write to {v}. Open System Settings → Privacy & Security → "
                                             "Full Disk Access, add python3 (the hub), then save again.")
                        except OSError as e:
                            raise ValueError(f"can't write to {v}: {e.strerror or e}")
                    if k == "run_time":
                        dt.datetime.strptime(v, "%H:%M")
                    s.set_setting(k, v)
            HUB._client = None
            write_hub_manifest(s, s.setting("delivery"))
            return {"ok": True}
        if p == "/api/dataset/save":
            d = b["dataset"]
            key = (d.get("key") or "").strip()
            if not key or not d.get("entity") or not d.get("name"):
                raise ValueError("a dataset needs a short key, the entity and the API name")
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
            s.delete_dataset(b["key"])
            return {"ok": True}
        if p == "/api/dataset/check":
            d = s.dataset(b["key"])
            try:
                res = HUB.puller().check(d)
                return {"ok": True, "columns": res["columns"], "rows": res["rows"][:5]}
            except api.ApiError as e:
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
                    s.update(d["key"], check_status="failed", check_msg=str(e)[:300], check_at=now())
                    out[d["key"]] = str(e)[:300]
            return {"ok": True, "results": out}
        if p == "/api/run":
            keys_ = b.get("keys") or ([b["key"]] if b.get("key") else HUB.due())
            return {"ok": True, "queued": [k for k in keys_ if HUB.enqueue(k, b.get("trigger", "manual"))]}
        if p == "/api/alerts/clear":
            s.clear_alerts()
            return {"ok": True}
        if p == "/api/catalog/reload":
            return {"ok": True, "added": HUB.load_catalog()}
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
    threading.Thread(target=HUB.worker, daemon=True).start()
    if os.environ.get("ATLAS_HUB_NO_SCHEDULE") != "1":
        threading.Thread(target=HUB.scheduler, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Atlas Data Hub {VERSION}: http://127.0.0.1:{PORT}  (data: {HUB.home})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

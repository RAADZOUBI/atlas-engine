"""End-to-end tests against the fake data.dubai (tests/fake_api.py). Run from the project folder:

  python3 tests/run_tests.py            all checks
  python3 tests/run_tests.py --shots    also screenshot every tab into tests/shots/
"""
import csv, glob, gzip, json, os, shutil, subprocess, sys, tempfile, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
API_PORT, HUB_PORT = 8901, 8799
API = f"http://127.0.0.1:{API_PORT}"
HUB = f"http://127.0.0.1:{HUB_PORT}"
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
R = {"pass": 0, "fail": 0}


def check(name, ok, info=""):
    R["pass" if ok else "fail"] += 1
    print(("  ok   " if ok else "  FAIL ") + name + ("" if ok else f"   [{str(info)[:300]}]"), flush=True)


def req(method, url, body=None, headers=None):
    r = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                               headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with OPENER.open(r, timeout=60) as f:
            raw = f.read()
            return f.status, raw
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def hub(path, body=None):
    st, raw = req("POST", HUB + path, body or {}, {"X-Atlas-Hub": "1"})
    return json.loads(raw)


def state():
    return json.loads(req("GET", HUB + "/api/state")[1])


def wait_idle(timeout=120):
    t = time.time()
    while time.time() - t < timeout:
        s = state()
        if not s["running"] and not s["queue"]:
            return s
        time.sleep(0.3)
    raise TimeoutError


def ds(s, key):
    return next(d for d in s["datasets"] if d["key"] == key)


def rows_of(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def wait_up(url):
    for _ in range(100):
        try:
            req("GET", url)
            return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError("did not start: " + url)


def main():
    tmp = tempfile.mkdtemp(prefix="hubtest-")
    home, delivery = os.path.join(tmp, "home"), os.path.join(tmp, "Atlas Data")
    env = {**os.environ, "ATLAS_HUB_HOME": home, "ATLAS_HUB_PORT": str(HUB_PORT), "ATLAS_HUB_API_BASE": API,
           "ATLAS_HUB_MIN_INTERVAL": "0", "ATLAS_HUB_NO_SCHEDULE": "1", "ATLAS_HUB_RETRY_WAIT": "0", "HOME": tmp}
    fake = subprocess.Popen([sys.executable, os.path.join(ROOT, "tests", "fake_api.py"), str(API_PORT)])
    app = subprocess.Popen([sys.executable, "-m", "hub"], cwd=ROOT, env=env)
    try:
        wait_up(API + "/x")
        wait_up(HUB + "/")
        run(home, delivery, tmp)
        if "--shots" in sys.argv:
            shots()
    finally:
        app.terminate(); fake.terminate()
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{R['pass']} passed, {R['fail']} failed")
    sys.exit(1 if R["fail"] else 0)


def run(home, delivery, tmp):
    print("page and safety")
    st, raw = req("GET", HUB + "/")
    check("the page loads", st == 200 and b"Atlas" in raw)
    st, _ = req("GET", HUB + "/api/state", headers={"Host": "evil.example:8799"})
    check("another host name is refused (DNS rebinding)", st == 403, st)
    st, _ = req("POST", HUB + "/api/run", {})
    check("an action without the hub's header is refused", st == 403, st)
    s = state()
    check("the starting list is loaded", len(s["datasets"]) >= 30, len(s["datasets"]))
    check("the population dataset's name is marked confirmed", ds(s, "stats_population_community")["check_status"] == "confirmed name")

    print("keys")
    r = hub("/api/keys/test")
    check("testing with no keys says which keys are missing", r.get("ok") is False and "Keys missing" in r["error"], r)
    hub("/api/keys", {"set": {"app_identifier": "TESTAPP", "client_id": "cid", "client_secret": "WRONGSECRET-1234"}})
    r = hub("/api/keys/test")
    check("wrong secret: data.dubai's refusal is shown", r.get("ok") is False and "refused the keys" in r["error"], r)
    hub("/api/keys", {"set": {"client_secret": "sec"}})
    time.sleep(0.1)
    r = hub("/api/keys/test")
    check("right keys: token and health check pass", r.get("ok") is True and r["health"] == {"status": "UP"}, r)
    s = state()
    raw = json.dumps(s)
    check("the page never receives a key's full value", "TESTAPP" not in raw and '"cid"' not in raw and "WRONGSECRET" not in raw)
    check("key status shows set and the last 4", s["keys"]["app_identifier"]["set"] and s["keys"]["app_identifier"]["tail"] == "····", s["keys"])
    kf = os.path.join(home, "keys.json")
    check("test-mode key file is private (0600)", oct(os.stat(kf).st_mode & 0o777) == "0o600", oct(os.stat(kf).st_mode))

    print("settings")
    r = hub("/api/settings", {"delivery": delivery, "run_time": "02:30"})
    check("delivery folder set", r.get("ok") and state()["settings"]["delivery"] == delivery, r)
    r = hub("/api/settings", {"run_time": "25:99"})
    check("a bad run time is refused", r.get("ok") is False, r)

    print("check names")
    r = hub("/api/check_all")
    res = r["results"]
    check("transactions name works", res.get("dld_transactions") == "ok", res.get("dld_transactions"))
    check("population name works", res.get("stats_population_community") == "ok")
    bad = [k for k, v in res.items() if v != "ok"]
    check("unknown names fail with data.dubai's message", len(bad) >= 25 and "not found" in res[bad[0]], res[bad[0]] if bad else res)
    s = state()
    check("columns are saved from the check", "instance_date" in ds(s, "dld_transactions")["columns"])

    print("first pull, new records")
    hub("/api/run", {"key": "dld_transactions"})
    s = wait_idle()
    d = ds(s, "dld_transactions")
    check("first pull reads the whole history", d["last_status"] == "ok" and d["rows_total"] == 2500, d)
    parts = sorted(glob.glob(os.path.join(delivery, "dld_transactions", "parts", "*.csv.gz")))
    allrows = [r for p in parts for r in rows_of(p)]
    check("parts hold every record once", len(allrows) == 2500 and len({r["transaction_id"] for r in allrows}) == 2500, len(allrows))
    m = json.load(open(os.path.join(delivery, "dld_transactions", "manifest.json")))
    check("manifest lists the files with rows and SHA-256", sum(f["rows"] for f in m["files"]) == 2500 and all(len(f["sha256"]) == 64 for f in m["files"]), m["files"])
    check("manifest has the newest date", m["last_max"] == "2026-12-09 23:23:00" or m["last_max"].startswith("2026-12-09"), m["last_max"])
    check("no unfinished .part files left", not glob.glob(os.path.join(delivery, "**", "*.part"), recursive=True))

    print("daily pull: only what's new")
    req("POST", API + "/_add?ds=dld/dld_transactions-open-api&n=50")
    time.sleep(1.1)                                      # part files are named by the second
    hub("/api/run", {"key": "dld_transactions"})
    s = wait_idle()
    d = ds(s, "dld_transactions")
    run1 = s["runs"][0]
    check("second pull finds the 50 new records", d["last_rows_new"] == 50 and d["rows_total"] == 2550, d)
    check("second pull stops early (few pages)", run1["pages"] <= 2, run1)
    parts2 = sorted(glob.glob(os.path.join(delivery, "dld_transactions", "parts", "*.csv.gz")))
    newf = [p for p in parts2 if p not in parts]
    nr = rows_of(newf[0]) if len(newf) == 1 else []
    check("one new part with exactly the 50 new records", len(newf) == 1 and len(nr) == 50 and all(int(r["transaction_id"].split("-")[-1]) > 2500 for r in nr), (newf, len(nr)))
    time.sleep(1.1)
    hub("/api/run", {"key": "dld_transactions"})
    s = wait_idle()
    d = ds(s, "dld_transactions")
    check("third pull with nothing new: 0 new, no new file", d["last_rows_new"] == 0 and len(glob.glob(os.path.join(delivery, "dld_transactions", "parts", "*.csv.gz"))) == len(parts2), d)

    print("whole-table pull")
    hub("/api/run", {"key": "stats_population_community"})
    s = wait_idle()
    d = ds(s, "stats_population_community")
    p = os.path.join(delivery, "stats_population_community", "latest.csv.gz")
    check("population: latest.csv.gz with all 320 rows", d["last_status"] == "ok" and os.path.exists(p) and len(rows_of(p)) == 320, d)
    pv = json.loads(req("GET", HUB + "/api/preview/stats_population_community")[1])
    check("preview shows rows and columns", len(pv["preview"]["rows"]) == 50 and "population" in pv["preview"]["columns"], pv.get("preview", {}).get("columns"))
    hm = json.load(open(os.path.join(delivery, "hub-manifest.json")))
    check("hub-manifest.json lists every dataset", len(hm["datasets"]) == len(s["datasets"]))

    print("failures and alerts")
    req("POST", API + "/_fail?n=20")
    hub("/api/run", {"key": "stats_population_community"})
    s = wait_idle()
    d = ds(s, "stats_population_community")
    check("a failing run is recorded as failed", d["last_status"] == "failed" and s["runs"][0]["status"] == "failed", s["runs"][0])
    check("an alert is raised", any("stats" in (a["dataset"] or "") and a["level"] == "error" for a in s["alerts"]), s["alerts"][:2])
    check("the last good file survives a failed run", len(rows_of(p)) == 320)
    req("POST", API + "/_fail?n=0")
    hub("/api/alerts/clear")
    check("alerts can be marked seen", all(a["seen"] for a in state()["alerts"]))

    print("datasets: add, edit, remove")
    r = hub("/api/dataset/save", {"dataset": {"key": "my_test", "title": "My test", "entity": "dld", "name": "nope-open-api", "mode": "full", "schedule": "manual"}})
    check("add a dataset", r.get("ok") and ds(state(), "my_test")["check_status"] == "not checked", r)
    r = hub("/api/dataset/check", {"key": "my_test"})
    check("its wrong name fails the check", r.get("ok") is False and ds(state(), "my_test")["check_status"] == "failed", r)
    hub("/api/dataset/save", {"dataset": {"key": "my_test", "title": "My test", "entity": "stats", "name": "stats_estimated_population_by_community-open-api", "mode": "full", "schedule": "manual"}})
    r = hub("/api/dataset/check", {"key": "my_test"})
    check("fixing the name makes it pass", r.get("ok") is True and ds(state(), "my_test")["check_status"] == "ok", r)
    hub("/api/dataset/toggle", {"key": "my_test", "enabled": False})
    check("turn off", ds(state(), "my_test")["enabled"] is False)
    hub("/api/dataset/delete", {"key": "my_test"})
    check("remove", not any(d["key"] == "my_test" for d in state()["datasets"]))

    print("resume a long first pull (in process)")
    resume_test(home, delivery)

    print("schedule")
    from hub.app import Hub
    import datetime as dt
    h = Hub(os.path.join(tmp, "home2"))
    h.s.set_setting("run_time", "02:30")
    t = dt.datetime(2026, 12, 11, 1, 0)
    check("daily before run time: yesterday's slot", h.last_slot("daily", t) == dt.datetime(2026, 12, 10, 2, 30))
    check("daily after run time: today's slot", h.last_slot("daily", dt.datetime(2026, 12, 11, 9)) == dt.datetime(2026, 12, 11, 2, 30))
    check("weekly: Monday", h.last_slot("weekly", t) == dt.datetime(2026, 12, 7, 2, 30))
    check("monthly: the 1st", h.last_slot("monthly", t) == dt.datetime(2026, 12, 1, 2, 30))
    check("monthly before the 1st's run: last month", h.last_slot("monthly", dt.datetime(2026, 12, 1, 1)) == dt.datetime(2026, 11, 1, 2, 30))
    check("never-run enabled datasets are due", len(h.due()) == len([d for d in h.s.datasets() if d["enabled"] and d["schedule"] != "manual"]))


def resume_test(home, delivery):
    from hub import client as api, secrets_store as keys
    from hub.store import Store, Puller
    s = Store(home)
    d = dict(s.dataset("dld_transactions"))
    d.update(key="tx_resume", last_max=None, rows_total=None, resume_page=None, columns=[], last_run_at=None, last_status=None)
    s.save_dataset(d)
    c = api.Client(API, lambda n: keys.get(home, n), min_interval=0, retry_wait=0)
    Puller.CHUNK_PAGES = 1
    pl = Puller(s, c, delivery)
    req("POST", API + "/_fail?n=10&after=2")           # pages 1 and 2 work, page 3 fails
    try:
        pl.run("tx_resume")
        check("the stopped pull fails", False)
    except api.ApiError:
        check("the stopped pull fails", True)
    d = s.dataset("tx_resume")
    files = glob.glob(os.path.join(delivery, "tx_resume", "parts", "*.csv.gz"))
    check("it saved its place (page 3) and two parts", d["resume_page"] == 3 and len(files) == 2, (d["resume_page"], files))
    req("POST", API + "/_fail?n=0")
    pl.run("tx_resume")
    d = s.dataset("tx_resume")
    allr = [r for f in glob.glob(os.path.join(delivery, "tx_resume", "parts", "*.csv.gz")) for r in rows_of(f)]
    ids = [r["transaction_id"] for r in allr]
    check("resumed to the end: every record once", d["resume_page"] is None and len(ids) == 2550 and len(set(ids)) == 2550 and d["rows_total"] == 2550,
          (d["resume_page"], len(ids), len(set(ids)), d["rows_total"]))
    m = json.load(open(os.path.join(delivery, "tx_resume", "manifest.json")))
    check("manifest counts match the files", sum(f["rows"] for f in m["files"]) == 2550 and m["rows_total"] == 2550)
    Puller.CHUNK_PAGES = 100


def shots():
    from playwright.sync_api import sync_playwright
    out = os.path.join(ROOT, "tests", "shots")
    os.makedirs(out, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"), args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 1440, "height": 1000})
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        for t in ["datasets", "keys", "runs", "data", "settings"]:
            pg.goto(f"{HUB}/#{t}")
            pg.wait_for_timeout(900)
            if t == "data":
                pg.select_option("select", "dld_transactions")
                pg.wait_for_timeout(700)
            pg.screenshot(path=os.path.join(out, f"{t}.png"), full_page=t != "datasets")
        pg.goto(f"{HUB}/#datasets")
        pg.wait_for_timeout(700)
        pg.click("text=Add dataset")
        pg.wait_for_timeout(300)
        pg.screenshot(path=os.path.join(out, "add.png"))
        check("no page errors", not errs, errs)
        b.close()


if __name__ == "__main__":
    main()

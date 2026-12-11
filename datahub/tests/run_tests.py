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
PORTAL = "11111111-2222-4333-8444-555555555555"
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
R = {"pass": 0, "fail": 0}
SHOTS = "--shots" in sys.argv


def check(name, ok, info=""):
    R["pass" if ok else "fail"] += 1
    print(("  ok   " if ok else "  FAIL ") + name + ("" if ok else f"   [{str(info)[:400]}]"), flush=True)


def req(method, url, body=None, headers=None):
    r = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                               headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with OPENER.open(r, timeout=120) as f:
            return f.status, f.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def hub(path, body=None):
    return json.loads(req("POST", HUB + path, body or {}, {"X-Atlas-Hub": "1"})[1])


def state():
    return json.loads(req("GET", HUB + "/api/state")[1])


def wait_idle(timeout=180):
    t = time.time()
    while time.time() - t < timeout:
        s = state()
        if not s["running"] and not s["queue"]:
            return s
        time.sleep(0.2)
    raise TimeoutError


def wait_pulling(key, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        s = state()
        d = ds(s, key)
        if d["running"] and d["live"] and d["live"].get("phase") == "pulling":
            return d
        time.sleep(0.05)
    raise TimeoutError(key)


def ds(s, key):
    return next((d for d in s["datasets"] if d["key"] == key), None)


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


def seed_v1(home):
    """a hub database as v1 left it: 33 catalog datasets with guessed names, none checked"""
    from hub.store import Store
    s = Store(home)
    for c in json.load(open(os.path.join(ROOT, "hub", "catalog.json")))["datasets"]:
        d = {k: v for k, v in c.items() if k != "confirmed"}
        d.update(enabled=True, check_status="not checked", columns=[], last_run_at="2026-12-11 10:00:00", last_status="failed")
        s.save_dataset(d)
        rid = s.start_run(d["key"], "schedule")
        s.end_run(rid, status="failed", error="Keys missing: add the application identifier, client ID and client secret on the Keys page.")
        s.alert(d["key"], "error", d["title"] + ": Keys missing")


def main():
    tmp = tempfile.mkdtemp(prefix="hubtest-")
    home, delivery = os.path.join(tmp, "home"), os.path.join(tmp, "Atlas Data")
    seed_v1(home)
    env = {**os.environ, "ATLAS_HUB_HOME": home, "ATLAS_HUB_PORT": str(HUB_PORT), "ATLAS_HUB_API_BASE": API,
           "ATLAS_HUB_MIN_INTERVAL": "0.04", "ATLAS_HUB_TIMEOUT": "2", "ATLAS_HUB_NO_SCHEDULE": "1", "ATLAS_HUB_RETRY_WAIT": "0", "HOME": tmp}
    fake = subprocess.Popen([sys.executable, os.path.join(ROOT, "tests", "fake_api.py"), str(API_PORT)])
    app = subprocess.Popen([sys.executable, "-m", "hub"], cwd=ROOT, env=env)
    try:
        wait_up(API + "/x")
        wait_up(HUB + "/")
        run(home, delivery, tmp)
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

    print("upgrade from v1")
    s = state()
    keys_ = {d["key"] for d in s["datasets"]}
    check("v1's unchecked guesses are removed", "dld_valuations" not in keys_, keys_)
    check("confirmed datasets are there: transactions, rent, population",
          {"dld_transactions", "dld_rent_contracts", "stats_population_community"} <= keys_, keys_)
    check("…including the ones v1 ran and failed with no keys, with their runs and alerts", len(s["runs"]) == 3 and
          not any(a["dataset"] not in keys_ for a in s["alerts"]) and all(a["seen"] for a in s["alerts"]), (len(s["runs"]), s["alerts"][:2]))
    check("the rest are suggestions with page links", len(s["suggestions"]) == 29 and all(x["page"] for x in s["suggestions"]), len(s["suggestions"]))
    check("setup at first: not connected, no datasets checked, no runs; folder checked on start",
          [x["done"] for x in s["setup"]] == [False, True, False, False], s["setup"])
    if SHOTS:
        shots(["home"], "start_")

    print("connect")
    r = hub("/api/run", {})
    check("running before connecting is refused with a clear reason", r.get("ok") is False and "Connect first" in r["error"], r)
    r = hub("/api/connect", {"token": "abc"})
    check("a too-short token is refused", r.get("ok") is False and "too short" in r["error"], r)
    r = hub("/api/connect", {"token": "99999999-2222-4333-8444-555555555555"})
    check("a wrong token: refused, with data.dubai's answer", r.get("ok") is False and "refused the token" in r["message"] and "401" in r["message"], r)
    check("not marked connected", not state()["settings"]["connected_at"])
    r = hub("/api/connect", {"token": PORTAL})
    check("the portal token connects with real records from 2 datasets",
          r.get("ok") is True and len(r["results"]) == 2 and all(x["ok"] for x in r["results"]), r)
    s = state()
    check("Connect checks paging", "Paging works" in r["message"], r["message"])
    check("the page sees 'token' mode and only the last 4", s["keys"]["_mode"] == "token" and s["keys"]["bearer_token"]["tail"] == "5555"
          and PORTAL not in json.dumps(s), s["keys"])
    check("setup step 1 done", s["setup"][0]["done"])
    check("the token's file is private (0600)", oct(os.stat(os.path.join(home, "keys.json")).st_mode & 0o777) == "0o600")
    r = hub("/api/connect", {})
    check("Test again works with the saved token", r.get("ok") is True, r)

    from hub.app import Hub
    check("Start queues every dataset that hasn't pulled yet, even if the schedule says not due",
          sorted(Hub(home).due(unfinished=True)) == ["dld_rent_contracts", "dld_transactions", "stats_population_community"])

    print("client credentials (advanced)")
    hub("/api/keys", {"set": {"app_identifier": "TESTAPP", "client_id": "cid", "client_secret": "WRONGSECRET1"}})
    r = hub("/api/connect", {})
    check("all three set: they're used, and a wrong secret is reported", r.get("ok") is False and "client ID and secret" in r["message"], r)
    hub("/api/keys", {"set": {"client_secret": "sec"}})
    r = hub("/api/connect", {})
    check("right client credentials connect", r.get("ok") is True and r["mode"] == "client", r)
    hub("/api/keys", {"remove": ["app_identifier", "client_id", "client_secret"]})
    r = hub("/api/connect", {})
    check("removing them falls back to the token", r.get("ok") is True and r["mode"] == "token", r)

    print("folder")
    r = hub("/api/settings", {"delivery": delivery, "run_time": "02:30"})
    check("delivery folder checked and saved", r.get("ok") and state()["setup"][1]["done"], r)
    r = hub("/api/settings", {"run_time": "25:99"})
    check("a bad run time is refused", r.get("ok") is False, r)
    open(os.path.join(tmp, "afile"), "w").write("x")
    r = hub("/api/settings", {"delivery": os.path.join(tmp, "afile", "x")})
    check("an unwritable folder is refused with a reason", r.get("ok") is False and r["error"], r)
    check("…and the good folder stays", state()["settings"]["delivery"] == delivery)
    hub("/api/settings", {"delivery": delivery})

    print("add datasets by link")
    r = hub("/api/dataset/add_links", {"text": "nothing here"})
    check("text without a link: clear message", r.get("ok") is False and "API Endpoint" in r["error"], r)
    r = hub("/api/dataset/add_links", {"text": "https://apis.data.dubai/open/dm/dm_communities-open-api\n"
                                                "https://apis.data.dubai/open/dm/dm_nope-open-api  https://apis.data.dubai/open/dm/dm_communities-open-api"})
    res = {x["key"]: x for x in r.get("results", [])}
    check("two links read (repeats ignored)", len(r.get("results", [])) == 2, r)
    check("a known dataset keeps the Atlas settings and works", res.get("dm_communities", {}).get("ok") and
          ds(state(), "dm_communities")["title"] == "Communities", res)
    check("an unknown name is added and shown as failing, with the reason", res.get("dm_nope", {}).get("ok") is False and "not found" in res["dm_nope"]["msg"], res)
    hub("/api/dataset/delete", {"key": "dm_nope"})
    r = hub("/api/dataset/add_links", {"text": "https://apis.data.dubai/open/dha/dha_sheryan_facility_detail_v2-open-api", "for_key": "dha_facilities"})
    d = ds(state(), "dha_facilities")
    check("a suggestion pasted with its real name keeps the suggestion's settings",
          r["results"][0]["ok"] and d and d["name"] == "dha_sheryan_facility_detail_v2-open-api" and d["title"].startswith("Sheryan"), r)
    check("it leaves the suggestions list", not any(x["key"] == "dha_facilities" for x in state()["suggestions"]))
    r = hub("/api/dataset/add_links", {"text": "https://apis.data.dubai/open/dm/dm_communities-open-api"})
    check("pasting one that's there says so", r["results"][0]["added"] is False and r["results"][0]["ok"], r)

    print("first pull, new records")
    hub("/api/run", {"key": "dld_transactions"})
    s = wait_idle()
    d = ds(s, "dld_transactions")
    check("first pull reads the whole history", d["last_status"] == "ok" and d["rows_total"] == 2500, d)
    check("it measured the size first (2,500)", d["expected_rows"] == 2500, d["expected_rows"])
    parts = sorted(glob.glob(os.path.join(delivery, "dld_transactions", "parts", "*.csv.gz")))
    allrows = [r for p in parts for r in rows_of(p)]
    check("parts hold every record once", len(allrows) == 2500 and len({r["transaction_id"] for r in allrows}) == 2500, len(allrows))
    m = json.load(open(os.path.join(delivery, "dld_transactions", "manifest.json")))
    check("manifest lists files with rows and SHA-256", sum(f["rows"] for f in m["files"]) == 2500 and all(len(f["sha256"]) == 64 for f in m["files"]))
    check("no unfinished .part files left", not glob.glob(os.path.join(delivery, "**", "*.part"), recursive=True))

    print("daily pull: only what's new")
    req("POST", API + "/_add?ds=dld/dld_transactions-open-api&n=50")
    time.sleep(1.1)
    hub("/api/run", {"key": "dld_transactions"})
    s = wait_idle()
    d = ds(s, "dld_transactions")
    check("second pull finds the 50 new records and stops early", d["last_rows_new"] == 50 and d["rows_total"] == 2550 and s["runs"][0]["pages"] <= 2,
          (d["last_rows_new"], s["runs"][0]))
    time.sleep(1.1)
    hub("/api/run", {"key": "dld_transactions"})
    d = ds(wait_idle(), "dld_transactions")
    check("third pull with nothing new: 0 new", d["last_rows_new"] == 0, d)

    print("pause and resume a big first pull (rent, new records)")
    hub("/api/run", {"key": "dld_rent_contracts"})
    d = wait_pulling("dld_rent_contracts")
    check("live progress: % and expected size while pulling", d["live"]["expected"] == 30500 and d["live"]["pct"] is not None, d["live"])
    hub("/api/pause", {"key": "dld_rent_contracts"})
    s = wait_idle()
    d = ds(s, "dld_rent_contracts")
    check("paused: saved its place", d["paused"] and d["resume_page"] and d["last_status"] == "paused" and s["runs"][0]["status"] == "paused", d)
    check("paused datasets aren't run by the schedule", "dld_rent_contracts" not in hub_due(home))
    r = hub("/api/run", {"key": "dld_rent_contracts"})
    check("Run on a paused dataset does nothing until Resume", r["queued"] == [], r)
    hub("/api/resume", {"key": "dld_rent_contracts"})
    d = ds(wait_idle(), "dld_rent_contracts")
    ids = [(r["contract_id"], r["line_number"]) for p in glob.glob(os.path.join(delivery, "dld_rent_contracts", "parts", "*.csv.gz")) for r in rows_of(p)]
    check("resumed to the end: all 30,500 records once", d["last_status"] == "ok" and d["rows_total"] == 30500 and len(ids) == 30500 and len(set(ids)) == 30500,
          (d["last_status"], d["rows_total"], len(ids), len(set(ids))))
    time.sleep(1.1)
    hub("/api/run", {"key": "dld_rent_contracts"})
    s = wait_idle()
    d = ds(s, "dld_rent_contracts")
    check("next pull with future-dated contracts: 0 new, few pages", d["last_rows_new"] == 0 and s["runs"][0]["pages"] <= 3, (d["last_rows_new"], s["runs"][0]))

    print("pause and resume a whole-table pull")
    hub("/api/run", {"key": "dm_communities"})
    wait_pulling("dm_communities")
    hub("/api/pause", {"key": "dm_communities"})
    d = ds(wait_idle(), "dm_communities")
    check("paused with the unfinished file kept", d["paused"] and d["resume_page"] and os.path.exists(os.path.join(delivery, "dm_communities", "latest.csv.gz.part")), d)
    hub("/api/resume", {"key": "dm_communities"})
    d = ds(wait_idle(), "dm_communities")
    rows = rows_of(os.path.join(delivery, "dm_communities", "latest.csv.gz"))
    check("resumed: latest.csv.gz has all 12,345 rows once", d["last_status"] == "ok" and len(rows) == 12345 and len({r["community_number"] for r in rows}) == 12345,
          (d["last_status"], len(rows)))
    check("no .part left after it finished", not os.path.exists(os.path.join(delivery, "dm_communities", "latest.csv.gz.part")))

    print("whole-table pull, preview, manifests")
    hub("/api/run", {"key": "stats_population_community"})
    s = wait_idle()
    p = os.path.join(delivery, "stats_population_community", "latest.csv.gz")
    check("population: 320 rows", ds(s, "stats_population_community")["last_status"] == "ok" and len(rows_of(p)) == 320)
    pv = json.loads(req("GET", HUB + "/api/preview/stats_population_community")[1])
    check("preview shows rows and columns", len(pv["preview"]["rows"]) == 50 and "population" in pv["preview"]["columns"])
    hm = json.load(open(os.path.join(delivery, "hub-manifest.json")))
    check("hub-manifest.json lists every dataset", len(hm["datasets"]) == len(s["datasets"]))
    check("setup: all 4 steps done", all(x["done"] for x in s["setup"]), s["setup"])

    print("paging detection")
    req("POST", API + "/_paging?mode=offset")
    r = hub("/api/connect", {})
    check("a gateway that ignores page numbers is detected (limit/offset)", r.get("ok") and "limit/offset" in r["message"]
          and state()["settings"]["paging"] == "offset", r.get("message"))
    hub("/api/run", {"key": "stats_population_community"})
    wait_idle()
    rows = rows_of(p)
    check("…and a pull in that mode gets every row once", len(rows) == 320 and len({(r["community_name"], r["year"]) for r in rows}) == 320, len(rows))
    req("POST", API + "/_paging?mode=page")
    r = hub("/api/connect", {})
    check("back to page numbers when they work", state()["settings"]["paging"] == "page", r.get("message"))

    print("slow deep pages while measuring")
    req("POST", API + "/_slow?from_page=16")
    hub("/api/run", {"key": "dm_communities"})
    d = ds(wait_idle(), "dm_communities")
    req("POST", API + "/_slow?from_page=0")
    check("a timeout while measuring doesn't stop the pull", d["last_status"] == "ok" and d["rows_total"] == 12345, (d["last_status"], d["rows_total"]))

    print("speed test")
    req("POST", API + "/_slow?order=1")
    r = hub("/api/speedtest", {"key": "dld_transactions"})
    t0 = time.time()
    while time.time() - t0 < 120 and (not state().get("speedtest") or state()["speedtest"].get("running")):
        time.sleep(0.3)
    req("POST", API + "/_slow?order=0")
    sp = state()["speedtest"]
    res = {x["name"]: x for x in sp["results"]}
    check("speed test times every kind of call", r.get("ok") and len(sp["results"]) >= 7, sp)
    check("…plain pages work, slow newest-first calls show as timed out", res["1,000 records"]["ok"] and
          not res["1,000 newest by instance_date"]["ok"] and "timed out" in res["1,000 newest by instance_date"]["error"], res)
    dg = req("GET", HUB + "/api/diagnostics")[1].decode()
    check("speed test results are in the diagnostics", "Speed test (Real Estate Transactions" in dg and "1,000 newest by instance_date" in dg)

    print("failures, alerts, diagnostics")
    req("POST", API + "/_fail?n=20")
    hub("/api/run", {"key": "stats_population_community"})
    s = wait_idle()
    check("a failing run is recorded and alerted", ds(s, "stats_population_community")["last_status"] == "failed"
          and any(a["level"] == "error" for a in s["alerts"]), s["runs"][0])
    check("the last good file survives", len(rows_of(p)) == 320)
    req("POST", API + "/_fail?n=0")
    dg = req("GET", HUB + "/api/diagnostics")[1].decode()
    check("diagnostics: state and errors, never the token", "Datasets:" in dg and "Recent runs:" in dg and PORTAL not in dg and "token set" in dg, dg[:300])
    if SHOTS:
        shots(["home", "datasets", "runs", "data", "connection", "settings"])
    hub("/api/alerts/clear")

    print("resume after a crash (in process)")
    resume_test(home, delivery)

    print("schedule")
    from hub.app import Hub
    import datetime as dt
    h = Hub(os.path.join(tmp, "home2"))
    h.s.set_setting("run_time", "02:30")
    t = dt.datetime(2026, 12, 11, 1, 0)
    check("daily before run time: yesterday's slot", h.last_slot("daily", t) == dt.datetime(2026, 12, 10, 2, 30))
    check("weekly: Monday", h.last_slot("weekly", t) == dt.datetime(2026, 12, 7, 2, 30))
    check("monthly: the 1st", h.last_slot("monthly", t) == dt.datetime(2026, 12, 1, 2, 30))
    check("a fresh hub starts with the 3 confirmed datasets, all due", sorted(h.due()) == ["dld_rent_contracts", "dld_transactions", "stats_population_community"], h.due())


def hub_due(home):
    from hub.app import Hub
    return Hub(home).due()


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
    calls0 = json.loads(req("POST", API + "/_calls")[1])["data"]
    req("POST", API + "/_fail?n=10&after=6")             # measuring (~4 calls) and 2 pages work, then it fails
    try:
        pl.run("tx_resume")
        check("the interrupted pull fails", False)
    except api.ApiError:
        check("the interrupted pull fails", True)
    d = s.dataset("tx_resume")
    check("it saved its place", (d["resume_page"] or 0) >= 2, d["resume_page"])
    req("POST", API + "/_fail?n=0")
    pl.run("tx_resume")
    d = s.dataset("tx_resume")
    ids = [r["transaction_id"] for f in glob.glob(os.path.join(delivery, "tx_resume", "parts", "*.csv.gz")) for r in rows_of(f)]
    check("resumed to the end: every record once", d["resume_page"] is None and len(ids) == 2550 and len(set(ids)) == 2550 and d["rows_total"] == 2550,
          (d["resume_page"], len(ids), len(set(ids)), d["rows_total"]))
    Puller.CHUNK_PAGES = 100
    s.delete_dataset("tx_resume")


def shots(tabs, prefix=""):
    from playwright.sync_api import sync_playwright
    out = os.path.join(ROOT, "tests", "shots")
    os.makedirs(out, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=os.environ.get("CHROME", "/usr/bin/google-chrome"), args=["--no-sandbox"])
        pg = b.new_page(viewport={"width": 1440, "height": 1000})
        errs = []
        pg.on("pageerror", lambda e: errs.append(str(e)))
        pg.on("console", lambda m: errs.append(m.text) if m.type == "error" else None)
        for t in tabs:
            pg.goto(f"{HUB}/#{t}")
            pg.wait_for_timeout(1200)
            if t == "data":
                pg.select_option("#dsel", "dld_rent_contracts")
                pg.wait_for_timeout(800)
            if t == "datasets":                          # typing survives the page's refresh
                pg.fill("#links", "https://apis.data.dubai/open/x/y")
                pg.wait_for_timeout(3000)
                check("typed text survives the auto-refresh", pg.input_value("#links") == "https://apis.data.dubai/open/x/y")
                pg.fill("#links", "")
            pg.screenshot(path=os.path.join(out, f"{prefix}{t}.png"), full_page=True)
        check(f"no page errors ({prefix or 'end'})", not errs, errs)
        b.close()


if __name__ == "__main__":
    main()

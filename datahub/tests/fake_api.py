"""A stand-in for apis.data.dubai, for tests: the same token, health and /open/<entity>/<name> calls and answers.

  python3 tests/fake_api.py 8901
Keys it accepts: the portal access token 11111111-2222-4333-8444-555555555555 in the x-gateway-apikey header, or
application identifier TESTAPP + client ID cid + client secret sec (for a 1-hour gateway token).
POST /_add?ds=dld/dld_transactions-open-api&n=50 adds new records; /_fail?n=3 makes the next n data calls fail with 503.
"""
import datetime as dt, json, random, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

random.seed(7)
LOCK = threading.Lock()
PORTAL = "11111111-2222-4333-8444-555555555555"
TOKENS = set()
PAGING = {"mode": "page"}
SLOW = {"from_page": 0, "order": False}
FAIL = {"n": 0, "after": 0}
CALLS = {"data": 0}


def make_tx(n, start_id=1, end=dt.datetime(2026, 12, 10)):
    rows = []
    for i in range(n):
        t = end - dt.timedelta(minutes=37 * (n - i))
        rows.append({"transaction_id": f"1-11-{start_id + i}", "instance_date": t.strftime("%Y-%m-%d %H:%M:%S"),
                     "trans_group_en": random.choice(["Sales", "Mortgages", "Gifts"]), "area_name_en": random.choice(["Business Bay", "Jumeirah Village Circle", "Marsa Dubai"]),
                     "actual_worth": round(random.uniform(4e5, 9e6), 2), "rooms_en": random.choice(["Studio", "1 B/R", "2 B/R", "3 B/R"])})
    return rows


def make_rent(n):
    out = []
    for i in range(n):
        t = dt.datetime(2026, 12, 20) - dt.timedelta(hours=3 * i)          # some contracts start in the future
        out.append({"contract_id": f"CNT{100000 + i // 2}", "line_number": str(1 + i % 2), "contract_start_date": t.strftime("%Y-%m-%d"),
                    "annual_amount": 40000 + i % 90000, "area_name_en": random.choice(["Business Bay", "Al Barsha First"])})
    return out


DATA = {
    "dld/dld_transactions-open-api": make_tx(2500),
    "dld/dld_rent_contracts-open-api": make_rent(30500),
    "dha/dha_sheryan_facility_detail_v2-open-api": [{"facility_id": str(i), "facility_name": f"Clinic {i}"} for i in range(70)],
    "dm/dm_communities-open-api": [{"community_number": str(i), "community_name": f"Comm {i}"} for i in range(12345)],
    "stats/stats_estimated_population_by_community-open-api": [
        {"community_name": f"Community {i}", "year": y, "population": 1000 + i * 37 + (y - 2018) * 11} for i in range(40) for y in range(2018, 2026)],
}


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def j(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n)
        if u.path == "/secure/ssis/dubaiai/gatewaytoken/1.0.0/getAccessToken":
            b = json.loads(body or b"{}")
            if self.headers.get("x-DDA-SecurityApplicationIdentifier") != "TESTAPP" or b.get("client_id") != "cid" or b.get("client_secret") != "sec":
                return self.j(401, {"error": "invalid_client", "error_description": "Client authentication failed"})
            tok = f"tok{random.randint(1, 10**9)}"
            TOKENS.add(tok)
            return self.j(200, {"access_token": tok, "token_type": "Bearer", "expires_in": 3600})
        q = parse_qs(u.query)
        if u.path == "/_add":
            ds = q["ds"][0]
            with LOCK:
                rows = DATA[ds]
                last = int(rows[-1]["transaction_id"].split("-")[-1])
                new = make_tx(int(q["n"][0]), last + 1, dt.datetime(2026, 12, 11, 23))
                DATA[ds] = rows + new
            return self.j(200, {"added": len(new)})
        if u.path == "/_fail":
            FAIL["n"] = int(q["n"][0])
            FAIL["after"] = int(q.get("after", ["0"])[0])
            return self.j(200, {})
        if u.path == "/_slow":
            SLOW["from_page"] = int(q.get("from_page", ["0"])[0])
            SLOW["order"] = q.get("order", ["0"])[0] == "1"
            return self.j(200, SLOW)
        if u.path == "/_paging":
            PAGING["mode"] = q["mode"][0]
            return self.j(200, PAGING)
        if u.path == "/_calls":
            return self.j(200, CALLS)
        self.j(404, {"message": "not found"})

    def do_GET(self):
        u = urlparse(self.path)
        auth = self.headers.get("Authorization", "")
        portal = self.headers.get("x-gateway-apikey") == PORTAL       # the portal token goes in x-gateway-apikey, not Bearer
        if not portal and not (auth.startswith("Bearer ") and auth[7:] in TOKENS):
            return self.j(401, {"message": "Invalid Credentials"})
        if u.path == "/secure/ddads/healthcheck/1.0.0/health":
            return self.j(200, {"status": "UP"})
        if u.path.startswith("/open/"):
            CALLS["data"] += 1
            if FAIL["n"] > 0:
                if FAIL["after"] > 0:
                    FAIL["after"] -= 1
                else:
                    FAIL["n"] -= 1
                    return self.j(503, {"message": "Service Unavailable"})
            ent, name = u.path.split("/")[2:4]
            ds = f"{ent}/{name}"
            if ds not in DATA:
                return self.j(404, {"status": "error", "status_code": 404, "message": f"Dataset '{name}' for entity '{ent}' not found."})
            q = parse_qs(u.query)
            if (SLOW["from_page"] and int(q.get("page", ["1"])[0]) >= SLOW["from_page"]) or (SLOW["order"] and "order_by" in q):
                import time; time.sleep(2.5)                              # deep pages slower than the client waits
            rows = list(DATA[ds])
            if "order_by" in q:
                rows.sort(key=lambda r: str(r.get(q["order_by"][0], "")), reverse=q.get("order_dir", ["asc"])[0] == "desc")
            if PAGING["mode"] == "offset":                               # a gateway that ignores page/pageSize
                lim, off = int(q.get("limit", ["1000"])[0]), int(q.get("offset", ["0"])[0])
                return self.j(200, {"results": rows[off: off + min(lim, 1000)]})
            page, size = int(q.get("page", ["1"])[0]), int(q.get("pageSize", ["1000"])[0])
            return self.j(200, {"results": rows[(page - 1) * size: page * size]})
        self.j(404, {"message": "not found"})


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()

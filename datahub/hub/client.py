"""The data.dubai API, as its guides describe it (HowToUseAPI, SDG-DDADS-OpenAPI v2.1):

  token   POST {base}/secure/ssis/dubaiai/gatewaytoken/1.0.0/getAccessToken
          headers Content-Type: application/json, x-DDA-SecurityApplicationIdentifier: <application identifier>
          body    {"grant_type": "client_credentials", "client_id": ..., "client_secret": ...}  -> access_token, 1 hour
  health  GET  {base}/secure/ddads/healthcheck/1.0.0/health
  data    GET  {base}/open/{entity}/{dataset_name}?page=&pageSize=&order_by=&order_dir=&filter=&column=
          Authorization: Bearer <token> (client credentials), or x-gateway-apikey: <Access Token> (the token from a
          dataset's API Access popup, per the dataset page's "How to use?"; it doesn't expire);
          up to 1,000 records a page; 60 requests a minute; 30-second timeout;
          reachable only from inside the UAE.
Standard library only, so the hub installs without extra packages.
"""
import json, ssl, threading, time, urllib.error, urllib.parse, urllib.request

PROD, STAGING = "https://apis.data.dubai", "https://stg-apis.data.dubai"
PAGE = 1000


class ApiError(Exception):
    """kind: network (couldn't reach data.dubai), auth (refused the token or keys), keys (none saved), name (dataset not
    found), api (anything else)"""

    def __init__(self, msg, status=None, body=None, kind="api"):
        super().__init__(msg)
        self.status, self.body, self.kind = status, body, kind


class Client:
    def __init__(self, base, get_key, min_interval=1.05, timeout=45, user_agent="AtlasDataHub/1.0", retry_wait=5.0):
        self.base = base.rstrip("/")
        self.get_key = get_key                       # name -> value (from the Keychain)
        self.min_interval, self.timeout, self.ua, self.retry_wait = min_interval, timeout, user_agent, retry_wait
        self._tok, self._exp, self._last = None, 0.0, 0.0
        self._lock = threading.Lock()
        self.calls = 0
        self.paging = "page"

    # -- plumbing ---------------------------------------------------------------------------------------------------
    def _wait(self):                                  # stay under 60 requests a minute, across all datasets
        with self._lock:
            dt = time.time() - self._last
            if dt < self.min_interval:
                time.sleep(self.min_interval - dt)
            self._last = time.time()

    def _http(self, method, url, headers=None, body=None):
        self._wait()
        self.calls += 1
        req = urllib.request.Request(url, data=body, method=method, headers={"Accept": "application/json", "User-Agent": self.ua, **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=ssl.create_default_context()) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else None)
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                j = json.loads(raw)
            except ValueError:
                j = {"message": raw[:300].decode("utf-8", "replace")}
            return e.code, j
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise ApiError(f"couldn't reach {urllib.parse.urlparse(url).netloc} ({getattr(e, 'reason', e)}). data.dubai's API "
                           "answers only from inside the UAE: check the internet connection, and turn off any VPN.", kind="network")

    # -- token ------------------------------------------------------------------------------------------------------
    def mode(self):
        if self.get_key("client_id") and self.get_key("client_secret") and self.get_key("app_identifier"):
            return "client"
        return "token" if self.get_key("bearer_token") else None

    def token(self, force=False):
        """client mode: a 1-hour token from the gateway; token mode: the Access Token from data.dubai's API Access popup"""
        m = self.mode()
        if m is None:
            raise ApiError("No access token yet: paste the Access Token on the Connection page.", kind="keys")
        if m == "token":
            return self.get_key("bearer_token")
        if self._tok and not force and time.time() < self._exp - 60:
            return self._tok
        st, j = self._http("POST", f"{self.base}/secure/ssis/dubaiai/gatewaytoken/1.0.0/getAccessToken",
                           {"Content-Type": "application/json", "x-DDA-SecurityApplicationIdentifier": self.get_key("app_identifier")},
                           json.dumps({"grant_type": "client_credentials", "client_id": self.get_key("client_id"),
                                       "client_secret": self.get_key("client_secret")}).encode())
        if st != 200 or not (j or {}).get("access_token"):
            msg = (j or {}).get("error_description") or (j or {}).get("message") or (j or {}).get("error") or f"HTTP {st}"
            raise ApiError(f"data.dubai refused the client ID and secret (HTTP {st}: {msg})", st, j, kind="auth")
        self._tok, self._exp = j["access_token"], time.time() + int(j.get("expires_in", 3600))
        return self._tok

    def _auth_get(self, url):
        for attempt in range(4):
            tok = self.token()
            hdr = {"x-gateway-apikey": tok} if self.mode() == "token" else {"Authorization": "Bearer " + tok}
            st, j = self._http("GET", url, hdr)
            if st == 401 and attempt == 0:
                self.token(force=True)
                continue
            if st in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(self.retry_wait * (attempt + 1) * (3 if st == 429 else 1))
                continue
            return st, j
        return st, j

    def health(self):
        st, j = self._auth_get(f"{self.base}/secure/ddads/healthcheck/1.0.0/health")
        if st != 200:
            raise ApiError(f"health check failed: {(j or {}).get('message') or ('HTTP %s' % st)}", st, j)
        return j

    def page(self, entity, name, page=1, size=PAGE, order_by=None, order_dir=None, flt=None, columns=None):
        if self.paging == "offset":                  # some gateways ignore page/pageSize; the hub detects it on Connect
            q = {"limit": size, "offset": (page - 1) * size}
        else:
            q = {"page": page, "pageSize": size}
        if order_by:
            q["order_by"], q["order_dir"] = order_by, order_dir or "asc"
        if flt:
            q["filter"] = flt
        if columns:
            q["column"] = columns
        url = f"{self.base}/open/{urllib.parse.quote(entity)}/{urllib.parse.quote(name)}?{urllib.parse.urlencode(q)}"
        st, j = self._auth_get(url)
        if st == 204:
            return []
        if st != 200:
            msg = (j or {}).get("message") or (j or {}).get("error") or ""
            if st in (401, 403):
                what = "access token" if self.mode() == "token" else "keys"
                raise ApiError(f"data.dubai refused the {what} (HTTP {st}{': ' + msg if msg else ''})", st, j, kind="auth")
            if st == 404:
                raise ApiError(f"{entity}/{name}: {msg or 'not found (HTTP 404)'}", st, j, kind="name")
            raise ApiError(f"{entity}/{name}: {msg or 'HTTP %s' % st}", st, j)
        rows = (j or {}).get("results")
        if rows is None and isinstance(j, list):
            rows = j
        if rows is None:
            raise ApiError(f"{entity}/{name}: the answer had no results list")
        return rows

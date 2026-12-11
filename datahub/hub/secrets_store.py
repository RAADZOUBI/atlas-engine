"""Where the hub keeps keys: the macOS Keychain (service "Atlas Data Hub"). If the Keychain won't take a key, it goes to
a file in the hub's own folder that only you can read (0600). Values leave this module only to call data.dubai; the page
only ever sees whether a key is set and its last 4 characters.

Two ways to connect:
  token   the Access Token from a dataset's API Access popup on data.dubai (one token for every dataset you can use)
  client  application identifier + client ID + client secret, if data.dubai's team sent those; used when all three are set
"""
import json, os, shutil, subprocess, time

SERVICE = "Atlas Data Hub"
NAMES = ["bearer_token", "app_identifier", "client_id", "client_secret"]
_CACHE = {}


def _mac():
    return shutil.which("security") is not None and os.uname().sysname == "Darwin"


def _file(home):
    return os.path.join(home, "keys.json")


def _file_read(home):
    try:
        return json.load(open(_file(home)))
    except (OSError, ValueError):
        return {}


def _file_write(home, d):
    os.makedirs(home, exist_ok=True)
    fd = os.open(_file(home), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(d, fh)
    os.chmod(_file(home), 0o600)


def _kc_get(name):
    try:
        r = subprocess.run(["security", "find-generic-password", "-s", SERVICE, "-a", name, "-w"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    v = r.stdout.rstrip("\n")
    return v if r.returncode == 0 and v else None


def get(home, name):
    if _mac():
        v = _kc_get(name)
        if v:
            return v
    return _file_read(home).get(name)


def put(home, name, value):
    """saves a key and reads it back; returns where it went"""
    if name not in NAMES:
        raise ValueError("unknown key")
    value = (value or "").strip()
    if not value or any(c in value for c in "\n\r\t "):
        raise ValueError("that doesn't look like a key: it is empty or has spaces in it")
    _CACHE.clear()
    if _mac():
        try:
            r = subprocess.run(["security", "add-generic-password", "-U", "-s", SERVICE, "-a", name, "-w", value],
                               capture_output=True, text=True, timeout=15)
            if r.returncode == 0 and _kc_get(name) == value:
                d = _file_read(home)
                if name in d:
                    d.pop(name)
                    _file_write(home, d)
                return "Keychain"
        except (OSError, subprocess.SubprocessError):
            pass
    d = _file_read(home)
    d[name] = value
    _file_write(home, d)
    if _file_read(home).get(name) != value:
        raise RuntimeError("couldn't save the key")
    return "private file (Keychain refused it)" if _mac() else "private file"


def remove(home, name):
    _CACHE.clear()
    if _mac():
        try:
            subprocess.run(["security", "delete-generic-password", "-s", SERVICE, "-a", name], capture_output=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            pass
    d = _file_read(home)
    if name in d:
        d.pop(name)
        _file_write(home, d)


def status(home):
    """what the page may see: set or not, and the last 4 characters (kept 20 s, so the page's polling doesn't hit the
    Keychain every few seconds)"""
    if _CACHE.get("at", 0) > time.time() - 20 and _CACHE.get("home") == home:
        return _CACHE["out"]
    out = {}
    for n in NAMES:
        v = get(home, n)
        out[n] = {"set": bool(v), "tail": v[-4:] if v and len(v) >= 8 else ("····" if v else None)}
    trio = all(out[n]["set"] for n in ("app_identifier", "client_id", "client_secret"))
    out["_mode"] = "client" if trio else "token" if out["bearer_token"]["set"] else None
    out["_backend"] = "macOS Keychain" if _mac() else "private file (not a Mac: test mode)"
    _CACHE.update(at=time.time(), home=home, out=out)
    return out

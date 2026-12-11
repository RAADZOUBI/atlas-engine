"""Where the hub keeps keys: the macOS Keychain (service "Atlas Data Hub"). Values never leave this module except to the
data.dubai API; the web page only ever sees whether a key is set and its last 4 characters.

Off a Mac (tests, Linux) it falls back to a file readable only by its owner, and says so on the Keys page.
"""
import json, os, shutil, subprocess, time

SERVICE = "Atlas Data Hub"
NAMES = ["app_identifier", "client_id", "client_secret", "bearer_token"]
_CACHE = {}


def _mac():
    return shutil.which("security") is not None and os.uname().sysname == "Darwin"


def _file(home):
    return os.path.join(home, "keys.json")


def backend():
    return "macOS Keychain" if _mac() else "local file (not a Mac: test mode)"


def get(home, name):
    if _mac():
        r = subprocess.run(["security", "find-generic-password", "-s", SERVICE, "-a", name, "-w"], capture_output=True, text=True)
        return r.stdout.rstrip("\n") if r.returncode == 0 else None
    try:
        return json.load(open(_file(home))).get(name)
    except (OSError, ValueError):
        return None


def put(home, name, value):
    if name not in NAMES:
        raise ValueError("unknown key")
    _CACHE.clear()
    if any(c in value for c in "\n\r"):
        raise ValueError("a key can't contain line breaks")
    if _mac():
        # sent through stdin (security -i), so the value never shows in the process list
        q = value.replace("\\", "\\\\").replace('"', '\\"')
        r = subprocess.run(["security", "-i"], input=f'add-generic-password -U -s "{SERVICE}" -a "{name}" -w "{q}"\n',
                           capture_output=True, text=True)
        if r.returncode != 0 or "error" in (r.stderr or "").lower():
            raise RuntimeError("Keychain refused the key")
        if get(home, name) != value:
            raise RuntimeError("Keychain didn't keep the key; try again")
        _CACHE.clear()
        return
    os.makedirs(home, exist_ok=True)
    d = {}
    if os.path.exists(_file(home)):
        try:
            d = json.load(open(_file(home)))
        except ValueError:
            d = {}
    d[name] = value
    fd = os.open(_file(home), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as fh:
        json.dump(d, fh)


def remove(home, name):
    _CACHE.clear()
    if _mac():
        subprocess.run(["security", "delete-generic-password", "-s", SERVICE, "-a", name], capture_output=True)
        return
    try:
        d = json.load(open(_file(home)))
        d.pop(name, None)
        fd = os.open(_file(home), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            json.dump(d, fh)
    except (OSError, ValueError):
        pass


def status(home):
    """what the page may see: set or not, and the last 4 characters (kept 20 s, so the page's polling doesn't hit the
    Keychain every few seconds)"""
    if _CACHE.get("at", 0) > time.time() - 20 and _CACHE.get("home") == home:
        return _CACHE["out"]
    out = {}
    for n in NAMES:
        v = get(home, n)
        out[n] = {"set": bool(v), "tail": v[-4:] if v and len(v) >= 8 else ("····" if v else None)}
    out["_backend"] = backend()
    _CACHE.update(at=time.time(), home=home, out=out)
    return out

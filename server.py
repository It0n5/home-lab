#!/usr/bin/env python3
"""
Home lab control plane - Python runtime.
Stdlib only: no pip install, no virtualenv needed. Python 3.9+.

    python3 server.py [--port 7777] [--dir .]

SECURITY MODEL - read this before changing anything.

This process runs shell commands on behalf of a web page. That is a remote
code execution primitive if it is built carelessly, so four things hold:

  1. ALLOWLIST ONLY. The client sends an id. The id is looked up in
     lab.config.json. A command string from the client is never executed,
     concatenated, or interpolated. There is deliberately no endpoint that
     takes a command.
  2. NO SHELL. Every Popen passes an argv list with shell=False. Where a
     config entry genuinely needs a pipeline it declares "sh -c" explicitly
     as its own argv[0], and that string still comes from the config file
     on disk, never from the request.
  3. LOOPBACK ONLY. Binds 127.0.0.1. The Host header is validated on every
     request, which is what stops DNS rebinding from turning a page you
     visit into a shell on this machine.
  4. TOKEN ON WRITES. A random token is minted at boot and injected into the
     served HTML. Same-origin policy stops any other site from reading it,
     so no other site can drive this API.

If you ever bind this to 0.0.0.0, you are handing your GPU box to the network.

This file mirrors server.js exactly. Both read the same lab.config.json, so
the two runtimes cannot drift in what they are willing to execute.
"""

import argparse
import json
import mimetypes
import os
import re
import secrets
import shutil
import sys
import subprocess
import signal
import threading
import time
from urllib.parse import unquote
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# ── args ───────────────────────────────────────────────────────
ap = argparse.ArgumentParser(add_help=True)
ap.add_argument("--port", type=int, default=7777)
ap.add_argument("--dir", default=os.path.dirname(os.path.abspath(__file__)))
ARGS = ap.parse_args()

ROOT = os.path.abspath(ARGS.dir)
HOST = "127.0.0.1"
PORT = ARGS.port
TOKEN = secrets.token_hex(24)

# ── config ─────────────────────────────────────────────────────
try:
    with open(os.path.join(ROOT, "lab.config.json"), encoding="utf-8") as fh:
        CONFIG = json.load(fh)
except Exception as exc:                                    # noqa: BLE001
    raise SystemExit(f"Cannot read lab.config.json in {ROOT}\n  {exc}")

PLATFORM = "nt" if os.name == "nt" else "posix"


def applies(entry):
    """A check declaring "platforms" only applies on those. Reporting
    "sh: not installed" on Windows is worse than saying it does not apply."""
    return PLATFORM in entry.get("platforms", [PLATFORM])


CHECKS = {c["id"]: c for c in CONFIG["checks"]}
ACTIONS = {a["id"]: a for a in CONFIG["actions"]}
SCAFFOLD_DIR = os.path.join(ROOT, "scaffolds")

ID_RE = re.compile(r"^[a-z0-9-]+$")


def list_scaffolds():
    out = []
    if not os.path.isdir(SCAFFOLD_DIR):
        return out
    for name in sorted(os.listdir(SCAFFOLD_DIR)):
        d = os.path.join(SCAFFOLD_DIR, name)
        if not os.path.isdir(d):
            continue
        meta = {"id": name, "name": name, "runs": []}
        man = os.path.join(d, "lab.scaffold.json")
        if os.path.exists(man):
            try:
                with open(man, encoding="utf-8") as fh:
                    meta.update(json.load(fh))
            except Exception:                               # noqa: BLE001
                pass
        meta["id"] = name
        meta["installed"] = os.path.isdir(os.path.join(ROOT, "workspace", name))
        out.append(meta)
    return out


# ── verdict rules ──────────────────────────────────────────────
def cmp_version(a, b):
    pa = [int(x) for x in re.findall(r"\d+", str(a))]
    pb = [int(x) for x in re.findall(r"\d+", str(b))]
    for i in range(max(len(pa), len(pb))):
        x = pa[i] if i < len(pa) else 0
        y = pb[i] if i < len(pb) else 0
        if x != y:
            return -1 if x < y else 1
    return 0


def human(n):
    n = float(n)
    if n >= 1e9:
        return f"{n / 2**30:.1f} GiB"
    if n >= 1e6:
        return f"{n / 2**20:.0f} MiB"
    return str(int(n))


def judge(rule, code, out):
    text = out.strip()
    if not rule:
        return ("pass" if code == 0 else "fail", "")
    kind = rule.get("type")
    if kind == "exit_zero":
        return ("pass", text.split("\n")[0]) if code == 0 else ("fail", f"exit {code}")
    if kind == "contains":
        ok = rule["value"] in text
        return ("pass" if ok else "fail", text.split("\n")[-1] if text else "no output")
    if kind == "not_contains":
        ok = rule["value"] not in text
        return ("pass" if ok else "fail", text.split("\n")[-1] if text else "")
    if kind == "version_gte":
        m = re.search(rule.get("extract", r"([0-9.]+)"), text)
        if not m:
            return ("fail", "no version in output")
        ok = cmp_version(m.group(1), rule["value"]) >= 0
        return ("pass" if ok else "fail",
                m.group(1) + ("" if ok else f" — need {rule['value']}+"))
    if kind == "numeric_gte":
        m = re.search(rule.get("extract", r"([0-9]+)"), text)
        if not m:
            return ("fail", "no number in output")
        v = float(m.group(1))
        ok = v >= float(rule["value"])
        return ("pass" if ok else "fail",
                human(v) + ("" if ok else f" — need {human(rule['value'])}"))
    return ("fail", f"unknown rule {kind}")


# ── command construction (config-driven, never client-driven) ──
def expand(argv):
    """Expand {image} and {python}. Both come from the config or from this
    process, never from the request - the client cannot influence what a
    command expands to.

    {python} matters for scaffolds that run on the host: they need an
    interpreter and cannot know whether it is called python3, python or py here.
    sys.executable is the one we are certainly running under.
    """
    img = CONFIG["container"]["image"]
    subs = {"{image}": img,
            "{base_image}": CONFIG["container"].get("baseImage", img),
            "{python}": sys.executable}
    out = []
    for a in argv:
        if isinstance(a, str):
            for k, v in subs.items():
                a = a.replace(k, v)
        out.append(a)
    return out


def docker_path(p):
    """Docker on Windows takes forward slashes and chokes less often on them
    than on backslashes, especially once a path contains a space."""
    return p.replace("\\", "/") if os.name == "nt" else p


def build_argv(entry):
    if not entry.get("container"):
        return expand(entry["argv"])
    c = CONFIG["container"]
    ws = os.path.join(ROOT, "workspace")
    os.makedirs(ws, exist_ok=True)
    return (["docker"] + list(c["runArgs"])
            + ["-v", docker_path(ws) + ":/workspace", "-w", "/workspace", c["image"]]
            + expand(entry["argv"]))


def kill_tree(proc, sig=signal.SIGTERM):
    """Signal a whole process tree. POSIX gets the process group; Windows has
    no equivalent, so taskkill /T walks the tree. Signalling only the direct
    child leaves `sh -c ...` grandchildren - and docker containers - running."""
    if proc is None or proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/pid", str(proc.pid), "/T", "/F"],
                           capture_output=True, timeout=10)
        else:
            os.killpg(os.getpgid(proc.pid), sig)
    except Exception:                                       # noqa: BLE001
        try:
            proc.kill()
        except Exception:                                   # noqa: BLE001
            pass


_IMAGE_CHECKED = [None]


def image_present():
    """Is the derived image built? Cached; cleared when a scaffold is installed,
    since a build usually follows."""
    if _IMAGE_CHECKED[0] is not None:
        return _IMAGE_CHECKED[0]
    try:
        r = subprocess.run(["docker", "image", "inspect", CONFIG["container"]["image"],
                            "--format", "{{.Id}}"],
                           capture_output=True, timeout=15)
        _IMAGE_CHECKED[0] = r.returncode == 0
    except Exception:                                       # noqa: BLE001
        _IMAGE_CHECKED[0] = False
    return _IMAGE_CHECKED[0]


def missing_image_message():
    """Docker reports a missing LOCAL-only tag as "pull access denied", which
    reads like an auth problem and sends people to docker login. Say what it is."""
    img = CONFIG["container"]["image"]
    return [
        f"The training image {img} has not been built yet.",
        "",
        "Nothing containerised can run until it exists. It is built locally and never",
        'pulled, so Docker reports the missing tag as "pull access denied" - that is not',
        "an auth problem and docker login will not help.",
        "",
        "Build it, in the Console tab:",
        "  Control plane -> Step 1 - training image -> Install files, then Build",
        "",
        "About a minute. Pull the base image first if you have not already.",
    ]


def needs_built_image(entry):
    """True when this entry will start a container from the derived image,
    whether through `container: true` or by naming `docker run` itself.
    Guarding only the former let the trainer-image verify steps emit the raw,
    misleading error."""
    if entry.get("container"):
        return True
    a = entry.get("argv", [])
    return (a[:1] == ["docker"] and "run" in a
            and any(isinstance(x, str) and "{image}" in x for x in a))


def run(entry, on_line=None, on_start=None, cwd=None):
    if needs_built_image(entry) and not image_present():
        msg = missing_image_message()
        if on_line:
            for l in msg:
                on_line(l)
        return {"status": "fail", "code": -1, "ms": 0, "detail": "image not built",
                "output": "\n".join(msg)}
    args = build_argv(entry)
    started = time.time()
    try:
        proc = subprocess.Popen(
            args, cwd=cwd or ROOT, shell=False,                    # never an unnamed shell
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, text=True, bufsize=1,
            # Own process group, so cancelling reaches grandchildren.
            start_new_session=(os.name != "nt"),
            creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0),
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    except FileNotFoundError:
        msg = f"{args[0]} is not installed or not on PATH"
        if on_line:                 # a stream watcher must be told why
            on_line("error: " + msg)
        return {"status": "fail", "code": -1, "ms": 0, "detail": "not installed",
                "output": msg}
    except Exception as exc:                                # noqa: BLE001
        if on_line:
            on_line("error: " + str(exc))
        return {"status": "fail", "code": -1, "ms": 0, "detail": "spawn error",
                "output": str(exc)}

    if on_start:
        on_start(proc)
    lines, killed = [], ""

    def reap():
        nonlocal killed
        killed = "timed out"
        kill_tree(proc, signal.SIGKILL)

    timer = threading.Timer((entry.get("timeout", 60000)) / 1000.0, reap)
    timer.start()
    try:
        for line in proc.stdout:
            line = line.rstrip("\n")
            lines.append(line)
            if len(lines) > 4000:
                del lines[:2000]
            if on_line:
                on_line(line)
        code = proc.wait()
    finally:
        timer.cancel()

    ms = int((time.time() - started) * 1000)
    out = "\n".join(lines)
    if killed or getattr(proc, "_cancelled", False):
        detail = "cancelled" if getattr(proc, "_cancelled", False) else killed
        return {"status": "fail", "code": -9, "ms": ms, "detail": detail, "output": out}
    status, detail = judge(entry.get("verdict"), code, out)
    return {"status": status, "detail": detail, "code": code, "ms": ms, "output": out}


# ── jobs ───────────────────────────────────────────────────────
JOBS = {}
JOB_LOCK = threading.Lock()
JOB_SEQ = [0]


class Job:
    def __init__(self, jid, name):
        self.id = jid
        self.name = name
        self.lines = []
        self.done = False
        self.result = None
        self.proc = None
        self.finished_at = None
        self.cv = threading.Condition()

    def cancel(self):
        if self.proc is None or self.done:
            return False
        self.push("^C cancelling")
        self.proc._cancelled = True
        # SIGTERM first: an attached `docker run` forwards it and the container
        # shuts down. Killing the client outright would orphan the container.
        kill_tree(self.proc, signal.SIGTERM)
        threading.Timer(5.0, lambda: kill_tree(self.proc, signal.SIGKILL)).start()
        return True

    def push(self, line):
        with self.cv:
            self.lines.append(line)
            if len(self.lines) > 2000:
                del self.lines[:1000]
            self.cv.notify_all()

    def finish(self, result):
        with self.cv:
            self.done = True
            self.result = result
            self.finished_at = time.time()
            self.cv.notify_all()


def reap_jobs(max_age=600):
    """Drop finished jobs after ten minutes. Without this a long session
    accumulates every job's output buffer for the life of the process."""
    now = time.time()
    with JOB_LOCK:
        for jid in [j for j, job in JOBS.items()
                    if job.finished_at and now - job.finished_at > max_age]:
            JOBS.pop(jid, None)


def start_job(entry, cwd=None):
    with JOB_LOCK:
        JOB_SEQ[0] += 1
        jid = f"j{JOB_SEQ[0]}"
    job = Job(jid, entry.get("name", entry.get("id")))
    JOBS[jid] = job
    job.push("$ " + " ".join(build_argv(entry)))

    def worker():
        res = run(entry, on_line=job.push, on_start=lambda pr: setattr(job, "proc", pr),
                  cwd=cwd)
        job.finish(res)

    threading.Thread(target=worker, daemon=True).start()
    reap_jobs()
    return job


# ── http ───────────────────────────────────────────────────────
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript",
        ".css": "text/css", ".json": "application/json",
        ".md": "text/markdown; charset=utf-8", ".py": "text/plain; charset=utf-8",
        ".txt": "text/plain; charset=utf-8", ".svg": "image/svg+xml"}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "HomeLab"

    def log_message(self, fmt, *a):          # quiet by default
        pass

    # -- guards ------------------------------------------------
    def _host_ok(self):
        h = (self.headers.get("Host") or "").split(":")[0]
        return h in ("127.0.0.1", "localhost", "[::1]", "::1")

    def _token_ok(self):
        return self.headers.get("X-Lab-Token") == TOKEN

    # -- helpers -----------------------------------------------
    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _static(self, rel):
        # Decode first, then reject traversal. Checking before decoding lets
        # %2e%2e%2f walk straight past the filter, which is the classic way this
        # check is written wrong.
        if re.search(r"%(?![0-9A-Fa-f]{2})", rel):   # matches node's decodeURIComponent
            return self._json(400, {"error": "malformed path"})
        rel = unquote(rel)
        if ".." in re.split(r"[/\\]", rel):
            return self._json(403, {"error": "outside root"})
        full = os.path.abspath(os.path.join(ROOT, rel))
        if not (full == ROOT or full.startswith(ROOT + os.sep)):
            return self._json(403, {"error": "outside root"})
        if not os.path.isfile(full):
            return self._json(404, {"error": "not found"})
        ext = os.path.splitext(full)[1].lower()
        with open(full, "rb") as fh:
            body = fh.read()
        if ext == ".html":
            body = body.replace(
                b"</head>",
                f'<meta name="lab-token" content="{TOKEN}">\n'
                f'<meta name="lab-runtime" content="python">\n</head>'.encode())
        ctype = MIME.get(ext) or mimetypes.guess_type(full)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        """Read the body fully or refuse it. Leaving unread bytes on a
        keep-alive connection makes the next request parse them as a request
        line, which fails in a way that looks like a client bug."""
        n = int(self.headers.get("Content-Length") or 0)
        if n > 65536:
            self.send_response(413)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            return None
        if n <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except Exception:                                   # noqa: BLE001
            return {}

    # -- routes ------------------------------------------------
    def do_GET(self):                                       # noqa: N802
        if not self._host_ok():
            return self._json(403, {"error": "loopback only"})
        p = self.path.split("?")[0]

        if p == "/api/health":
            import platform, sys
            return self._json(200, {"ok": True, "runtime": "python",
                                    "version": sys.version.split()[0],
                                    "platform": platform.system().lower(), "root": ROOT,
                                    "image": CONFIG["container"]["image"],
                                    "baseImage": CONFIG["container"].get("baseImage"),
                                    "checks": len(CHECKS), "actions": len(ACTIONS)})
        if p == "/api/checks":
            return self._json(200, {"platform": PLATFORM, "checks": [{
                "id": c["id"], "name": c["name"], "why": c.get("why"), "group": c.get("group"),
                "optional": bool(c.get("optional")), "container": bool(c.get("container")),
                "remedy": c.get("remedy"), "cmd": " ".join(build_argv(c))}
                for c in CONFIG["checks"] if applies(c)]})
        if p == "/api/actions":
            return self._json(200, {"platform": PLATFORM, "actions": [{
                "id": a["id"], "name": a["name"], "note": a.get("note"),
                "container": bool(a.get("container"))}
                for a in CONFIG["actions"] if applies(a)]})
        if p == "/api/scaffolds":
            return self._json(200, {"scaffolds": list_scaffolds()})

        if p.startswith("/api/job/") and p.endswith("/stream"):
            return self._stream(p.split("/")[3])

        if p == "/":
            return self._static("homelab.html")
        return self._static(p.lstrip("/"))

    def do_POST(self):                                      # noqa: N802
        if not self._host_ok():
            return self._json(403, {"error": "loopback only"})
        if self._body() is None:                # already answered 413
            return
        if not self._token_ok():
            return self._json(403, {"error": "bad or missing token"})
        p = self.path.split("?")[0]

        if p.startswith("/api/check/"):
            raw = p[len("/api/check/"):]
            if re.search(r"%(?![0-9A-Fa-f]{2})", raw):
                return self._json(400, {"error": "malformed id"})
            c = CHECKS.get(unquote(raw))
            if not c:
                return self._json(404, {"error": "unknown check"})
            if not applies(c):
                return self._json(200, {"id": c["id"], "status": "skip", "code": 0, "ms": 0,
                                        "detail": f"not applicable on {PLATFORM}",
                                        "output": "", "remedy": c.get("altNote")})
            r = run(c)
            # An optional check that fails means "not installed", which is the
            # expected state until a scenario needs it. Red would be a lie.
            if c.get("optional") and r["status"] == "fail":
                r["status"] = "absent"
            return self._json(200, {"id": c["id"], "status": r["status"], "detail": r["detail"],
                                    "code": r["code"], "ms": r["ms"], "output": r["output"][-8000:],
                                    "remedy": None if r["status"] == "pass" else c.get("remedy")})

        if p.startswith("/api/action/"):
            raw = p[len("/api/action/"):]
            if re.search(r"%(?![0-9A-Fa-f]{2})", raw):
                return self._json(400, {"error": "malformed id"})
            a = ACTIONS.get(unquote(raw))
            if not a:
                return self._json(404, {"error": "unknown action"})
            if not applies(a):
                return self._json(400, {"error": f"not applicable on {PLATFORM}"})
            return self._json(200, {"job": start_job(a).id})

        if p.startswith("/api/job/") and p.endswith("/cancel"):
            job = JOBS.get(p.split("/")[3])
            if not job:
                return self._json(404, {"error": "no such job"})
            return self._json(200, {"cancelled": job.cancel()})

        if p.startswith("/api/scaffold/"):
            sid = p[len("/api/scaffold/"):]
            if not ID_RE.match(sid):
                return self._json(400, {"error": "bad id"})
            src = os.path.join(SCAFFOLD_DIR, sid)
            if not os.path.isdir(src):
                return self._json(404, {"error": "no such scaffold"})
            dst = os.path.join(ROOT, "workspace", sid)
            shutil.copytree(src, dst, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            _IMAGE_CHECKED[0] = None        # a build may follow; re-probe next time
            return self._json(200, {"installed": True,
                                    "path": os.path.relpath(dst, ROOT).replace("\\", "/"),
                                    "files": sorted(os.listdir(dst))})

        if p.startswith("/api/run/"):
            parts = p.split("/")
            if len(parts) < 5:
                return self._json(400, {"error": "bad path"})
            sid, rid = parts[3], parts[4]
            if not ID_RE.match(sid) or not ID_RE.match(rid):
                return self._json(400, {"error": "bad id"})
            meta = next((s for s in list_scaffolds() if s["id"] == sid), None)
            if not meta:
                return self._json(404, {"error": "no such scaffold"})
            entry = next((r for r in meta.get("runs", []) if r["id"] == rid), None)
            if not entry:
                return self._json(404, {"error": "run not declared in lab.scaffold.json"})
            if not os.path.isdir(os.path.join(ROOT, "workspace", sid)):
                return self._json(409, {"error": "scaffold not installed yet"})
            # Paths in a manifest are relative to the workspace. Container runs
            # get that free from `-w /workspace`; host runs have to be told, or
            # they resolve against the lab root and every path is wrong.
            # Anything that runs `docker build` may have just created the image.
            # A cached "missing" from before the build would keep reporting it
            # absent for the rest of the session - the exact loop this preflight
            # exists to prevent, pointed the wrong way.
            if entry["argv"][:1] == ["docker"] and "build" in entry["argv"]:
                _IMAGE_CHECKED[0] = None
            job = start_job({"id": f"{sid}:{rid}",
                             "name": f"{meta['name']} — {entry['name']}",
                             "container": entry.get("container", True),
                             "argv": entry["argv"],
                             "timeout": entry.get("timeout", 3600000)},
                            cwd=os.path.join(ROOT, "workspace"))
            return self._json(200, {"job": job.id})

        return self._json(404, {"error": "no route"})

    # -- SSE ---------------------------------------------------
    def _stream(self, jid):
        job = JOBS.get(jid)
        if not job:
            return self._json(404, {"error": "no such job"})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(ev):
            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
            self.wfile.flush()

        sent = 0
        try:
            while True:
                with job.cv:
                    while sent >= len(job.lines) and not job.done:
                        job.cv.wait(timeout=15)
                        if sent >= len(job.lines) and not job.done:
                            self.wfile.write(b": ka\n\n")
                            self.wfile.flush()
                    pending = job.lines[sent:]
                    sent = len(job.lines)
                    finished = job.done
                    result = job.result
                for line in pending:
                    send({"line": line})
                if finished:
                    send({"done": True, "status": result["status"],
                          "code": result["code"], "ms": result["ms"]})
                    return
        except (BrokenPipeError, ConnectionResetError):
            return


def _stop_all():
    for job in list(JOBS.values()):
        if not job.done:
            kill_tree(job.proc, signal.SIGTERM)


def main():
    # On Windows SO_REUSEADDR means "bind even if someone else already has this
    # port", so leaving it on lets two servers silently share 7777 and serve
    # alternating requests. On POSIX it means the harmless TIME_WAIT reuse.
    ThreadingHTTPServer.allow_reuse_address = (os.name != "nt")
    try:
        srv = ThreadingHTTPServer((HOST, PORT), Handler)
    except OSError as exc:
        raise SystemExit(f"Cannot bind {HOST}:{PORT} - {exc}\n"
                         f"Something is already listening there, or the port is reserved.\n"
                         f"Try a different one:  --port 39500")
    srv.daemon_threads = True

    def _on_term(signum, frame):        # parity with the node server
        _stop_all()
        print("\n  stopped")
        raise SystemExit(0)

    try:
        signal.signal(signal.SIGTERM, _on_term)
    except (ValueError, AttributeError):
        pass                            # not the main thread, or unsupported
    import sys
    print()
    print(f"  Home lab control plane  ·  python {sys.version.split()[0]}")
    print(f"  http://{HOST}:{PORT}/")
    print(f"  serving {ROOT}")
    print(f"  {sum(1 for c in CONFIG['checks'] if applies(c))} checks, {len(ACTIONS)} actions, {len(list_scaffolds())} scaffolds")
    print("  loopback only — token injected into the page, not printed here")
    print()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        _stop_all()
        print("\n  stopped")


if __name__ == "__main__":
    main()

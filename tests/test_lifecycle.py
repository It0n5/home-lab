#!/usr/bin/env python3
"""
Lifecycle: cancelling a job, and stopping the server, must leave nothing running.

    python3 tests/test_lifecycle.py

A job here is `sh -c "sleep ... & wait"`, so the thing that has to die is a
grandchild of the server. Signalling only the direct child would leave it
running, which is exactly how a cancelled `docker run` orphans its container.
Runs against both servers. POSIX only: on Windows it reports "skipped".
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
fails = []


def check(label, ok, note=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {label:<52}{note}")
    if not ok:
        fails.append(label)


def call(base, path, method="GET", token=None):
    r = urllib.request.Request(base + path, method=method)
    if token:
        r.add_header("X-Lab-Token", token)
    if method == "POST":
        r.data = b"{}"
        r.add_header("Content-Type", "application/json")
    try:
        with opener.open(r, timeout=20) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def alive(marker):
    """Pids of processes whose command line carries the marker (via /proc or ps)."""
    out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True).stdout
    return [int(l.split(None, 1)[0]) for l in out.splitlines()
            if marker in l and "ps -eo" not in l]


def wait_until(fn, timeout=8.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if fn():
            return True
        time.sleep(0.1)
    return False


def exercise(runtime):
    print(f"\n=== {runtime} ===")
    marker = f"3{os.getpid() % 10000:04d}{'1' if runtime == 'node' else '2'}"   # a sleep length nobody else uses
    work = tempfile.mkdtemp(prefix="homelab-lifecycle-")
    try:
        for name in ("server.py", "server.js", "homelab.html"):
            shutil.copy(os.path.join(ROOT, name), work)
        os.makedirs(os.path.join(work, "scaffolds"))
        with open(os.path.join(ROOT, "lab.config.json"), encoding="utf-8") as fh:
            config = json.load(fh)
        config["checks"] = []
        config["actions"] = [{
            "id": "sleeper", "name": "Sleep in a grandchild",
            "argv": ["sh", "-c", f"echo started; sleep {marker} & wait"], "timeout": 600000,
        }]
        with open(os.path.join(work, "lab.config.json"), "w", encoding="utf-8") as fh:
            json.dump(config, fh)

        port = free_port()
        cmd = (["node", "server.js"] if runtime == "node" else [sys.executable, "server.py"]) + ["--port", str(port)]
        server = subprocess.Popen(cmd, cwd=work, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        base = f"http://127.0.0.1:{port}"
        try:
            def up():
                try:
                    return call(base, "/api/health")[0] == 200
                except Exception:
                    return False
            if not wait_until(up, 15):
                check("server starts", False)
                return
            token = re.search(r'lab-token" content="([a-f0-9]+)"', call(base, "/")[1]).group(1)

            # 1. cancel a running job
            code, body = call(base, "/api/action/sleeper", "POST", token)
            check("job starts", code == 200, body[:60])
            job = json.loads(body)["job"]
            check("grandchild is running", wait_until(lambda: alive(f"sleep {marker}")))
            code, body = call(base, f"/api/job/{job}/cancel", "POST", token)
            check("cancel is accepted", code == 200 and json.loads(body).get("cancelled") is True, body[:60])
            check("cancel kills the grandchild", wait_until(lambda: not alive(f"sleep {marker}")))
            check("cancelling a finished job is a no-op",
                  wait_until(lambda: json.loads(call(base, f"/api/job/{job}/cancel", "POST", token)[1]).get("cancelled") is False))
            check("cancel needs the token", call(base, f"/api/job/{job}/cancel", "POST")[0] == 403)

            # 2. stop the server while a job runs
            call(base, "/api/action/sleeper", "POST", token)
            check("second grandchild is running", wait_until(lambda: alive(f"sleep {marker}")))
            server.send_signal(signal.SIGTERM)
            check("server exits on SIGTERM", wait_until(lambda: server.poll() is not None))
            check("stopping the server kills the grandchild", wait_until(lambda: not alive(f"sleep {marker}")))
        finally:
            if server.poll() is None:
                server.kill()
            for pid in alive(f"sleep {marker}"):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
    finally:
        shutil.rmtree(work, ignore_errors=True)


if os.name == "nt":
    print("lifecycle: skipped on Windows (needs POSIX process groups and ps)")
    sys.exit(0)

exercise("python")
if shutil.which("node"):
    exercise("node")
else:
    print("\nnode not installed, skipping that runtime")

print("\nlifecycle: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)

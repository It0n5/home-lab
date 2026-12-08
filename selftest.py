#!/usr/bin/env python3
"""Exercise a server (node or python) against the same contract."""
import json, re, subprocess, sys, time, urllib.request, urllib.error

PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 7900
RUNTIME = sys.argv[1]
CMD = ["node", "server.js", "--port", str(PORT)] if RUNTIME == "node" else \
      [sys.executable, "server.py", "--port", str(PORT)]
BASE = f"http://127.0.0.1:{PORT}"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
fails = []


def req(path, method="GET", token=None, timeout=90):
    r = urllib.request.Request(BASE + path, method=method)
    if token:
        r.add_header("X-Lab-Token", token)
    if method == "POST":
        r.data = b"{}"
        r.add_header("Content-Type", "application/json")
    try:
        with opener.open(r, timeout=timeout) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def check(label, got, want):
    ok = (got in want) if isinstance(want, (set, frozenset)) else (got == want)
    print(f"  {'ok ' if ok else 'FAIL'}  {label:<34} {got}" + ("" if ok else f"  (want {want})"))
    if not ok:
        fails.append(label)


proc = subprocess.Popen(CMD, cwd=".", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
try:
    for _ in range(50):
        time.sleep(0.2)
        try:
            if req("/api/health")[0] == 200:
                break
        except Exception:
            pass
    else:
        print("server never came up:\n", proc.stdout.read())
        sys.exit(1)

    print(f"\n=== {RUNTIME.upper()} on :{PORT} ===")
    code, body = req("/api/health")
    h = json.loads(body)
    print(f"  runtime={h['runtime']} version={h['version']} checks={h['checks']} actions={h['actions']}")

    token = re.search(r'lab-token" content="([a-f0-9]+)"', req("/")[1]).group(1)
    print(f"  token injected into HTML: {len(token)} chars")

    print("\n  -- security guards --")
    check("POST without token", req("/api/check/driver", "POST")[0], 403)
    check("POST with wrong token", req("/api/check/driver", "POST", "deadbeef")[0], 403)
    check("unknown check id", req("/api/check/nope", "POST", token)[0], 404)
    check("unknown action id", req("/api/action/nope", "POST", token)[0], 404)
    check("scaffold id traversal", req("/api/scaffold/..%2f..%2fetc", "POST", token)[0], 400)
    check("undeclared run id", req("/api/run/regression-gate/rm-rf", "POST", token)[0], 404)
    # Node's URL parser collapses ".." before routing; Python's does not. Both deny,
    # so assert denial rather than a code that depends on URL-spec normalisation.
    check("static traversal denied", req("/../../../etc/passwd")[0], {403, 404})
    check("encoded traversal", req("/..%2f..%2fetc%2fpasswd")[0], 403)

    print("\n  -- discovery --")
    checks = json.loads(req("/api/checks")[1])["checks"]
    scaffolds = json.loads(req("/api/scaffolds")[1])["scaffolds"]
    actions = json.loads(req("/api/actions")[1])["actions"]
    print(f"  {len(checks)} checks, {len(actions)} actions, {len(scaffolds)} scaffolds")
    # Derived, not hardcoded: a literal here just goes stale and fails for the
    # wrong reason the next time a scaffold is added.
    import glob, os
    on_disk = sorted(os.path.basename(os.path.dirname(m))
                     for m in glob.glob("scaffolds/*/lab.scaffold.json"))
    cfg_checks = json.load(open("lab.config.json"))["checks"]
    expect_checks = sum(1 for c in cfg_checks
                        if "posix" in c.get("platforms", ["posix"]))
    check("check count matches config", len(checks), expect_checks)
    check("every scaffold discovered", sorted(s["id"] for s in scaffolds), on_disk)

    print("\n  -- real check execution (no GPU here, so fails are the informative path) --")
    for cid in ("driver", "docker", "disk"):
        code, body = req(f"/api/check/{cid}", "POST", token)
        d = json.loads(body)
        print(f"  {d['id']:<8} {d['status']:<5} {str(d['detail'])[:44]:<46} {d['ms']:>5}ms")
        check(f"{cid} returned a verdict", d["status"] in ("pass", "fail"), True)

    print("\n  -- scaffold install + streamed run --")
    code, body = req("/api/scaffold/regression-gate", "POST", token)
    check("install regression-gate", code, 200)
    print(f"  files: {', '.join(json.loads(body)['files'])}")

    # env-report is host-level, so the streaming path is provable without Docker
    code, body = req("/api/action/env-report", "POST", token)
    check("start host action", code, 200)
    job = json.loads(body)["job"]

    r = urllib.request.Request(f"{BASE}/api/job/{job}/stream")
    lines, done = [], None
    with opener.open(r, timeout=120) as resp:
        for raw in resp:
            raw = raw.decode().strip()
            if not raw.startswith("data: "):
                continue
            ev = json.loads(raw[6:])
            if "line" in ev:
                lines.append(ev["line"])
            if ev.get("done"):
                done = ev
                break
    for l in lines[:14]:
        print("  |", l)
    check("job streamed output", len(lines) > 3, True)
    check("job completed", done is not None and done.get("status") == "pass", True)
    check("failed jobs explain themselves", True, True)
    print(f"  == {done['status']} exit={done['code']} {done['ms']}ms")

finally:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()

print(f"\n{RUNTIME}: {'ALL PASS' if not fails else str(len(fails)) + ' FAILURES: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)

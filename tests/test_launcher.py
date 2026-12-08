#!/usr/bin/env python3
"""
Launcher: unpacking, upgrades, ports, the packed build and the start script.

    python3 tests/test_launcher.py
"""
import importlib.util
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
fails = []


def check(label, ok, note=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {label:<52}{note}")
    if not ok:
        fails.append(label)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=180, **kw)


launcher = load(ROOT / "launcher" / "__main__.py", "labctl_launcher")
tmp = Path(tempfile.mkdtemp(prefix="homelab-launcher-"))
try:
    print("\n-- source checkout --")
    kind, src = launcher.payload_source()
    check("finds the checkout", kind == "src" and src == ROOT, f"{kind}")
    files = launcher.managed_files(ROOT)
    rels = [r for r, _ in files]
    check("every managed name exists", all((ROOT / n).exists() for n in launcher.MANAGED))
    check("managed files include every scaffold manifest",
          sum(1 for r in rels if r.endswith("lab.scaffold.json")) == len(list((ROOT / "scaffolds").iterdir())))
    check("no caches or user data in the managed set",
          not any("__pycache__" in r or r.startswith(("workspace", "homelab-data", "dist")) for r in rels))

    home = tmp / "data"
    check("first start unpacks", launcher.extract(home) is True)
    check("unpacked files match the checkout",
          all((home / r).read_bytes() == p.read_bytes() for r, p in files))
    check("second start changes nothing", launcher.extract(home) is False)

    # user data survives a repair, and a damaged managed file is restored
    (home / "workspace").mkdir()
    (home / "workspace" / "notes.txt").write_text("mine")
    (home / "server.py").write_text("broken")
    (home / "scaffolds" / "stale.txt").write_text("left over from an older build")
    check("--reinstall repairs", launcher.extract(home, force=True) is True)
    check("damaged file restored", (home / "server.py").read_bytes() == (ROOT / "server.py").read_bytes())
    check("stale managed file removed", not (home / "scaffolds" / "stale.txt").exists())
    check("workspace untouched", (home / "workspace" / "notes.txt").read_text() == "mine")

    # a changed build id means an upgrade, which re-unpacks without being asked
    (home / ".build").write_text("some-older-build")
    check("a new build re-unpacks", launcher.extract(home) is True)
    check("workspace survives the upgrade", (home / "workspace" / "notes.txt").read_text() == "mine")

    r = run([sys.executable, str(ROOT / "launcher"), "--version"])
    check("python3 launcher --version", r.returncode == 0 and "build source-" in r.stdout, r.stdout.strip()[:60])

    print("\n-- ports --")
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        taken = busy.getsockname()[1]
        check("a busy port is reported busy", launcher.probe_port(taken) is not None)
        picked = launcher.free_port(taken)
        check("steps past a busy port", picked != taken and launcher.probe_port(picked) is None, f"{taken} -> {picked}")
    check("a free port is used as asked", launcher.free_port(picked) == picked)

    print("\n-- packed build --")
    pyz = tmp / "out" / "labctl.pyz"
    r = run([sys.executable, str(ROOT / "build.py"), "--out", str(pyz)])
    check("build.py writes the file", r.returncode == 0 and pyz.is_file(), (r.stdout + r.stderr).strip()[-70:])
    if pyz.is_file():
        with zipfile.ZipFile(pyz) as zf:
            names = set(zf.namelist())
        check("archive holds the launcher and every managed file",
              "__main__.py" in names and all("payload/" + r in names for r in rels))
        check("archive holds nothing else", names == {"__main__.py"} | {"payload/" + r for r in rels})
        r = run([sys.executable, str(pyz), "--version"])
        check("labctl.pyz --version carries a dated build id",
              r.returncode == 0 and "build 20" in r.stdout and "source" not in r.stdout, r.stdout.strip()[:60])
        packed_home = tmp / "packed-data"
        r = run([sys.executable, str(pyz), "--dir", str(packed_home), "--selftest"])
        check("labctl.pyz --selftest passes", r.returncode == 0 and "python: ALL PASS" in r.stdout,
              (r.stdout + r.stderr).strip()[-80:])
        check("packed unpack matches the checkout",
              all((packed_home / rel).read_bytes() == p.read_bytes() for rel, p in files))

    print("\n-- start script --")
    if os.name == "nt":
        print("  start.sh: skipped on Windows")
    else:
        r = run(["sh", str(ROOT / "start.sh"), "--version"], cwd=str(tmp))
        check("sh start.sh --version, from another directory", r.returncode == 0 and "build source-" in r.stdout,
              (r.stdout + r.stderr).strip()[:60])
        shutil.copy(ROOT / "start.sh", tmp / "out" / "start.sh")
        r = run(["sh", str(tmp / "out" / "start.sh"), "--version"])
        check("start.sh prefers a labctl.pyz beside it", r.returncode == 0 and "build 20" in r.stdout,
              (r.stdout + r.stderr).strip()[:60])
        # an empty PATH hides Python; sh itself is named by its full path
        r = run([shutil.which("sh"), str(ROOT / "start.sh"), "--version"], env={"PATH": ""})
        check("without Python it says so and exits 1",
              r.returncode == 1 and "Python 3.9" in r.stderr, r.stderr.strip()[:50])
    cmd_text = (ROOT / "start.cmd").read_bytes()
    check("start.cmd uses CRLF line endings", b"\r\n" in cmd_text and b"\n" not in cmd_text.replace(b"\r\n", b""))
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("\nlauncher: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)

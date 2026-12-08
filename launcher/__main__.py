"""
Home lab launcher.

It runs two ways, and behaves the same in both:

    python3 launcher            from a source checkout (start.sh and start.cmd do this)
    python3 labctl.pyz          from the single file that build.py packs

On first start it unpacks the dashboard, the server, the config and the
scaffolds into homelab-data/, picks a free port, starts the control plane and
opens a browser. Later starts reuse what is already there and leave your
workspace alone.
"""

import argparse
import errno
import hashlib
import os
import runpy
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
import zipfile
from pathlib import Path

BUILD = "source"                       # build.py replaces this with a date and content hash
APP = "Home lab control plane"

# Files the launcher owns and will refresh on a version change. Anything not
# listed here - workspace/, run logs, checkpoints - is yours and is never touched.
MANAGED = ["homelab.html", "QUICKSTART.md", "research.md", "research2.md", "research3.md", "lab.config.json",
           "server.py", "server.js", "selftest.py", "README.md", "scaffolds"]


# ── payload location ───────────────────────────────────────────
def payload_source():
    """Where the managed files come from: ("zip", archive) when running packed,
    ("src", checkout) when running from a source checkout, where the managed
    files sit beside the launcher/ directory."""
    p = Path(sys.path[0])
    if p.is_file() and zipfile.is_zipfile(p):
        return "zip", p
    root = Path(__file__).resolve().parent.parent
    if (root / "lab.config.json").is_file() and (root / "homelab.html").is_file():
        return "src", root
    return None, None


def managed_files(root: Path):
    """Every file under the MANAGED names, as (relative posix path, absolute path),
    in a stable order. build.py packs exactly this list."""
    out = []
    for name in MANAGED:
        top = root / name
        if top.is_file():
            out.append((name, top))
        elif top.is_dir():
            for f in sorted(top.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                    out.append((f.relative_to(root).as_posix(), f))
    return out


def content_hash(files):
    h = hashlib.sha256()
    for rel, path in files:
        h.update(rel.encode())
        h.update(b"\0")
        h.update(path.read_bytes())
        h.update(b"\0")
    return h.hexdigest()[:8]


def build_id():
    """The packed build carries its id. A source checkout derives one from the
    files themselves, so editing any of them triggers a fresh unpack."""
    kind, src = payload_source()
    if kind == "src":
        return "source-" + content_hash(managed_files(src))
    return BUILD


def default_home():
    """Beside the executable when that is writable, otherwise the user profile.
    Writing next to the file is what people expect from a portable app; the
    fallback covers Program Files and read-only media."""
    kind, src = payload_source()
    base = src.parent if kind == "zip" else src if kind == "src" else Path.cwd()
    probe = base / ".write-test"
    try:
        probe.touch()
        probe.unlink()
        return base / "homelab-data"
    except OSError:
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home())
        return root / "homelab-data"


def extract(home: Path, force=False):
    kind, src = payload_source()
    if kind is None:
        sys.exit("Cannot find the lab's files. Run this from a full checkout "
                 "(python3 launcher), or use a labctl.pyz packed by build.py.")

    build = build_id()
    stamp = home / ".build"
    current = stamp.read_text(encoding="utf-8").strip() if stamp.exists() else ""
    if current == build and not force:
        return False

    home.mkdir(parents=True, exist_ok=True)
    # Replace managed files only. workspace/ and anything you created survives.
    for name in MANAGED:
        target = home / name
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists():
            target.unlink()

    if kind == "zip":
        with zipfile.ZipFile(src) as zf:
            for info in zf.infolist():
                if not info.filename.startswith("payload/") or info.is_dir():
                    continue
                rel = info.filename[len("payload/"):]
                if not rel:
                    continue
                dest = home / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as fh, open(dest, "wb") as out:
                    shutil.copyfileobj(fh, out)
    else:
        for rel, path in managed_files(src):
            dest = home / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)

    stamp.write_text(build, encoding="utf-8")
    if os.name != "nt":
        for f in ("server.py", "selftest.py"):
            p = home / f
            if p.exists():
                p.chmod(0o755)
    return True


# ── port ───────────────────────────────────────────────────────
# Widely spaced, so a single reserved block cannot swallow the whole search.
FALLBACK_PORTS = [8420, 9137, 9642, 11400, 14711, 18080, 23400, 28100, 31700, 39500]


def probe_port(port):
    """None if the port is bindable, otherwise the errno explaining why not."""
    s = socket.socket()
    try:
        # No SO_REUSEADDR here. On Windows it means "bind even if another socket
        # already has this port", so the probe would call a busy port free and
        # two servers would end up fighting over it.
        if os.name != "nt":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", port))
        return None
    except OSError as exc:
        return exc.errno
    finally:
        s.close()


def free_port(preferred, span=12):
    """Find a bindable loopback port.

    Scanning consecutively is the wrong shape on Windows, where Hyper-V, WSL2
    and Docker Desktop reserve contiguous blocks of ports. A run of 25 sits
    entirely inside one such block, every bind fails with a permission error
    rather than "in use", and the result reads as "no free ports" on a machine
    with tens of thousands of them. So: try the preferred run, then spread out,
    then let the OS pick.
    """
    blocked = []

    for port in list(range(preferred, preferred + span)) + FALLBACK_PORTS:
        err = probe_port(port)
        if err is None:
            return port
        blocked.append((port, err))

    # Ephemeral: the OS hands back something it knows is free. This all but
    # cannot fail, so reaching the error below means something broader is wrong.
    try:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        print(f"  note: ports near {preferred} were unavailable, using {port}")
        return port
    except OSError:
        pass

    denied = sum(1 for _, e in blocked if e in (errno.EACCES, errno.EPERM, 10013))
    lines = [f"Could not bind any loopback port ({len(blocked)} tried)."]
    if denied:
        lines += ["",
                  f"{denied} of them were refused with a permission error rather than",
                  "being in use. On Windows that normally means Hyper-V, WSL2 or Docker",
                  "Desktop has reserved that block. List the reserved ranges with:",
                  "",
                  "    netsh interface ipv4 show excludedportrange protocol=tcp",
                  "",
                  "then start on a port outside them, for example:",
                  "",
                  "    start.cmd --port 39500"]
    else:
        lines += ["",
                  "Everything tried was already in use. Pick one explicitly:",
                  "",
                  "    start.cmd --port 39500        (Windows)",
                  "    sh start.sh --port 39500      (Linux, macOS)"]
    sys.exit("\n".join(lines))


def wait_then_open(url, port, open_browser):
    """Poll until the server answers, then open the browser. Opening on a timer
    races the server on a cold start and lands the user on a connection error."""
    deadline = time.time() + 25
    while time.time() < deadline:
        with socket.socket() as s:
            s.settimeout(0.4)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                if open_browser:
                    try:
                        webbrowser.open(url)
                    except Exception:
                        pass
                return
        time.sleep(0.25)


def banner(home, port, runtime, fresh):
    url = f"http://127.0.0.1:{port}/"
    line = "─" * 58
    print()
    print(f"  {APP}")
    print(f"  {line}")
    print(f"  open      {url}")
    print(f"  data      {home}")
    print(f"  runtime   {runtime}")
    if fresh:
        print("  unpacked  dashboard, server, config and scaffolds")
    print(f"  {line}")
    print("  loopback only. Ctrl-C to stop.")
    print()
    return url


# ── main ───────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(prog="labctl", description=APP)
    ap.add_argument("--port", type=int, default=7777,
                    help="preferred port; the next free one is used if taken")
    ap.add_argument("--dir", help="where to unpack and store data")
    ap.add_argument("--runtime", choices=["python", "node"], default="python",
                    help="which backend to run; both expose the same API")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--reinstall", action="store_true",
                    help="re-unpack the managed files, leaving workspace/ alone")
    ap.add_argument("--selftest", action="store_true",
                    help="run the contract and security tests, then exit")
    ap.add_argument("--version", action="store_true")
    args = ap.parse_args()

    if args.version:
        print(f"{APP} build {build_id()} · python {sys.version.split()[0]} · {sys.platform}")
        return 0

    if sys.version_info < (3, 9):
        sys.exit(f"Needs Python 3.9 or newer, found {sys.version.split()[0]}.")

    home = Path(args.dir).expanduser().resolve() if args.dir else default_home()
    fresh = extract(home, force=args.reinstall)
    port = free_port(args.port)

    if args.selftest:
        rc = 0
        for runtime in ("python", "node"):
            if runtime == "node" and not shutil.which("node"):
                print("\nnode not installed, skipping that runtime")
                continue
            rc |= subprocess.call([sys.executable, "selftest.py", runtime, str(free_port(port + 40))],
                                  cwd=home)
        return rc

    url = banner(home, port, args.runtime, fresh)
    threading.Thread(target=wait_then_open, args=(url, port, not args.no_browser),
                     daemon=True).start()

    if args.runtime == "node":
        node = shutil.which("node")
        if not node:
            sys.exit("Node is not on PATH. Use --runtime python, or install Node 18+.")
        try:
            return subprocess.call([node, "server.js", "--port", str(port), "--dir", str(home)],
                                   cwd=home)
        except KeyboardInterrupt:
            print("\n  stopped")
            return 0

    # Run the Python server in this process rather than spawning a child, so
    # Ctrl-C reaches it directly and nothing is orphaned on exit.
    sys.argv = ["server.py", "--port", str(port), "--dir", str(home)]
    os.chdir(home)
    try:
        runpy.run_path(str(home / "server.py"), run_name="__main__")
    except KeyboardInterrupt:
        print("\n  stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())

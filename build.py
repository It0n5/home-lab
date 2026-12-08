#!/usr/bin/env python3
"""
Pack the lab into one file.

    python3 build.py                 writes dist/labctl.pyz
    python3 build.py --out my.pyz    writes somewhere else

labctl.pyz is a Python zipapp: the launcher as __main__.py plus every managed
file under payload/. It runs anywhere Python 3.9+ does (python3 labctl.pyz) and
needs nothing beside it, which makes it the convenient thing to copy to another
machine. Nothing in the repository depends on it; start.sh and start.cmd run the
launcher straight from the checkout.
"""
import argparse
import datetime
import importlib.util
import os
import re
import stat
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_launcher():
    spec = importlib.util.spec_from_file_location("labctl_launcher", ROOT / "launcher" / "__main__.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(out: Path) -> str:
    launcher = load_launcher()
    files = launcher.managed_files(ROOT)
    missing = [name for name in launcher.MANAGED if not (ROOT / name).exists()]
    if missing:
        sys.exit("Cannot build, these managed files are missing: " + ", ".join(missing))

    build_id = datetime.date.today().strftime("%Y.%m.%d") + "-" + launcher.content_hash(files)
    source = (ROOT / "launcher" / "__main__.py").read_text(encoding="utf-8")
    stamped, n = re.subn(r'^BUILD = "[^"]*"', f'BUILD = "{build_id}"', source, count=1, flags=re.M)
    if n != 1:
        sys.exit('Cannot build: launcher/__main__.py has no line starting with BUILD = "..."')

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.write(b"#!/usr/bin/env python3\n")           # lets ./labctl.pyz run after chmod +x
        with zipfile.ZipFile(fh, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("__main__.py", stamped)
            for rel, path in files:
                zf.write(path, "payload/" + rel)
    os.replace(tmp, out)
    if os.name != "nt":
        out.chmod(out.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"  {out}  ·  build {build_id}  ·  {len(files)} files  ·  {out.stat().st_size // 1024} KB")
    return build_id


def main():
    ap = argparse.ArgumentParser(description="Pack the lab into a single labctl.pyz")
    ap.add_argument("--out", default=str(ROOT / "dist" / "labctl.pyz"), help="where to write the file")
    args = ap.parse_args()
    if sys.version_info < (3, 9):
        sys.exit(f"Needs Python 3.9 or newer, found {sys.version.split()[0]}.")
    build(Path(args.out).expanduser().resolve())


if __name__ == "__main__":
    main()

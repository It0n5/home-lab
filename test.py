#!/usr/bin/env python3
"""
Run everything.

    python3 test.py

Five suites, none of which needs a GPU, Docker or torch:
  integrity   config, manifests, scripts and the page agree with each other
  contract    both servers answer identically, and the security guards hold
  lifecycle   cancelling a job and stopping the server leave nothing running
  scaffolds   every script parses its arguments; the stdlib-only ones reach their verdicts
  launcher    unpacking, upgrades, port search, the packed build, the start script

The contract and lifecycle suites run against the Node server too when node is
installed, and say so when it is not.

Exit code is the point: non-zero means do not ship.
"""
import ast, glob, json, os, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
results = []


def run(name, cmd, quiet_ok=True):
    print(f"\n{'=' * 62}\n  {name}\n{'=' * 62}")
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
    out = p.stdout.strip()
    if p.returncode != 0 or not quiet_ok:
        print(out)
        if p.stderr.strip():
            print(p.stderr.strip()[-1500:])
    else:
        print("\n".join(out.split("\n")[-3:]))
    results.append((name, p.returncode == 0))
    return p.returncode


def integrity():
    """The checks a reviewer would do by eye, done mechanically."""
    print(f"\n{'=' * 62}\n  integrity\n{'=' * 62}")
    bad = []
    _seen = [0]

    def line(label, note=""):
        """Report only what THIS check added, not everything before it."""
        mine = bad[_seen[0]:]
        _seen[0] = len(bad)
        print(f"  {'ok  ' if not mine else 'FAIL'} {label:<40}{note}")
        return not mine

    cfg = json.load(open(f"{ROOT}/lab.config.json"))
    ids = [c["id"] for c in cfg["checks"]]
    dupes = {i for i in ids if ids.count(i) > 1}
    line("unique check ids", f"{len(ids)} checks")
    if dupes:
        bad.append(f"duplicate check ids {dupes}")

    for c in cfg["checks"]:
        for k in ("id", "name", "why", "argv", "verdict"):
            if k not in c:
                bad.append(f"check {c.get('id')} missing {k}")
        if c.get("verdict", {}).get("type") not in (
                "exit_zero", "contains", "not_contains", "version_gte", "numeric_gte"):
            bad.append(f"check {c.get('id')} unknown verdict rule")
    line("every check well-formed")

    # nothing visible on windows may invoke a unix-only binary
    unix = {"sh", "df", "uname", "awk", "watch"}
    for group, items in (("check", cfg["checks"]), ("action", cfg["actions"])):
        for e in items:
            if "nt" in e.get("platforms", ["posix", "nt"]) and not e.get("container") \
                    and e["argv"][0] in unix:
                bad.append(f"{group} {e['id']} calls {e['argv'][0]} on windows")
    line("windows entries avoid unix binaries")

    # manifests must reference flags their scripts actually accept
    drift, unresolved, non_python = [], [], []
    for man in sorted(glob.glob(f"{ROOT}/scaffolds/*/lab.scaffold.json")):
        sdir = os.path.dirname(man)
        meta = json.load(open(man))
        for r in meta["runs"]:
            argv = r["argv"]
            parts = argv[2].split() if argv[0] == "sh" and argv[1] == "-c" else argv
            script = next((p for p in parts if p.endswith(".py")), None)
            if script is None:
                non_python.append(r["id"])       # docker build, shell utilities
                continue
            if "$" in script:
                unresolved.append(r["id"])       # shell loop; not statically checkable
                continue
            local = os.path.join(sdir, os.path.basename(script))
            if not os.path.exists(local):
                drift.append(f"{r['id']}: missing script {script}")
                continue
            tree = ast.parse(open(local).read())
            flags, swallow = set(), set()
            for n in ast.walk(tree):
                if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and n.func.attr == "add_argument"):
                    continue
                names = [a.value for a in n.args
                         if isinstance(a, ast.Constant) and str(a.value).startswith("-")]
                flags.update(names)
                # nargs="*" or REMAINDER swallows everything after it, so those
                # flags belong to whatever the script forwards them to.
                for kw in n.keywords:
                    if kw.arg == "nargs" and isinstance(kw.value, ast.Constant) \
                            and kw.value.value in ("*", "+", "..."):
                        swallow.update(names)
            for f in (p for p in parts if p.startswith("--")):
                if f in swallow:
                    break                        # rest is forwarded, not ours to check
                if f not in flags:
                    drift.append(f"{r['id']}: {f} not accepted by {os.path.basename(script)}")
    n_runs = sum(len(json.load(open(m))["runs"])
                 for m in glob.glob(f"{ROOT}/scaffolds/*/lab.scaffold.json"))
    skipped = len(unresolved) + len(non_python)
    note = f"{n_runs} runs" + (f", {skipped} not python (skipped)" if skipped else "")
    bad += drift
    line("manifest flags match scripts", note)
    bad += drift

    # nvidia-smi on Windows rejects -l/-c alongside --query-gpu, and it is a
    # confusing "option not recognized" rather than a clear incompatibility.
    import re as _re
    for grp in ("checks", "actions"):
        for e in cfg[grp]:
            joined = " ".join(str(a) for a in e["argv"])
            # Scope to the nvidia-smi invocation itself. A bare substring search
            # matches `sh -c` and reports every shell wrapper as a violation.
            for seg in joined.split("nvidia-smi")[1:]:
                seg = _re.split(r"[;|&\n]", seg)[0]
                if "--query-gpu" in seg and _re.search(
                        r"(^|\s)(-l|-c|--loop|--count)(\s|=)", seg):
                    bad.append(f"{e['id']} combines --query-gpu with -l/-c; "
                               f"Windows nvidia-smi rejects that. Loop explicitly.")
    line("no --query-gpu with -l/-c")

    # A pip install inside `docker run --rm` is discarded when the container
    # exits, so every later run starts without the package. This cost a real
    # debugging session; it must not come back.
    for grp in ("checks", "actions"):
        for e in cfg[grp]:
            joined = " ".join(str(a) for a in e["argv"])
            if e.get("container") and "pip install" in joined:
                bad.append(f"{e['id']} pip-installs inside a --rm container; "
                           f"bake it into the Dockerfile instead")
    for man in sorted(glob.glob(f"{ROOT}/scaffolds/*/lab.scaffold.json")):
        for r in json.load(open(man))["runs"]:
            joined = " ".join(str(a) for a in r["argv"])
            if r.get("container", True) and "pip install" in joined:
                bad.append(f"{r['id']} pip-installs inside a --rm container")
    line("no pip install inside --rm containers")

    # The base image is PEP 668 marked; a Dockerfile RUN needs the override.
    dockerfile = os.path.join(ROOT, "scaffolds", "trainer-image", "Dockerfile")
    if not os.path.exists(dockerfile):
        bad.append("trainer-image/Dockerfile missing")
    else:
        df = open(dockerfile).read()
        if "pip install" in df and "--break-system-packages" not in df:
            bad.append("Dockerfile pip install lacks --break-system-packages "
                       "(the base image is PEP 668 externally-managed)")
        if "transformers" not in df:
            bad.append("Dockerfile does not install transformers")
    line("training image bakes its dependencies")

    # the image tag must live in exactly one place
    img = cfg["container"]["image"]
    base = cfg["container"].get("baseImage", img)
    for group in ("checks", "actions"):
        for e in cfg[group]:
            for a in e["argv"]:
                if isinstance(a, str) and (img in a or base in a):
                    bad.append(f"{e['id']} hardcodes an image tag; "
                               f"use {{image}} or {{base_image}}")
    line("image tag defined once", img.split(':')[-1])

    # the page may name the image exactly once: as the offline fallback
    html_src = open(f"{ROOT}/homelab.html").read()
    hits = html_src.count(img)
    if hits > 1:
        bad.append(f"homelab.html hardcodes the image tag {hits} times; use the {{image}} token")
    line("page names the image at most once", f"{hits} occurrence(s)")

    # Any run that starts a container from the derived image must go through
    # --pull=never, or Docker reports a missing LOCAL tag as "pull access denied"
    # and sends people to docker login for a problem that is not authentication.
    for man in sorted(glob.glob(f"{ROOT}/scaffolds/*/lab.scaffold.json")):
        for r in json.load(open(man))["runs"]:
            a = r["argv"]
            if a[:1] == ["docker"] and "run" in a and any("{image}" in str(x) for x in a):
                if "--pull=never" not in a:
                    bad.append(f"{r['id']} runs the derived image without --pull=never")
    if "--pull=never" not in cfg["container"]["runArgs"]:
        bad.append("container.runArgs lacks --pull=never")
    line("derived image never reached for over a registry")

    # The next-step planner is the primary way in. A step pointing at a check,
    # action or scaffold run that does not exist would recommend a dead end.
    import re as _re5
    plan_block = _re5.search(r"const PLAN = \[(.*?)\n\];", html_src, _re5.S)
    if not plan_block:
        bad.append("PLAN not found in the page")
    else:
        pb = plan_block.group(1)
        check_ids = {c["id"] for c in cfg["checks"]}
        action_ids = {a["id"] for a in cfg["actions"]}
        for cid in _re5.findall(r'(?:recheck|probe\()\s*:?\s*"([a-z0-9-]+)"', pb):
            if cid not in check_ids:
                bad.append(f"PLAN references unknown check {cid!r}")
        for aid in _re5.findall(r'action:\s*"([a-z0-9-]+)"', pb):
            if aid not in action_ids:
                bad.append(f"PLAN references unknown action {aid!r}")
        for sid, rid in _re5.findall(r'scaffoldRun:\s*\["([a-z0-9-]+)",\s*"([a-z0-9-]+)"\]', pb):
            man = os.path.join(ROOT, "scaffolds", sid, "lab.scaffold.json")
            if not os.path.exists(man):
                bad.append(f"PLAN references unknown scaffold {sid!r}")
            elif rid not in {r["id"] for r in json.load(open(man))["runs"]}:
                bad.append(f"PLAN references unknown run {sid}/{rid}")
        n_steps = len(_re5.findall(r'\n    id: "', pb))
        line("next-step plan points at real things", f"{n_steps} steps")

    # `remedy` is the text someone follows. If it says "pip install" it must also
    # name the Dockerfile route, or it is advice to do the thing that does not
    # survive a --rm container. `why` and `note` explain and may say anything.
    for grp in ("checks", "actions"):
        for e in cfg[grp]:
            rem = e.get("remedy") or ""
            if "pip install" in rem and not any(
                    k in rem for k in ("Dockerfile", "EXTRA", "rebuild", "--build-arg")):
                bad.append(f"{e['id']}.remedy advises pip install without naming the "
                           f"Dockerfile route")
    line("remedies name a mechanism that persists")

    # A Parameter created inside a module that wraps an existing layer must
    # inherit that layer's device and dtype. Without it the adapter lands on CPU
    # while the base model is on CUDA, and it fails on the first matmul - which
    # is a long way into a run that looked like it was working.
    _re9 = __import__("re")
    for f in glob.glob(f"{ROOT}/scaffolds/**/*.py", recursive=True):
        src = open(f).read()
        for m in _re9.finditer(r"nn\.Parameter\(torch\.(randn|zeros|ones|empty)\(([^)]*)\)", src):
            args = m.group(2)
            # A ** splat can carry device/dtype, so accept it - but only if the
            # file actually builds one from a weight somewhere.
            splat_ok = "**" in args and _re9.search(r'"device":\s*\w+\.device', src)
            if "device" not in args and not splat_ok:
                bad.append(f"{os.path.basename(f)}: nn.Parameter(torch.{m.group(1)}(...)) "
                           f"without device=; it will not follow the model")
    line("wrapped-layer parameters inherit device and dtype")

    # nvidia-smi reports what the caching allocator reserved from the card and
    # never returns, so it is a flat pinned number that says nothing about what
    # your tensors hold. Anything that surfaces it must say so.
    _re8 = __import__("re")
    for grp in ("checks", "actions"):
        for e in cfg[grp]:
            if "memory.used" in " ".join(str(a) for a in e["argv"]):
                blurb = (e.get("note") or "") + (e.get("why") or "")
                if "allocator" not in blurb and "reserved" not in blurb:
                    bad.append(f"{e['id']} shows nvidia-smi memory.used without saying "
                               f"it is the allocator's reservation")
    for m in _re8.finditer(r"memory\.used", html_src):
        window = html_src[max(0, m.start() - 1400):m.start() + 900]
        if "allocator" not in window and "max_memory_allocated" not in window:
            bad.append("homelab.html surfaces nvidia-smi memory.used with no caveat nearby")
            break
    line("nvidia-smi memory is never presented as the truth")

    # A lesson pointing at a run that does not exist teaches a dead end.
    _re7 = __import__("re")
    lb = _re7.search(r"const LESSONS = \[(.*?)\n\];", html_src, _re7.S)
    if not lb:
        bad.append("LESSONS not found in the page")
    else:
        blk = lb.group(1)
        for sid, rid in _re7.findall(r'run:\s*\["([a-z0-9-]+)",\s*"([a-z0-9-]+)"\]', blk):
            man = os.path.join(ROOT, "scaffolds", sid, "lab.scaffold.json")
            if not os.path.exists(man):
                bad.append(f"lesson references unknown scaffold {sid!r}")
            elif rid not in {r["id"] for r in json.load(open(man))["runs"]}:
                bad.append(f"lesson references unknown run {sid}/{rid}")
        n_les = len(_re7.findall(r'\n    id: "', blk))
        n_pred = blk.count("predict:")
        n_check = blk.count("check: {")
        if n_pred < n_les:
            bad.append(f"{n_les - n_pred} lesson(s) have no predict-first prompt")
        if n_check < n_les:
            bad.append(f"{n_les - n_check} lesson(s) have no self-check")
        line("lessons point at real runs", f"{n_les} lessons, {n_pred} predicts, {n_check} checks")

    # Every code block must be classifiable. An unlabelled python fragment
    # pasted into bash gives "syntax error near unexpected token", which names
    # nothing useful and reads as the tool being broken.
    if "function detectLang" not in html_src:
        bad.append("code blocks have no language detection")
    if "NOT a command" not in html_src:
        bad.append("fragments do not warn that they are not commands")
    for needed in ("shell", "fragment", "python", "docker"):
        if f"{needed}:" not in html_src.split("const LANGS = {")[1][:600]:
            bad.append(f"LANGS is missing the {needed!r} kind")
    line("code blocks declare where they run")

    # nargs="*" refuses values starting with "-", so a manifest that passes
    # dashed flags through one dies on "unrecognized arguments" before running.
    _re6 = __import__("re")
    for f in glob.glob(f"{ROOT}/scaffolds/**/*.py", recursive=True):
        src = open(f).read()
        for m in _re6.finditer(r'add_argument\("(--[\w-]+)"[^)]*nargs="\*"', src):
            flag = m.group(1)
            for man in glob.glob(f"{ROOT}/scaffolds/*/lab.scaffold.json"):
                for r in json.load(open(man))["runs"]:
                    a = r["argv"]
                    if flag in a:
                        i = a.index(flag)
                        if i + 1 < len(a) and str(a[i + 1]).startswith("-"):
                            bad.append(f"{r['id']}: {flag} is nargs='*' and the next "
                                       f"value starts with '-'; argparse will reject it")
    line("nargs='*' flags are not fed dashed values")

    # min(x, nan) returns x in Python, so a NaN loss becomes a finite-looking
    # number and a diverged run reads as a merely-bad one.
    for f in glob.glob(f"{ROOT}/scaffolds/**/*.py", recursive=True):
        src = open(f).read()
        if "min(20.0," in src and "isfinite" not in src:
            bad.append(f"{os.path.basename(f)} clamps a loss with min() but never "
                       f"checks isfinite; NaN would survive as a finite number")
    line("NaN losses cannot masquerade as finite")

    # Guessing a weight's layout from which dimension is larger is wrong for
    # both Conv1D and Linear, and only fails once a tensor flows through it.
    for f in glob.glob(f"{ROOT}/scaffolds/**/*.py", recursive=True):
        src = open(f).read()
        if __import__("re").search(r"shape\[0\]\s*>=?\s*.*shape\[1\]", src):
            bad.append(f"{os.path.basename(f)} guesses weight layout from shape; "
                       f"use weight_layout()")
    line("weight layouts are declared, not guessed")

    # A bare canonical dataset id ("wikitext") still resolves the repo, but newer
    # huggingface_hub rejects it when constructing the hf:// URI. Namespaced ids
    # work on every version, so there is no reason to ever use the bare form.
    import re as _re4
    sources = {f"{ROOT}/lab.config.json": open(f"{ROOT}/lab.config.json").read()}
    for f in glob.glob(f"{ROOT}/scaffolds/**/*.py", recursive=True):
        sources[f] = open(f).read()
    for path, text in sources.items():
        for call in _re4.findall(r"load_dataset\(\s*['\"]([^'\"]+)['\"]", text):
            if "/" not in call and not call.startswith(("args.", "{")):
                bad.append(f"{os.path.basename(path)}: load_dataset('{call}') "
                           f"needs a namespace/name id")
    line("dataset ids are namespaced")

    # Unpinned major versions turn a reproducible box into a moving target, and
    # a silent numpy upgrade breaks the torch the image was built with.
    import re as _re3
    df_all = open(os.path.join(ROOT, "scaffolds", "trainer-image", "Dockerfile")).read()
    # Comments quote the very patterns this check forbids, by way of explaining
    # them. Look at instructions only, or the documentation fails the build.
    df = "\n".join(l for l in df_all.splitlines() if not l.lstrip().startswith("#"))
    # Join backslash continuations so each RUN is one string, then require the
    # pip install ITSELF to carry -c. Searching for the filename anywhere passes
    # even when the flag has been dropped and the file is merely created.
    joined_df = df.replace("\\\n", " ")
    pip_lines = [l for l in joined_df.splitlines() if "pip install" in l]
    if not pip_lines:
        bad.append("Dockerfile has no pip install")
    for l in pip_lines:
        if "-c /tmp/base-constraints.txt" not in l:
            bad.append("Dockerfile pip install lacks -c constraints; pip is free "
                       "to upgrade the image's numpy out from under torch")
    for pkg in ("transformers", "datasets"):
        for spec in _re3.findall(rf'"{pkg}>=[^"]*"', df):
            if "<" not in spec:
                bad.append(f"Dockerfile pins {spec} with no upper bound; a major "
                           f"version can land mid-build")
    line("training image deps are bounded and constrained")

    # Every scaffold on disk must be reachable from the UI, and every mapping
    # must point at something real. A scaffold with no affordance is invisible,
    # and an error message that names it sends people somewhere that isn't there.
    import re as _re2
    scaffold_ids = {os.path.basename(os.path.dirname(m))
                    for m in glob.glob(f"{ROOT}/scaffolds/*/lab.scaffold.json")}
    mapping = _re2.search(r"const map = \{(.*?)\};", html_src, _re2.S)
    mapped, scen_names = {}, []
    if mapping:
        mapped = dict(_re2.findall(r'"([^"]+)":\s*"([^"]+)"', mapping.group(1)))
        block = html_src[html_src.index("const SCENARIOS"):html_src.index("let scenDone")]
        scen_names = _re2.findall(r'name:"([^"]+)"', block)
    for key, sid in mapped.items():
        if key not in scen_names:
            bad.append(f"scaffoldFor maps {key!r} which is not a scenario name")
        if sid not in scaffold_ids:
            bad.append(f"scaffoldFor maps to {sid!r} which is not a scaffold on disk")
    # Reachable = mapped to a scenario, or rendered somewhere explicit.
    explicit = {sid for sid in scaffold_ids
                if f'"{sid}"' in html_src and sid not in mapped.values()}
    unreachable = scaffold_ids - set(mapped.values()) - explicit
    for sid in sorted(unreachable):
        bad.append(f"scaffold {sid!r} has no way to reach it from the page")
    line("every scaffold reachable from the UI",
         f"{len(scaffold_ids)} scaffolds, {len(mapped)} mapped")

    # the dashboard must not ship unescaped server data into innerHTML
    html = html_src
    for call in __import__("re").findall(r"rich\([^\n]{0,110}", html):
        if any(t in call for t in ("r.", "LAB.", "h.", "sc.", "ev.")) and "esc(" not in call:
            bad.append("unescaped server data in rich(): " + call[:60])
    line("no unescaped server data in the page")

    # the launchers must exist and parse
    for name, checker in (("start.sh", ["sh", "-n"]), ("start.cmd", None)):
        path = os.path.join(ROOT, name)
        if not os.path.exists(path):
            bad.append(f"{name} missing")
        elif checker and subprocess.run(checker + [path], capture_output=True).returncode:
            bad.append(f"{name} does not parse")
    # start.sh must not depend on external binaries; a broken PATH has to still
    # produce the true error rather than a misleading one
    sh = open(os.path.join(ROOT, "start.sh")).read()
    for tool in ("dirname", "basename", "readlink", "grep", "sed", "awk"):
        if f"$({tool} " in sh or f"`{tool} " in sh:
            bad.append(f"start.sh shells out to {tool}; use builtins")
    line("launchers present and builtin-only")

    # every source compiles
    for f in glob.glob(f"{ROOT}/**/*.py", recursive=True):
        if "__pycache__" in f:
            continue
        try:
            ast.parse(open(f).read())
        except SyntaxError as e:
            bad.append(f"{os.path.basename(f)}: {e}")
    if shutil.which("node") and subprocess.run(["node", "--check", f"{ROOT}/server.js"], capture_output=True).returncode:
        bad.append("server.js does not parse")
    line("all sources parse")

    if bad:
        print("\n  problems:")
        for b in bad:
            print("   -", b)
    results.append(("integrity", not bad))
    return 0 if not bad else 1


integrity()
HAVE_NODE = bool(shutil.which("node"))
if HAVE_NODE:
    run("contract · node", [sys.executable, "selftest.py", "node", "7801"])
else:
    print("\n  node is not installed: skipping the Node server's contract suite")
run("contract · python", [sys.executable, "selftest.py", "python", "7802"])
run("lifecycle", [sys.executable, "tests/test_lifecycle.py"])
run("scaffolds", [sys.executable, "tests/test_scaffolds.py"])
run("launcher", [sys.executable, "tests/test_launcher.py"])

print(f"\n{'=' * 62}")
for name, good in results:
    print(f"  {'PASS' if good else 'FAIL'}  {name}")
failed = [n for n, g in results if not g]
print(f"{'=' * 62}")
print(("  all suites pass" if not failed else "  FAILED: " + ", ".join(failed)) + "\n")
sys.exit(1 if failed else 0)

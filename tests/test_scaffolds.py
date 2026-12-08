#!/usr/bin/env python3
"""
Scaffolds: what can be checked without a GPU, Docker or torch.

    python3 tests/test_scaffolds.py

  - every script answers --help, so a typo in a manifest fails here, not mid-lab
  - the two stdlib-only harness scripts reach the verdicts their lessons rely on
  - the harness gate gives the same answers on real input files as on its demos

The training, fine-tuning and neuron scripts need torch and a model download;
they are exercised by the lab itself, not here.
"""
import glob
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCAFFOLDS = os.path.join(ROOT, "scaffolds")
fails = []


def check(label, ok, note=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {label:<52}{note}")
    if not ok:
        fails.append(label)


def run(args, cwd=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable] + args, capture_output=True, text=True, timeout=300, cwd=cwd, env=env)
    return p.returncode, p.stdout + p.stderr


print("\n-- every script answers --help --")
for path in sorted(glob.glob(os.path.join(SCAFFOLDS, "*", "*.py"))):
    code, out = run([path, "--help"])
    check(os.path.relpath(path, SCAFFOLDS), code == 0 and "usage:" in out and "Traceback" not in out,
          "" if code == 0 else out.strip()[-60:])

print("\n-- harness gate demos --")
gate = os.path.join(SCAFFOLDS, "harness-eval", "harness_gate.py")
code, out = run([gate, "--demo"])
check("same accuracy at higher cost is blocked", code == 1 and "VERDICT  BLOCKED" in out)
check("  and it names what regressed", "Regressed: tokens" in out)
code, out = run([gate, "--demo-honest"])
check("a real improvement passes", code == 0 and "VERDICT  PASS" in out)

print("\n-- harness gate on files --")
tmp = tempfile.mkdtemp(prefix="homelab-scaffolds-")
try:
    rng = random.Random(1)
    rows = [{"task": f"t{i}", "resolved": i % 3 != 0, "tokens": 40000 + rng.randint(0, 9000),
             "tool_calls": 20 + i % 5, "turns": 8 + i % 3, "seconds": 120 + i} for i in range(40)]

    def write(name, data):
        path = os.path.join(tmp, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(json.dumps(r) for r in data) + "\n")
        return path

    base = write("baseline.jsonl", rows)
    code, out = run([gate, "--baseline", base, "--candidate", write("same.jsonl", rows)])
    check("an identical candidate passes", code == 0 and "40 paired tasks" in out and "VERDICT  PASS" in out)
    code, out = run([gate, "--baseline", base,
                     "--candidate", write("costly.jsonl", [{**r, "tokens": r["tokens"] * 2} for r in rows])])
    check("doubling the tokens is blocked", code == 1 and "Regressed: tokens" in out)
    code, out = run([gate, "--baseline", base, "--candidate", write("fewer.jsonl", rows[:30])])
    check("only tasks in both runs are compared", code == 0 and "30 paired tasks" in out)
    code, out = run([gate, "--baseline", base,
                     "--candidate", write("other.jsonl", [{**r, "task": "x" + r["task"]} for r in rows])])
    check("no tasks in common is an error, not a pass", code != 0 and "No task ids in common" in out)
    code, out = run([gate, "--baseline", base, "--candidate", write("bad.jsonl", [{"resolved": True}])])
    check("a row without a task id is rejected", code != 0 and "needs at least 'task' and 'resolved'" in out)
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print("\n-- judge audit demos --")
audit = os.path.join(SCAFFOLDS, "harness-eval", "judge_audit.py")
code, out = run([audit, "--demo"])
check("a sound judge is fit for gating", code == 0 and "JUDGE FIT FOR GATING" in out)
code, out = run([audit, "--demo-broken"])
check("a biased judge is not", code == 1 and "JUDGE NOT FIT FOR GATING" in out)
check("  and each failed property is named",
      all(s in out for s in ("judge agrees with itself", "position preference", "score not driven by length")))

print("\nscaffolds: " + ("ALL PASS" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)

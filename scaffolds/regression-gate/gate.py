#!/usr/bin/env python3
"""
Nightly regression gate. Blocks a candidate checkpoint if it regresses against
the incumbent, and exits non-zero so CI can act on it.

    python gate.py --self-test            # prove the gate is deterministic
    python gate.py --measure-noise        # derive a tolerance from real variance
    python gate.py --candidate a --incumbent b

The hard part is not the comparison. It is making the comparison trustworthy
enough that people do not route around it. A flaky gate is disabled within two
weeks, so determinism here is not academic - it is what buys the gate its
authority.

This ships with a synthetic model and eval set so it runs in seconds on any
machine, including one with no GPU. Swap load_model and load_eval for your own
and the rest of the harness is unchanged.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

SEGMENTS = ["enterprise", "smb", "trial"]


def load_deps():
    """Deferred so --help works without torch installed."""
    global np, torch, nn
    try:
        import numpy as np
        import torch
        import torch.nn as nn
    except ImportError as exc:
        sys.exit(f"{exc}\n\nNeeds torch and numpy. This one runs fine on CPU:\n"
                 "  pip install torch numpy")


def pin(seed=0):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def load_eval(seed=1234):
    """Pinned eval set. The hash goes in the report so 'the data changed'
    is never an available excuse for a surprising result."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1200, 32, generator=g)
    w = torch.randn(32, 1, generator=g)
    y = ((x @ w).squeeze() + 0.3 * torch.randn(1200, generator=g) > 0).long()
    seg = torch.randint(0, len(SEGMENTS), (1200,), generator=g)
    payload = x.numpy().tobytes() + y.numpy().tobytes() + seg.numpy().tobytes()
    return x, y, seg, hashlib.sha256(payload).hexdigest()[:16]


def load_model(tag, degrade=0.0):
    """Stand-in for pulling a checkpoint from your registry."""
    pin(hash(tag) % 10000)
    m = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 2))
    if degrade:
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * degrade)
    return m.eval()


def evaluate(model, x, y, seg):
    # no_grad as a context manager, not a decorator: a decorator evaluates
    # torch at import time and defeats the deferred import above.
    with torch.no_grad():
        pred = model(x).argmax(-1)
        out = {"overall": float((pred == y).float().mean())}
        for i, name in enumerate(SEGMENTS):
            mask = seg == i
            out[name] = float((pred[mask] == y[mask]).float().mean()) if mask.any() else float("nan")
    return out


def git_sha():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or "nogit"
    except Exception:                                       # noqa: BLE001
        return "nogit"


def self_test(x, y, seg):
    """The gate has to prove its own determinism before anyone trusts a verdict."""
    print("Determinism self-test: scoring the same checkpoint twice.")
    pin(0); a = evaluate(load_model("incumbent"), x, y, seg)
    pin(0); b = evaluate(load_model("incumbent"), x, y, seg)
    same = all(abs(a[k] - b[k]) == 0.0 for k in a)
    for k in a:
        print(f"  {k:<12} {a[k]:.10f}  {b[k]:.10f}  {'ok' if a[k] == b[k] else 'DIFFERS'}")
    print("PASS - identical.\n" if same else "FAIL - the gate is not deterministic.\n")
    return 0 if same else 1


def measure_noise(x, y, seg, n=5):
    """Set tolerance from measured spread, not from a round number that feels safe."""
    print(f"Scoring the incumbent {n} times to measure run-to-run noise.")
    runs = []
    for i in range(n):
        pin(i)                                   # vary the nuisance seed, not the data
        runs.append(evaluate(load_model("incumbent"), x, y, seg))
    for k in runs[0]:
        vals = [r[k] for r in runs]
        spread = max(vals) - min(vals)
        print(f"  {k:<12} spread {spread:.6f}  (min {min(vals):.6f} max {max(vals):.6f})")
    worst = max(max(r[k] for r in runs) - min(r[k] for r in runs) for k in runs[0])
    suggested = max(worst * 3, 1e-6)
    print(f"\nWorst spread {worst:.6f}. Suggested tolerance {suggested:.6f} (3x observed).")
    print("A tolerance inside the noise band produces flaky failures and the gate gets disabled.")
    return suggested


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate", default="candidate")
    p.add_argument("--incumbent", default="incumbent")
    p.add_argument("--tol", type=float, default=0.002)
    p.add_argument("--degrade", type=float, default=0.0,
                   help="corrupt the candidate on purpose, to test that the gate catches it")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--measure-noise", action="store_true")
    p.add_argument("--report", default="gate_report.json")
    args = p.parse_args()
    load_deps()

    x, y, seg, data_hash = load_eval()

    if args.self_test:
        return self_test(x, y, seg)
    if args.measure_noise:
        measure_noise(x, y, seg)
        return 0

    t0 = time.time()
    pin(0); inc = evaluate(load_model(args.incumbent), x, y, seg)
    pin(0); cand = evaluate(load_model(args.candidate, degrade=args.degrade), x, y, seg)

    print(f"eval set {data_hash} · {len(y)} rows · tolerance {args.tol}")
    print(f"{'metric':<14}{'incumbent':>12}{'candidate':>12}{'delta':>12}   verdict")
    regressions = []
    for k in inc:
        d = cand[k] - inc[k]
        bad = d < -args.tol
        if bad:
            regressions.append(k)
        print(f"{k:<14}{inc[k]:>12.4f}{cand[k]:>12.4f}{d:>+12.4f}   "
              f"{'REGRESSION' if bad else 'ok'}")

    report = {
        "verdict": "fail" if regressions else "pass",
        "regressions": regressions,
        "tolerance": args.tol,
        "data_hash": data_hash,
        "git_sha": git_sha(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "driver_seen": torch.cuda.is_available(),
        "incumbent": inc,
        "candidate": cand,
        "elapsed_s": round(time.time() - t0, 3),
    }
    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    print(f"\nreport written to {args.report}")
    if regressions:
        # A model that gains overall while losing a segment must still fail.
        print(f"BLOCKED - regressed on: {', '.join(regressions)}")
        if "overall" not in regressions:
            print("Note: overall held or improved. Only the segmented view caught this,")
            print("which is the entire reason the gate scores segments separately.")
        return 1
    print("PASS - no regression beyond tolerance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

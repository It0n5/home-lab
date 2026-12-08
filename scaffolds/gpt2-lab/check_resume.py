#!/usr/bin/env python3
"""
Gate 9's assertion. Compares a resumed run against an uninterrupted reference
and fails loudly if they diverge.

    python check_resume.py --ref ref.jsonl --resumed resumed.jsonl --from-step 100

Exit code is the point: 0 means the resume was faithful, 1 means it was not.
Wire this into CI and the failure becomes visible on the day it appears rather
than three weeks later when a result will not reproduce.
"""

import argparse
import json
import sys


def load(path):
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[rec["step"]] = rec["loss"]      # last write wins if a run was repeated
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref", default="ref.jsonl")
    p.add_argument("--resumed", default="resumed.jsonl")
    p.add_argument("--from-step", type=int, default=100)
    p.add_argument("--tol", type=float, default=1e-6)
    args = p.parse_args()

    ref, res = load(args.ref), load(args.resumed)
    steps = sorted(s for s in res if s >= args.from_step and s in ref)

    if not steps:
        print(f"No overlapping steps at or after {args.from_step}.")
        print(f"  reference covers {min(ref, default='-')}..{max(ref, default='-')}")
        print(f"  resumed covers   {min(res, default='-')}..{max(res, default='-')}")
        print("The reference run has to extend past the resume point for this to mean anything.")
        return 1

    worst, worst_step = 0.0, None
    print(f"{'step':>6}  {'reference':>12}  {'resumed':>12}  {'delta':>10}")
    for s in steps:
        d = abs(ref[s] - res[s])
        if d > worst:
            worst, worst_step = d, s
        flag = "" if d <= args.tol else "  <-- diverged"
        print(f"{s:>6}  {ref[s]:>12.6f}  {res[s]:>12.6f}  {d:>10.2e}{flag}")

    print(f"\ncompared {len(steps)} steps · max divergence {worst:.3e} at step {worst_step} "
          f"· tolerance {args.tol:.0e}")

    if worst <= args.tol:
        print("PASS — resume is faithful.")
        return 0

    print("FAIL — resume is not faithful.")
    if worst > 0.1:
        print("  Diverges immediately and hard: RNG state is missing, or the DataLoader")
        print("  reseeded. A shuffled loader needs its generator restored too.")
    else:
        print("  Diverges slowly: optimizer moments were probably not restored before")
        print("  the first step. Check that opt.load_state_dict ran ahead of the loop.")
    return 1


if __name__ == "__main__":
    sys.exit(main())

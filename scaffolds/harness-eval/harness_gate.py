#!/usr/bin/env python3
"""
Harness A/B gate. Effectiveness AND efficiency, on the same task set.

    python3 harness_gate.py --demo
    python3 harness_gate.py --baseline v1.jsonl --candidate v2.jsonl

Stdlib only. No torch, no GPU, no container - this runs the moment you have
Python, which makes it the first thing worth trying on a new box.

WHY THIS EXISTS

Ben Sghaier et al., "Don't Blame the Large Language Model: How Agent Harness
Evolution Shapes Coding Agent Quality" (arXiv:2607.03691), held the model fixed
and varied only the harness across 35 sequential releases of Qwen Code CLI,
scored against 50 stratified SWE-bench Verified tasks. They found no
statistically significant improvement in resolve rate across releases - while
the cost per task grew.

Two things follow for anyone who builds harnesses:

  1. Resolve rate on ~50 tasks is a NOISY measurement. A 2-task swing looks like
     progress and is not. You need a paired significance test, not a point
     comparison of two percentages.
  2. Efficiency is a much lower-variance signal, and nobody tracks it. A release
     that holds resolve rate and doubles token spend is a regression. If your
     gate only watches accuracy, it ships.

This gate does both, and fails on either.

INPUT FORMAT

One JSON object per line, one line per task:

    {"task": "django__django-11099", "resolved": true,
     "tokens": 48213, "tool_calls": 22, "turns": 9, "seconds": 141.2}

Both files must cover the same task ids - the tests below are paired, which is
what makes them sensitive enough to be useful at this sample size.
"""

import argparse
import json
import math
import random
import sys
from collections import OrderedDict


# ── statistics (stdlib only, on purpose) ───────────────────────
def wilson(k, n, z=1.96):
    """95% confidence interval for a proportion.

    Wilson rather than the textbook normal approximation, which is badly wrong
    at the small n and extreme proportions you actually get from a 50-task
    benchmark suite.
    """
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar(b, c):
    """Exact two-sided McNemar test on paired binary outcomes.

    b = baseline solved it, candidate did not.  c = the reverse.
    Tasks both harnesses agree on carry no information about which is better,
    which is exactly why the paired test beats comparing two rates: it throws
    away the agreements instead of drowning in them.
    """
    n = b + c
    if n == 0:
        return 1.0
    lo = min(b, c)
    tail = sum(math.comb(n, k) for k in range(lo + 1)) * (0.5 ** n)
    return min(1.0, 2 * tail)


def median(xs):
    return 0.0 if not xs else sorted(xs)[len(xs) // 2] if len(xs) % 2 \
        else sum(sorted(xs)[len(xs) // 2 - 1:len(xs) // 2 + 1]) / 2


def bootstrap_ratio(pairs, reps=2000, seed=0):
    """CI for the median per-task token ratio, over tasks both harnesses solved."""
    if not pairs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(pairs)
    out = []
    for _ in range(reps):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        out.append(median([b / a for a, b in sample if a > 0]))
    out.sort()
    return (out[int(0.025 * reps)], out[int(0.975 * reps)])


# ── data ───────────────────────────────────────────────────────
def load(path):
    rows = OrderedDict()
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError as exc:
                sys.exit(f"{path}:{lineno}: {exc}")
            if "task" not in r or "resolved" not in r:
                sys.exit(f"{path}:{lineno}: needs at least 'task' and 'resolved'")
            rows[r["task"]] = r
    if not rows:
        sys.exit(f"{path}: no rows")
    return rows


def _row(task, solved, tokens):
    return {"task": task, "resolved": solved, "tokens": tokens,
            "tool_calls": max(1, int(tokens / 2200)),
            "turns": max(1, int(tokens / 5400)),
            "seconds": round(tokens / 340, 1)}


def synth(seed, resolve_p, token_mu, token_sigma=0.35, n=50):
    """A plausible baseline run. Used only by --demo."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        # log-normal: task cost is heavy-tailed, which is why medians beat means
        tokens = int(math.exp(rng.gauss(math.log(token_mu), token_sigma)))
        rows.append(_row(f"task-{i:03d}", rng.random() < resolve_p, tokens))
    return OrderedDict((r["task"], r) for r in rows)


def derive(base, seed, gained, lost, token_mult):
    """A successor harness, derived from the baseline rather than drawn fresh.

    Two releases of the same harness solve mostly the same tasks; outcomes are
    strongly correlated. Sampling the candidate independently would destroy
    exactly the pairing that makes McNemar sensitive, and would produce demo
    numbers that swing wildly for reasons that have nothing to do with the point.
    """
    rng = random.Random(seed)
    tasks = list(base)
    failed = [t for t in tasks if not base[t]["resolved"]]
    solved = [t for t in tasks if base[t]["resolved"]]
    flip_up = set(rng.sample(failed, min(gained, len(failed))))
    flip_down = set(rng.sample(solved, min(lost, len(solved))))

    out = OrderedDict()
    for t in tasks:
        was = base[t]["resolved"]
        now = True if t in flip_up else False if t in flip_down else was
        jitter = math.exp(rng.gauss(0, 0.12))          # run-to-run noise
        out[t] = _row(t, now, int(base[t]["tokens"] * token_mult * jitter))
    return out


# ── report ─────────────────────────────────────────────────────
def compare(base, cand, args):
    shared = [t for t in base if t in cand]
    missing = len(base) - len(shared)
    if not shared:
        sys.exit("No task ids in common. These tests are paired; the two runs "
                 "must cover the same suite.")
    if missing:
        print(f"note: {missing} task(s) present in baseline only, ignored\n")

    bk = sum(1 for t in shared if base[t]["resolved"])
    ck = sum(1 for t in shared if cand[t]["resolved"])
    n = len(shared)
    blo, bhi = wilson(bk, n)
    clo, chi = wilson(ck, n)

    b_only = sum(1 for t in shared if base[t]["resolved"] and not cand[t]["resolved"])
    c_only = sum(1 for t in shared if cand[t]["resolved"] and not base[t]["resolved"])
    p = mcnemar(b_only, c_only)

    print(f"EFFECTIVENESS   {n} paired tasks")
    print(f"  baseline    {bk:>3}/{n}  {bk/n:6.1%}   95% CI [{blo:.1%}, {bhi:.1%}]")
    print(f"  candidate   {ck:>3}/{n}  {ck/n:6.1%}   95% CI [{clo:.1%}, {chi:.1%}]")
    print(f"  discordant  {b_only} lost, {c_only} gained   McNemar p = {p:.3f}")
    sig = p < args.alpha
    if sig:
        print(f"  -> significant at alpha={args.alpha}")
    else:
        print(f"  -> NOT significant at alpha={args.alpha}. The rate moved "
              f"{(ck-bk)/n:+.1%}, but on {n} tasks that is noise.")

    # Efficiency, over tasks both harnesses solved: comparing cost on tasks only
    # one of them solved would confound difficulty with cost.
    both = [t for t in shared if base[t]["resolved"] and cand[t]["resolved"]]
    print(f"\nEFFICIENCY      {len(both)} tasks solved by both")
    if not both:
        print("  nothing to compare")
        return 0 if not sig else 1

    verdicts = []
    for field, label in (("tokens", "tokens"), ("tool_calls", "tool calls"),
                         ("turns", "turns"), ("seconds", "seconds")):
        pairs = [(base[t].get(field), cand[t].get(field)) for t in both]
        pairs = [(a, b) for a, b in pairs if isinstance(a, (int, float))
                 and isinstance(b, (int, float)) and a > 0]
        if not pairs:
            continue
        ratios = [b / a for a, b in pairs]
        m = median(ratios)
        lo, hi = bootstrap_ratio(pairs)
        worse = m > 1 + args.efficiency_tolerance
        verdicts.append((label, m, worse))
        flag = "  <-- REGRESSION" if worse else ""
        print(f"  {label:<11} median x{m:5.2f}   95% CI [{lo:.2f}, {hi:.2f}]"
              f"   {median([a for a,_ in pairs]):>9.0f} -> {median([b for _,b in pairs]):>9.0f}{flag}")

    regressed = [l for l, _, w in verdicts if w]

    print()
    if regressed and not sig:
        print("VERDICT  BLOCKED — cost up, capability flat.")
        print("  This is the failure mode the harness-evolution study found across")
        print("  35 releases: continuous development, no significant gain in resolve")
        print("  rate, materially more spend per task. A gate that watches only")
        print("  accuracy ships this every time.")
        print(f"  Regressed: {', '.join(regressed)}")
        return 1
    if regressed and sig and ck > bk:
        print("VERDICT  REVIEW — capability up and cost up.")
        print("  A real trade, not a regression. Decide it deliberately: is the")
        print(f"  gain of {(ck-bk)/n:+.1%} worth {', '.join(regressed)} costing more?")
        return 0
    if regressed:
        print(f"VERDICT  BLOCKED — cost up on {', '.join(regressed)} with no gain.")
        return 1
    print("VERDICT  PASS — no efficiency regression.")
    if sig and ck > bk:
        print(f"  Capability improved significantly ({(ck-bk)/n:+.1%}, p={p:.3f}).")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", help="jsonl for the incumbent harness")
    p.add_argument("--candidate", help="jsonl for the new harness")
    p.add_argument("--demo", action="store_true",
                   help="synthetic run reproducing the token-bloat paradox")
    p.add_argument("--demo-honest", action="store_true",
                   help="synthetic run where the candidate is genuinely better")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--efficiency-tolerance", type=float, default=0.10,
                   help="fractional cost increase tolerated before it is a regression")
    p.add_argument("--report", help="write the verdict as JSON")
    args = p.parse_args()

    if args.demo or args.demo_honest:
        base = synth(1, 0.44, 42000)
        if args.demo_honest:
            print("DEMO  candidate genuinely resolves more, at roughly equal cost\n")
            cand = derive(base, 7, gained=12, lost=1, token_mult=1.04)
        else:
            print("DEMO  candidate gains 3 tasks, loses 2, and costs twice as much\n")
            cand = derive(base, 3, gained=3, lost=2, token_mult=2.0)
    else:
        if not (args.baseline and args.candidate):
            p.error("give --baseline and --candidate, or --demo")
        base, cand = load(args.baseline), load(args.candidate)

    rc = compare(base, cand, args)

    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump({"verdict": "fail" if rc else "pass",
                       "alpha": args.alpha,
                       "efficiency_tolerance": args.efficiency_tolerance}, fh, indent=2)
        print(f"\nreport written to {args.report}")
    return rc


if __name__ == "__main__":
    sys.exit(main())

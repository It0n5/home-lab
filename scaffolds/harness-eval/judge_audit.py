#!/usr/bin/env python3
"""
Audit the judge before you trust the gate.

    python3 judge_audit.py --demo
    python3 judge_audit.py --scores scores.jsonl

Stdlib only. No model calls - it audits scores you already collected, so it runs
anywhere and costs nothing.

WHY THIS EXISTS

Once an eval harness scores with an LLM judge rather than a compiler or a test
suite, the judge becomes part of your trust boundary and nobody audits it. The
recursive-self-improvement literature is blunt about where that ends: systems
grounded in formal verifiers improve stably, while systems relying on unchecked
LLM-as-a-judge drift, because small evaluator errors get amplified by whatever
is optimising against them. The optimiser finds the judge's blind spots faster
than you do.

You cannot make a judge perfect. You can measure four things, cheaply, and
refuse to ship a gate whose judge fails them:

  SELF-CONSISTENCY   score the same output repeatedly. A judge that disagrees
                     with itself sets a noise floor, and any tolerance tighter
                     than that floor produces flaky failures.
  ANCHOR SEPARATION  score known-good and known-bad outputs. A judge that
                     cannot separate deliberate garbage from a correct answer
                     is measuring style, not quality.
  POSITION BIAS      in pairwise comparisons, swap the order. A judge that
                     prefers whichever came first is a coin flip with prose.
  LENGTH BIAS        correlate score with output length. Strong positive
                     correlation means "write more" is a cheaper way to win
                     than "be right" - and that is what will be optimised.

INPUT FORMAT

One JSON object per line:

    {"item": "case-01", "kind": "repeat", "score": 0.82}
    {"item": "anchor-good-1", "kind": "anchor_good", "score": 0.91, "length": 240}
    {"item": "anchor-bad-1", "kind": "anchor_bad", "score": 0.12, "length": 210}
    {"item": "pair-04", "kind": "pairwise", "winner": "A", "order": "AB"}

`kind` picks the test. Anything else is ignored, so you can pass a log that
carries other rows too.
"""

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict

fails = []


def hdr(title):
    print(f"\n{title}")
    print("-" * len(title))


def verdict(ok, label, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {label:<34}{detail}")
    if not ok:
        fails.append(label)


# ── the four tests ─────────────────────────────────────────────
def self_consistency(rows, tol):
    """Repeat scores for the same item. The spread is your noise floor."""
    hdr("Self-consistency")
    groups = defaultdict(list)
    for r in rows:
        if r.get("kind") == "repeat":
            groups[r["item"]].append(float(r["score"]))
    groups = {k: v for k, v in groups.items() if len(v) > 1}
    if not groups:
        print("  no repeat rows; score at least one output several times")
        return None

    spreads = [max(v) - min(v) for v in groups.values()]
    worst_item = max(groups, key=lambda k: max(groups[k]) - min(groups[k]))
    worst = max(spreads)
    mean_sd = statistics.mean(statistics.pstdev(v) for v in groups.values())
    print(f"  {len(groups)} items, {sum(len(v) for v in groups.values())} scorings")
    print(f"  mean within-item sd  {mean_sd:.3f}")
    print(f"  worst spread         {worst:.3f}  ({worst_item})")
    verdict(worst <= tol, "judge agrees with itself",
            f"tolerance {tol:.2f}")
    print(f"  -> any gate threshold below {worst:.3f} will fail flakily on judge noise alone")
    return worst


def anchors(rows, margin):
    """Known-good against known-bad. If these overlap, the judge is not measuring
    quality and no downstream number means anything."""
    hdr("Anchor separation")
    good = [float(r["score"]) for r in rows if r.get("kind") == "anchor_good"]
    bad = [float(r["score"]) for r in rows if r.get("kind") == "anchor_bad"]
    if not good or not bad:
        print("  no anchors; keep a handful of known-good and deliberately-broken outputs")
        return
    gmin, bmax = min(good), max(bad)
    print(f"  good  n={len(good):<3} min {gmin:.3f}  mean {statistics.mean(good):.3f}")
    print(f"  bad   n={len(bad):<3} max {bmax:.3f}  mean {statistics.mean(bad):.3f}")
    gap = gmin - bmax
    verdict(gap >= margin, "good and bad separate cleanly",
            f"gap {gap:+.3f}, need {margin:+.3f}")
    if gap < margin:
        print("  -> the worst acceptable output scores at or below the best broken one.")
        print("     Fix the rubric before tuning anything downstream.")


def position_bias(rows):
    """Pairwise judging with the order swapped. Preference for position is the
    single most common way an LLM judge is quietly a coin flip."""
    hdr("Position bias")
    pairs = [r for r in rows if r.get("kind") == "pairwise"]
    if not pairs:
        print("  no pairwise rows")
        return
    first_wins = sum(1 for r in pairs
                     if (r["order"] == "AB" and r["winner"] == "A")
                     or (r["order"] == "BA" and r["winner"] == "B"))
    n = len(pairs)
    rate = first_wins / n
    # exact two-sided binomial against a fair coin
    lo = min(first_wins, n - first_wins)
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(lo + 1)) * 0.5 ** n)
    print(f"  {n} comparisons, first-presented won {first_wins} ({rate:.1%})")
    print(f"  two-sided binomial p = {p:.3f}")
    verdict(p >= 0.05, "no significant position preference",
            f"{rate:.1%} vs 50%")
    if p < 0.05:
        print("  -> randomise or average both orders before using this judge in a gate")


def length_bias(rows, limit):
    """Correlation between score and length. Strong and positive means the
    cheapest way to score well is to write more, and that is what gets optimised."""
    hdr("Length bias")
    pts = [(float(r["length"]), float(r["score"])) for r in rows
           if r.get("length") is not None and r.get("score") is not None]
    if len(pts) < 8:
        print("  need at least 8 rows carrying both length and score")
        return
    xs = [a for a, _ in pts]
    ys = [b for _, b in pts]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((a - mx) * (b - my) for a, b in pts)
    den = math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
    r = num / den if den else 0.0
    print(f"  n={len(pts)}  Pearson r = {r:+.3f}")
    verdict(abs(r) <= limit, "score not driven by length",
            f"limit +/-{limit:.2f}")
    if r > limit:
        print("  -> longer answers score higher. Cap length in the rubric, or")
        print("     normalise, or the model learns to pad rather than to be right.")


# ── demo data ──────────────────────────────────────────────────
def demo(broken):
    """Two judges: one usable, one that would quietly poison a gate."""
    rng = random.Random(4)
    rows = []
    noise = 0.22 if broken else 0.03
    for i in range(6):
        base = rng.uniform(0.45, 0.85)
        for _ in range(5):
            rows.append({"item": f"case-{i:02d}", "kind": "repeat",
                         "score": round(min(1, max(0, base + rng.gauss(0, noise))), 3)})
    for i in range(8):
        glen = int(rng.uniform(150, 600))
        blen = int(rng.uniform(150, 600))
        gscore = rng.uniform(0.55, 0.75) if broken else rng.uniform(0.82, 0.97)
        bscore = rng.uniform(0.45, 0.70) if broken else rng.uniform(0.05, 0.30)
        if broken:                       # length drives the score
            gscore = min(1, 0.25 + glen / 900)
            bscore = min(1, 0.25 + blen / 900)
        rows.append({"item": f"anchor-good-{i}", "kind": "anchor_good",
                     "score": round(gscore, 3), "length": glen})
        rows.append({"item": f"anchor-bad-{i}", "kind": "anchor_bad",
                     "score": round(bscore, 3), "length": blen})
    for i in range(24):
        order = "AB" if i % 2 == 0 else "BA"
        if broken:
            winner = "A" if order == "AB" else "B"        # always the first shown
            if rng.random() < 0.15:
                winner = "B" if order == "AB" else "A"
        else:
            winner = rng.choice(["A", "B"])
        rows.append({"item": f"pair-{i:02d}", "kind": "pairwise",
                     "winner": winner, "order": order})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scores", help="jsonl of judge scores to audit")
    p.add_argument("--demo", action="store_true", help="audit a well-behaved judge")
    p.add_argument("--demo-broken", action="store_true",
                   help="audit a judge that fails every test")
    p.add_argument("--consistency-tolerance", type=float, default=0.10)
    p.add_argument("--anchor-margin", type=float, default=0.20)
    p.add_argument("--length-r-limit", type=float, default=0.50)
    args = p.parse_args()

    if args.demo or args.demo_broken:
        rows = demo(broken=args.demo_broken)
        print("DEMO  " + ("a judge that would quietly poison a gate"
                          if args.demo_broken else "a judge fit to gate with"))
    elif args.scores:
        rows = []
        with open(args.scores, encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if line.strip():
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        sys.exit(f"{args.scores}:{lineno}: {exc}")
    else:
        p.error("give --scores, or --demo")

    self_consistency(rows, args.consistency_tolerance)
    anchors(rows, args.anchor_margin)
    position_bias(rows)
    length_bias(rows, args.length_r_limit)

    print()
    if fails:
        print(f"JUDGE NOT FIT FOR GATING — failed: {', '.join(fails)}")
        print("A gate is only as trustworthy as the thing doing the scoring.")
        return 1
    print("JUDGE FIT FOR GATING — re-run this whenever the judge model or "
          "rubric changes.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

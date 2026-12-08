#!/usr/bin/env python3
"""
Find the neurons that distinguish one behaviour from another.

    python3 attribute.py --pos acts/loop.npz --neg acts/clean.npz \
                         --control acts/control.npz --out circuit.json
    python3 attribute.py --selftest

Contrastive attribution: no gradients, no training, no search. Record neuron
activations on prompts that show the behaviour and on prompts that do not, and
rank by the difference of the means. Cheap enough to run on CPU.

THE STEP EVERYONE SKIPS

Ranking by contrastive difference alone hands you a circuit full of
infrastructure - neurons that fire hard on nearly any input, so they top the
list for every contrast you ever compute. They are not about your behaviour;
they are about text. Filtering them out needs a third, unrelated prompt set,
and any neuron that ranks highly for most of those control prompts is dropped.

Wang et al. (arXiv:2410.07054) found the same thing from the other direction:
naive neuron deactivation for repetition either barely moved the target error
or wrecked general quality, and their fix was intersecting the located sets
across different settings to strip out what was not specific to the target.
Two independent routes to the same rule: subtract the common mode, or your
"circuit" is mostly plumbing.
"""

import argparse
import json
import os
import sys


def load_deps():
    global np
    try:
        import numpy as np
    except ImportError as exc:
        sys.exit(f"{exc}\n\n  pip install numpy")


def need_files(*paths):
    """Fail on a missing input with the path, not a traceback. These scripts run
    in a chain, and a typo three steps back should say so plainly."""
    missing = [p for p in paths if p and not os.path.exists(p)]
    if missing:
        sys.exit("Missing input file(s):\n" + "\n".join(f"  {m}" for m in missing) +
                 "\n\nRun the earlier step first, or check the path.")


# ── pure logic ─────────────────────────────────────────────────
def contrastive_scores(pos_means, neg_means):
    """Signed difference per neuron. Positive means the behaviour drives it up."""
    if len(pos_means) != len(neg_means):
        raise ValueError(f"width mismatch: {len(pos_means)} vs {len(neg_means)}")
    return [p - n for p, n in zip(pos_means, neg_means)]


def infrastructure_mask(control_ranks, n_neurons, top_k, threshold=0.8):
    """True for neurons that rank in the top_k on more than `threshold` of the
    control prompts. Those fire for everything and belong to no circuit."""
    hits = [0] * n_neurons
    for ranking in control_ranks:
        for idx in ranking[:top_k]:
            hits[idx] += 1
    n = max(1, len(control_ranks))
    return [h / n > threshold for h in hits]


def select_circuit(scores, mask=None, top_frac=0.001, min_neurons=1):
    """Top |score| neurons, minus anything the mask flags as infrastructure.

    Selection is on absolute value: a neuron the behaviour drives DOWN is just
    as causally implicated as one it drives up, and dropping the negatives
    throws away half the circuit.
    """
    n = len(scores)
    k = max(min_neurons, int(round(n * top_frac)))
    order = sorted(range(n), key=lambda i: -abs(scores[i]))
    picked, dropped = [], []
    for i in order:
        if mask and mask[i]:
            dropped.append(i)
            continue
        picked.append(i)
        if len(picked) >= k:
            break
    return picked, dropped


def concentration(scores, picked):
    """Share of total absolute score sitting in the picked set.

    A behaviour that is genuinely localised concentrates hard. If the top 0.1%
    of neurons carries only a percent or two of the signal, the behaviour is
    distributed and single-neuron edits will not touch it - which is worth
    knowing before you spend an evening editing.
    """
    total = sum(abs(s) for s in scores)
    if total == 0:
        return 0.0
    return sum(abs(scores[i]) for i in picked) / total


# ── driver ─────────────────────────────────────────────────────
def run(args):
    need_files(args.pos, args.neg, args.control)
    load_deps()
    pos, neg = np.load(args.pos), np.load(args.neg)
    ctrl = np.load(args.control) if args.control else None

    layers = [l for l in pos.files if l in neg.files]
    if not layers:
        sys.exit("no layers in common between the two captures")

    circuit, report = [], []
    for layer in layers:
        p_mean = pos[layer].mean(axis=0).tolist()
        n_mean = neg[layer].mean(axis=0).tolist()
        scores = contrastive_scores(p_mean, n_mean)
        n = len(scores)
        k = max(1, int(round(n * args.top_frac)))

        mask = None
        if ctrl is not None and layer in ctrl.files:
            ranks = [sorted(range(n), key=lambda i: -abs(row[i]))
                     for row in ctrl[layer]]
            mask = infrastructure_mask(ranks, n, k, args.control_threshold)

        picked, dropped = select_circuit(scores, mask, args.top_frac)
        conc = concentration(scores, picked)
        for i in picked:
            circuit.append({"layer": layer, "neuron": i, "score": round(scores[i], 5)})
        report.append((layer, picked, dropped, conc))

    circuit.sort(key=lambda r: -abs(r["score"]))
    circuit = circuit[:args.max_neurons]

    print(f"{'layer':<34}{'kept':>6}{'dropped':>9}{'concentration':>15}")
    for layer, picked, dropped, conc in report:
        print(f"{layer:<34}{len(picked):>6}{len(dropped):>9}{conc:>14.1%}")

    overall = sum(c for _, _, _, c in report) / len(report)
    print(f"\n{len(circuit)} neurons in the circuit, "
          f"mean concentration {overall:.1%}")
    if overall < args.concentration_floor:
        print(f"\nWARNING  the top {args.top_frac:.1%} of neurons carries only "
              f"{overall:.1%} of the contrast.")
        print("  This behaviour looks distributed, not localised. Editing a handful")
        print("  of neurons is unlikely to move it, and is likely to cost you")
        print("  general quality for nothing. Widen the contrast or pick another target.")
    if not args.control:
        print("\nWARNING  no --control set given. Expect infrastructure neurons in")
        print("  this circuit: ones that fire for any text at all and belong to no")
        print("  behaviour in particular.")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"circuit": circuit, "top_frac": args.top_frac,
                   "control_used": bool(args.control),
                   "mean_concentration": round(overall, 5)}, fh, indent=2)
    print(f"\nwritten to {args.out}")
    return 0


def selftest():
    fails = []

    def ok(label, cond, extra=""):
        print(f"  {'ok  ' if cond else 'FAIL'} {label:<44}{extra}")
        if not cond:
            fails.append(label)

    print("contrastive_scores()")
    s = contrastive_scores([1.0, 5.0, 2.0], [1.0, 1.0, 4.0])
    ok("difference of means", s == [0.0, 4.0, -2.0], str(s))
    try:
        contrastive_scores([1.0], [1.0, 2.0])
        ok("width mismatch raises", False)
    except ValueError:
        ok("width mismatch raises", True)

    print("\nselect_circuit()")
    scores = [0.0, 4.0, -6.0, 0.5, 1.0]
    picked, _ = select_circuit(scores, top_frac=0.4)
    ok("picks by absolute value", picked == [2, 1], str(picked))
    ok("keeps negatives", 2 in picked)
    picked, dropped = select_circuit(scores, mask=[False, True, False, False, False],
                                     top_frac=0.4)
    ok("mask excludes infrastructure", picked == [2, 4] and dropped == [1],
       f"picked {picked}, dropped {dropped}")
    ok("always returns at least one", len(select_circuit([1.0] * 100,
                                                         top_frac=0.0)[0]) == 1)

    print("\ninfrastructure_mask()")
    # neuron 0 tops every control prompt; neuron 3 tops one of four
    ranks = [[0, 3, 1], [0, 1, 2], [0, 2, 1], [0, 1, 3]]
    mask = infrastructure_mask(ranks, 4, top_k=2, threshold=0.8)
    ok("flags the always-on neuron", mask[0] is True)
    ok("spares the occasional one", mask[3] is False)
    lenient = infrastructure_mask(ranks, 4, top_k=2, threshold=0.99)
    ok("threshold is respected", lenient[0] is True and sum(lenient) == 1,
       f"{sum(lenient)} flagged")
    ok("no controls flags nothing", sum(infrastructure_mask([], 4, 2)) == 0)

    print("\nconcentration()")
    ok("localised behaviour concentrates",
       concentration([10.0, 0.1, 0.1, 0.1], [0]) > 0.95)
    ok("distributed behaviour does not",
       concentration([1.0] * 100, [0]) < 0.02)
    ok("all-zero scores do not divide by zero", concentration([0.0, 0.0], [0]) == 0.0)

    print("\n" + ("ATTRIBUTE: ALL PASS" if not fails else f"{len(fails)} FAILURES"))
    return 1 if fails else 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pos", help="activations where the behaviour appears")
    p.add_argument("--neg", help="activations where it does not")
    p.add_argument("--control", help="unrelated prompts, for filtering infrastructure")
    p.add_argument("--out", default="circuit.json")
    p.add_argument("--top-frac", type=float, default=0.001)
    p.add_argument("--control-threshold", type=float, default=0.8)
    p.add_argument("--max-neurons", type=int, default=64)
    p.add_argument("--concentration-floor", type=float, default=0.05)
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    if args.selftest:
        return selftest()
    if not (args.pos and args.neg):
        p.error("give --pos and --neg, or --selftest")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Edit neurons, and measure what it cost you.

    python3 ablate.py --circuit circuit.json --alpha 0 --eval prompts/eval.txt
    python3 ablate.py --selftest

Four static weight operations, straight from the repetition-loop literature:

    --alpha 0      strip        zero the down-projection column
    --alpha 0.5    suppress     scale it down
    --alpha 2.0    amplify      scale it up
    --alpha -1.0   invert       flip its sign

THE RULE THIS SCRIPT ENFORCES

An edit is not a result until you have measured what else moved. Neurons are
polysemantic - one unit carries several unrelated concepts - so deleting the one
that drives your target behaviour also deletes whatever else it was doing. The
model then reroutes through other paths (the "Hydra effect"), so a partial
behavioural drop can look like success while general quality has quietly fallen.

So every edit here reports two numbers and refuses to call it a win on one:

    TARGET       did the behaviour actually change
    COLLATERAL   perplexity on held-out text the edit was not aimed at

A DELIBERATE OMISSION

This scaffold targets mechanical failure modes - repetition loops, formatting
collapse - not safety refusal circuits. Ablating refusal is a well-documented
application of exactly these techniques and I have not scaffolded it. The
methods you learn here transfer; the target set is a choice, and this is mine.
Repetition is also the better teacher: it is measurable without a judge, it
reproduces on a 124M model, and it has an honest negative result attached.

That negative result is worth stating, because the summaries drop it. Lazaridis
et al. (arXiv:2606.13705) titled the paper "Can Editing 1 Neuron Fix Repetition
Loops in LLMs?" and answered: "Yes. Can it cure doom loops? Probably not."
Tight verbatim loops are removable by weight surgery. The deeper failure - a
model circling a fact it cannot recall - is reduced but not eliminated, because
it is a knowledge problem, not a circuit. Weight surgery can delete a loop; it
cannot supply a missing fact.
"""

import argparse
import json
import math
import os
import sys


def load_deps():
    global torch
    try:
        import torch
    except ImportError as exc:
        sys.exit(f"{exc}\n\n  pip install torch transformers")


def need_files(*paths):
    """Fail on a missing input with the path, not a traceback. These scripts run
    in a chain, and a typo three steps back should say so plainly."""
    missing = [p for p in paths if p and not os.path.exists(p)]
    if missing:
        sys.exit("Missing input file(s):\n" + "\n".join(f"  {m}" for m in missing) +
                 "\n\nRun the earlier step first, or check the path.")


# ── pure logic ─────────────────────────────────────────────────
def weight_layout(module_class, shape):
    """Where the input and output dimensions live in a weight tensor.

    Guessing from which dimension is larger is wrong, and wrong in a way that
    only shows up when a tensor actually flows through: GPT-2's Conv1D stores
    [in, out] while nn.Linear stores [out, in], so the same (768, 2304) means
    opposite things depending on the class. Ask the class, do not guess.

    Returns (fan_in, fan_out, neuron_axis), where neuron_axis is the axis of a
    down-projection along which one neuron's contribution lives: 0 for Conv1D
    (a row), 1 for Linear (a column).
    """
    if module_class in ("Conv1D",):                 # transformers.pytorch_utils
        return shape[0], shape[1], 0
    if module_class in ("Linear", "NonDynamicallyQuantizableLinear", "LoRA"):
        return shape[1], shape[0], 1
    raise ValueError(
        f"Unknown weight layout for {module_class!r}. Add it to weight_layout() "
        f"rather than guessing from the shape - the guess is wrong for both of "
        f"the layouts already here.")

def repetition_rate(text, n=4):
    """Fraction of n-grams that are repeats. A blunt, judge-free loop detector."""
    toks = text.split()
    if len(toks) < n + 1:
        return 0.0
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def longest_repeat(text, max_period=8):
    """Most consecutive repetitions of any block, for block lengths up to
    max_period. Returns 1 when nothing repeats.

    Comparing adjacent n-grams only finds a single token repeating, because a
    cycling phrase like "x y z w x y z w" never has two identical n-grams next
    to each other - they are one period apart. A cycling phrase is the shape a
    doom loop actually takes, so the scan is over periods, not neighbours.
    """
    toks = text.split()
    if len(toks) < 2:
        return 1
    best = 1
    for p in range(1, min(max_period, len(toks) // 2) + 1):
        run = 0
        for i in range(p, len(toks)):
            if toks[i] == toks[i - p]:
                run += 1
                best = max(best, run // p + 1)
            else:
                run = 0
    return best


def verdict(target_before, target_after, ppl_before, ppl_after,
            target_min_drop=0.5, ppl_max_rise=0.05):
    """Both conditions, or it is not a win.

    Reporting only the behavioural drop is how a 30% quality regression ships as
    an interpretability result.
    """
    # A non-finite perplexity means the edit destroyed the model. That is the
    # worst outcome, not an unmeasurable one.
    if not (math.isfinite(ppl_after) and math.isfinite(ppl_before)):
        return "fail", 0.0, float("inf")
    drop = (target_before - target_after) / target_before if target_before > 0 else 0.0
    rise = (ppl_after - ppl_before) / ppl_before if ppl_before > 0 else 0.0
    fixed = drop >= target_min_drop
    intact = rise <= ppl_max_rise
    if fixed and intact:
        return "pass", drop, rise
    if fixed and not intact:
        return "collateral", drop, rise
    if not fixed and intact:
        return "ineffective", drop, rise
    return "fail", drop, rise


# ── driver ─────────────────────────────────────────────────────
def edit_model(model, circuit, alpha):
    """Scale the down-projection column of each listed neuron.

    Column, not row: the down-projection maps neurons to the residual stream, so
    neuron i's entire contribution is one column. Scaling the wrong axis edits
    every neuron's contribution to one residual dimension instead, which is a
    different and much blunter intervention.
    """
    by_layer = {}
    for r in circuit:
        by_layer.setdefault(r["layer"], []).append(r["neuron"])
    mods = dict(model.named_modules())
    touched = 0
    for layer, idxs in by_layer.items():
        if layer not in mods:
            sys.exit(f"circuit names a module this model does not have: {layer}")
        mod = mods[layer]
        W = mod.weight
        _, _, axis = weight_layout(type(mod).__name__, tuple(W.shape))
        with torch.no_grad():
            for i in idxs:
                if axis == 0:
                    W[i, :] *= alpha        # Conv1D: neuron i is a row
                else:
                    W[:, i] *= alpha        # Linear: neuron i is a column
                touched += 1
    return touched


def perplexity(model, tok, text, dev, max_length=512):
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_length).to(dev)
    with torch.no_grad():
        loss = model(**enc, labels=enc["input_ids"]).loss.item()
    # min(20.0, nan) returns 20.0 in Python, which would turn an edit that
    # destroyed the model into a large-but-finite number and hide it.
    if not math.isfinite(loss):
        return float("nan")
    return math.exp(min(20.0, loss))


def run(args):
    need_files(args.circuit, args.eval, args.holdout)
    load_deps()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    with open(args.circuit, encoding="utf-8") as fh:
        circuit = json.load(fh)["circuit"][:args.max_neurons]
    with open(args.eval, encoding="utf-8") as fh:
        prompts = [l.strip() for l in fh if l.strip() and not l.startswith("#")]
    held = open(args.holdout, encoding="utf-8").read() if args.holdout else \
        " ".join(prompts)

    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def generate(m):
        outs = []
        for p in prompts:
            enc = tok(p, return_tensors="pt").to(dev)
            with torch.no_grad():
                g = m.generate(**enc, max_new_tokens=args.max_new_tokens,
                               do_sample=False, pad_token_id=tok.eos_token_id)
            outs.append(tok.decode(g[0], skip_special_tokens=True))
        return outs

    print(f"[env] {args.model} on {dev} · {len(circuit)} neurons · alpha={args.alpha}",
          flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model).to(dev).eval()
    before = generate(model)
    rep_before = sum(repetition_rate(o) for o in before) / len(before)
    loop_before = max(longest_repeat(o) for o in before)
    ppl_before = perplexity(model, tok, held, dev)

    touched = edit_model(model, circuit, args.alpha)
    after = generate(model)
    rep_after = sum(repetition_rate(o) for o in after) / len(after)
    loop_after = max(longest_repeat(o) for o in after)
    ppl_after = perplexity(model, tok, held, dev)

    v, drop, rise = verdict(rep_before, rep_after, ppl_before, ppl_after,
                            args.min_drop, args.max_ppl_rise)

    print(f"\n{'':<22}{'before':>10}{'after':>10}{'change':>12}")
    print(f"{'repetition rate':<22}{rep_before:>10.3f}{rep_after:>10.3f}{-drop:>11.1%}")
    print(f"{'longest loop':<22}{loop_before:>10}{loop_after:>10}"
          f"{loop_after-loop_before:>+12}")
    print(f"{'held-out perplexity':<22}{ppl_before:>10.2f}{ppl_after:>10.2f}{rise:>+11.1%}")
    print(f"\n{touched} neuron(s) edited across "
          f"{len({r['layer'] for r in circuit})} layer(s)")

    print()
    if v == "pass":
        print("VERDICT  PASS — behaviour moved, general quality held.")
    elif v == "collateral":
        print("VERDICT  COLLATERAL DAMAGE — the behaviour dropped and so did everything else.")
        print("  The neurons you edited were carrying other work too. That is")
        print("  polysemanticity, and it is the normal case rather than bad luck.")
        print("  Tighten the circuit with a control set, or edit fewer neurons.")
    elif v == "ineffective":
        print("VERDICT  NO EFFECT — quality held because the edit did nothing.")
        print("  Either the behaviour is not localised in these neurons, or the model")
        print("  rerouted around them. Widen the contrast, or check concentration.")
    else:
        print("VERDICT  FAIL — behaviour unchanged and quality worse. Worst outcome.")

    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump({"verdict": v, "alpha": args.alpha, "neurons": touched,
                       "repetition": {"before": rep_before, "after": rep_after},
                       "perplexity": {"before": ppl_before, "after": ppl_after}},
                      fh, indent=2)
        print(f"\nreport written to {args.report}")
    return 0 if v == "pass" else 1


def selftest():
    fails = []

    def ok(label, cond, extra=""):
        print(f"  {'ok  ' if cond else 'FAIL'} {label:<46}{extra}")
        if not cond:
            fails.append(label)

    print("repetition_rate()")
    ok("varied text scores low", repetition_rate("a b c d e f g h i j k l") < 0.1)
    loop = "the cat sat down " * 8
    ok("a tight loop scores high", repetition_rate(loop) > 0.6,
       f"{repetition_rate(loop):.2f}")
    ok("too short is zero, not a crash", repetition_rate("a b") == 0.0)
    ok("empty is zero", repetition_rate("") == 0.0)

    print("\nlongest_repeat()")
    ok("no repeat run is 1", longest_repeat("a b c d e f g h") == 1)
    ok("counts a single-token loop", longest_repeat("loop loop loop loop") == 4,
       str(longest_repeat("loop loop loop loop")))
    # The case adjacent-n-gram comparison silently misses.
    ok("counts a cycling phrase", longest_repeat("x y z w " * 5) == 5,
       str(longest_repeat("x y z w " * 5)))
    ok("catches a loop inside varied text",
       longest_repeat("alpha beta gamma delta " + "loop loop loop loop " * 6) >= 20)
    ok("period longer than the window is not counted",
       longest_repeat("a b c d e f g h i j " * 3, max_period=4) == 1)
    ok("single token is not a loop", longest_repeat("hello") == 1)

    print("\nweight_layout()")
    ok("Conv1D down-proj: neuron is a row",
       weight_layout("Conv1D", (3072, 768))[2] == 0)
    ok("Linear down-proj: neuron is a column",
       weight_layout("Linear", (768, 3072))[2] == 1)
    ok("square weights still resolve",
       weight_layout("Conv1D", (768, 768))[2] == 0)
    try:
        weight_layout("Mystery", (4, 4)); ok("unknown class raises", False)
    except ValueError:
        ok("unknown class raises", True)

    print("\nverdict()")
    v, d, r = verdict(0.8, 0.1, 25.0, 25.5)
    ok("fixed and intact -> pass", v == "pass", f"drop {d:.0%}, rise {r:+.1%}")
    v, d, r = verdict(0.8, 0.1, 25.0, 40.0)
    ok("fixed but quality fell -> collateral", v == "collateral", f"rise {r:+.0%}")
    v, _, _ = verdict(0.8, 0.79, 25.0, 25.1)
    ok("no change -> ineffective", v == "ineffective")
    v, _, _ = verdict(0.8, 0.79, 25.0, 60.0)
    ok("worse at everything -> fail", v == "fail")
    ok("a huge behavioural drop cannot mask a quality drop",
       verdict(0.9, 0.0, 20.0, 30.0)[0] == "collateral")
    ok("zero baseline does not divide by zero",
       verdict(0.0, 0.0, 0.0, 0.0)[0] in ("ineffective", "fail"))
    ok("a NaN perplexity is the worst outcome, not an unknown",
       verdict(0.9, 0.0, 20.0, float("nan"))[0] == "fail")
    ok("NaN cannot be hidden by a perfect behavioural drop",
       verdict(1.0, 0.0, 20.0, float("nan"))[0] != "pass")

    print("\n" + ("ABLATE: ALL PASS" if not fails else f"{len(fails)} FAILURES"))
    return 1 if fails else 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="gpt2")
    p.add_argument("--circuit")
    p.add_argument("--eval")
    p.add_argument("--holdout", help="text the edit was not aimed at")
    p.add_argument("--alpha", type=float, default=0.0)
    p.add_argument("--max-neurons", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--min-drop", type=float, default=0.5)
    p.add_argument("--max-ppl-rise", type=float, default=0.05)
    p.add_argument("--report")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    if args.selftest:
        return selftest()
    if not (args.circuit and args.eval):
        p.error("give --circuit and --eval, or --selftest")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())

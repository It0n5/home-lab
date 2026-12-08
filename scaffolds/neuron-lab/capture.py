#!/usr/bin/env python3
"""
Capture MLP neuron activations. Step one of everything else here.

    python3 capture.py --prompts prompts/repetition.txt --out acts/loop.npz
    python3 capture.py --selftest          # pure logic, no torch needed

Defaults to gpt2 (124M, ~500MB) which runs on CPU in seconds, so the whole
neuron-lab works before the CUDA container exists. Point --model at anything
with a standard MLP block once you have the GPU path working.

WHAT A "NEURON" IS HERE

In a transformer MLP the hidden layer is  h = act(x @ W_in),  and the output is
h @ W_out. Neuron i is dimension i of h. Its influence on the residual stream is
exactly column i of W_out, which is why editing a single neuron is a well-defined
operation: you scale one column and nothing else moves.

For GPT-2 that is the input to `transformer.h[L].mlp.c_proj`, width 3072 per
layer. For Llama-style gated MLPs it is the input to `mlp.down_proj`.
"""

import argparse
import json
import os
import sys

MODULE_HINTS = ("mlp.c_proj", "mlp.down_proj")


def load_deps():
    """Deferred so --help and --selftest work without torch installed."""
    global np, torch
    try:
        import numpy as np
        import torch
    except ImportError as exc:
        sys.exit(f"{exc}\n\nNeeds torch, numpy and transformers. On CPU that is enough:\n"
                 "  pip install torch numpy transformers")


# ── pure logic, testable without a model ───────────────────────
def summarise(rows):
    """Per-neuron summary across a set of prompts.

    Returns mean, max and firing rate. Mean alone is misleading: a neuron that
    fires hard on one prompt out of forty looks identical to one that fires
    weakly on all forty, and they are completely different objects.
    """
    if not rows:
        return {"mean": [], "max": [], "rate": []}
    n = len(rows[0])
    mean, mx, rate = [0.0] * n, [float("-inf")] * n, [0] * n
    for r in rows:
        if len(r) != n:
            raise ValueError(f"ragged activations: expected {n}, got {len(r)}")
        for i, v in enumerate(r):
            mean[i] += v
            if v > mx[i]:
                mx[i] = v
            if v > 0:
                rate[i] += 1
    k = len(rows)
    return {"mean": [m / k for m in mean], "max": mx, "rate": [c / k for c in rate]}


def find_mlp_modules(model):
    """Locate the down-projection of every MLP block, by name."""
    out = []
    for name, mod in model.named_modules():
        if any(name.endswith(h) for h in MODULE_HINTS):
            out.append((name, mod))
    if not out:
        raise SystemExit(
            "No MLP down-projection found. This script looks for modules ending in "
            + " or ".join(MODULE_HINTS) + ".\nInspect your model with:\n"
            "  python -c \"from transformers import AutoModel;"
            "print([n for n,_ in AutoModel.from_pretrained(M).named_modules()])\"")
    return out


def read_prompts(path):
    if not os.path.exists(path):
        sys.exit(f"Missing prompt file: {path}\n"
                 "The scaffold ships prompts/ next to these scripts.")
    with open(path, encoding="utf-8") as fh:
        lines = [l.strip() for l in fh if l.strip() and not l.startswith("#")]
    if not lines:
        sys.exit(f"{path}: no prompts (blank lines and # comments are skipped)")
    return lines


# ── capture ────────────────────────────────────────────────────
def capture(args):
    load_deps()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    prompts = read_prompts(args.prompts)
    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] {args.model} on {dev} · {len(prompts)} prompts", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(dev).eval()

    mods = find_mlp_modules(model)
    print(f"[hook] {len(mods)} MLP blocks: {mods[0][0]} .. {mods[-1][0]}", flush=True)

    grabbed = {}

    def hook(name):
        def fn(mod, inputs):
            # Pre-hook: the INPUT to the down-projection is the neuron vector.
            # Hooking the output would give the residual contribution instead,
            # which is not per-neuron and cannot be attributed.
            grabbed[name] = inputs[0].detach()
        return fn

    handles = [m.register_forward_pre_hook(hook(n)) for n, m in mods]

    per_layer = {n: [] for n, _ in mods}
    try:
        with torch.no_grad():
            for p in prompts:
                enc = tok(p, return_tensors="pt", truncation=True,
                          max_length=args.max_length).to(dev)
                model(**enc)
                for name in per_layer:
                    a = grabbed[name][0]                  # [seq, n_neurons]
                    # Last token: the position whose activation actually drives
                    # the next prediction, which is the thing being attributed.
                    per_layer[name].append(a[-1].float().cpu().numpy())
    finally:
        for h in handles:
            h.remove()

    stacked = {n: np.stack(v) for n, v in per_layer.items()}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **stacked)
    meta = {"model": args.model, "device": dev, "prompts": args.prompts,
            "n_prompts": len(prompts), "layers": list(stacked),
            "n_neurons": int(next(iter(stacked.values())).shape[1])}
    with open(args.out + ".json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    size = os.path.getsize(args.out) / 2 ** 20
    print(f"[out] {args.out}  {size:.1f} MiB  "
          f"{len(stacked)} layers x {meta['n_neurons']} neurons", flush=True)
    return 0


def selftest():
    fails = []

    def ok(label, cond, extra=""):
        print(f"  {'ok  ' if cond else 'FAIL'} {label:<38}{extra}")
        if not cond:
            fails.append(label)

    print("summarise()")
    rows = [[0.0, 5.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]
    s = summarise(rows)
    ok("mean", s["mean"] == [0.0, 1.25, 1.0], str(s["mean"]))
    ok("max", s["max"] == [0.0, 5.0, 1.0], str(s["max"]))
    ok("firing rate", s["rate"] == [0.0, 0.25, 1.0], str(s["rate"]))
    ok("spiky and steady have equal means, different rates",
       s["mean"][1] > 0 and s["rate"][1] < s["rate"][2])
    ok("empty input is not a crash", summarise([]) == {"mean": [], "max": [], "rate": []})
    try:
        summarise([[1.0, 2.0], [1.0]])
        ok("ragged input raises", False)
    except ValueError:
        ok("ragged input raises", True)
    print("\n" + ("CAPTURE: ALL PASS" if not fails else f"{len(fails)} FAILURES"))
    return 1 if fails else 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="gpt2")
    p.add_argument("--prompts")
    p.add_argument("--out", default="acts/out.npz")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--selftest", action="store_true",
                   help="exercise the pure logic without torch or a model")
    args = p.parse_args()

    if args.selftest:
        return selftest()
    if not args.prompts:
        p.error("give --prompts, or --selftest")
    return capture(args)


if __name__ == "__main__":
    sys.exit(main())

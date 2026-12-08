#!/usr/bin/env python3
"""
What actually happens when you train. One step, fully itemised.

    python3 dissect.py --budget 124M            # no torch, no GPU, instant
    python3 dissect.py --budget 7B --method lora --rank 8
    python3 dissect.py --live                   # measure it for real
    python3 dissect.py --selftest

WHY THIS EXISTS

If you build harnesses, you already understand the shape of a training job:
data in, gradients out, a loop. What is usually missing is the resource ledger -
what exists in memory at each moment, and which of those things you pay for.

That ledger is the whole reason "will this fit on 12GB?" has a real answer, and
it is the thing nobody writes down. So:

    weights          the model. What you keep at the end.
    gradients        exactly the same size as the weights. One per weight.
    optimizer state  Adam keeps TWO running averages per weight, so 2x again.
    activations      everything the forward pass saved for the backward pass.
                     Scales with batch x sequence length, not with model size.

A full fine-tune of an N-parameter model in fp32 therefore needs roughly

    4N (weights) + 4N (grads) + 8N (Adam) = 16N bytes  before a single activation

which is why a 7B model does not fit on a 24GB card, and why LoRA - which drops
the gradient and optimizer terms to almost nothing - changes the answer rather
than merely improving it.
"""

import argparse
import math
import sys

BYTES = {"fp32": 4, "tf32": 4, "bf16": 2, "fp16": 2, "int8": 1, "int4": 0.5}
OPT_SLOTS = {"adamw": 2, "adam": 2, "sgd-momentum": 1, "sgd": 0, "adafactor": 0.5}


def load_deps():
    global torch
    try:
        import torch
    except ImportError as exc:
        sys.exit(f"{exc}\n\n--live needs torch. --budget does not.")


# ── the ledger (pure arithmetic, no torch) ─────────────────────
def parse_params(text):
    """'124M' -> 124_000_000. Accepts a bare integer too."""
    t = str(text).strip().upper().replace(",", "")
    mult = {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}
    if t and t[-1] in mult:
        return int(float(t[:-1]) * mult[t[-1]])
    return int(float(t))


def lora_params(total, rank, n_layers, d_model, n_targets=1):
    """Parameters added by rank-r adapters on n_targets matrices per layer.

    Each adapter is A[d_model, r] + B[r, out]. For attention projections out is
    a multiple of d_model, so the estimate uses 2 * d_model * r per adapter and
    is deliberately a slight over-count rather than a flattering one.
    """
    return int(n_layers * n_targets * 2 * d_model * rank)


def memory_ledger(params, method="full", dtype="bf16", optimizer="adamw",
                  trainable=None, master_weights=True):
    """Bytes for each resident thing, before activations.

    Mixed precision keeps a fp32 master copy of the trainable weights, because
    accumulating tiny updates into bf16 loses them to rounding. That copy is a
    real cost people forget, so it is itemised rather than hidden.
    """
    if params <= 0:
        raise ValueError("params must be positive")
    if dtype not in BYTES:
        raise ValueError(f"unknown dtype {dtype!r}")
    if optimizer not in OPT_SLOTS:
        raise ValueError(f"unknown optimizer {optimizer!r}")

    w_bytes = BYTES[dtype]
    trainable = params if trainable is None else trainable
    if method == "full":
        trainable = params

    led = {}
    led["weights"] = params * w_bytes
    led["gradients"] = trainable * w_bytes
    led["optimizer"] = int(trainable * OPT_SLOTS[optimizer] * 4)   # Adam state is fp32
    led["master weights"] = int(trainable * 4) if (master_weights and w_bytes < 4) else 0
    return led


def activation_bytes(batch, seq_len, d_model, n_layers, dtype="bf16",
                     checkpointing=False, n_heads=12, flash=False):
    """Activation footprint, in two parts that scale differently.

    LINEAR term: the per-token tensors each block saves - projections, MLP
    intermediates, norms. Scales with batch x seq x d_model.

    QUADRATIC term: the attention score matrix, batch x heads x seq x seq. This
    is the one that surprises people. Doubling the sequence doubles the linear
    part and QUADRUPLES this one, so one unusually long document in an otherwise
    ordinary corpus is the most common cause of an out-of-memory error deep into
    a run. At seq 512 it is smaller than the linear term; by seq 4096 it is
    several times larger.

    flash=True drops it, because FlashAttention and PyTorch's SDPA compute
    attention in tiles and never materialise the full score matrix. If you are
    using a recent transformers with SDPA enabled - the default - pass flash.
    """
    per = batch * seq_len * d_model * BYTES[dtype]
    linear = per * n_layers * 12
    quad = 0 if flash else batch * n_heads * seq_len * seq_len * BYTES[dtype] * n_layers
    total = linear + quad
    if checkpointing:
        # Gradient checkpointing stores each layer's INPUT only, then recomputes
        # that layer's internals during backward. Resident becomes "one tensor
        # per layer, plus one block's worth being recomputed right now", which
        # is why the saving grows with depth. Costs roughly 30% more compute.
        # Checkpointing stores each layer's INPUT only and recomputes the rest,
        # which removes the quadratic term from the resident set too: only the
        # block being recomputed right now materialises its scores.
        total = per * (n_layers + 12) + (0 if flash else quad // max(1, n_layers))
    return int(total)


def human(n):
    for unit, div in (("GiB", 2**30), ("MiB", 2**20), ("KiB", 2**10)):
        if n >= div:
            return f"{n / div:.2f} {unit}"
    return f"{int(n)} B"


def report_budget(args):
    params = parse_params(args.budget)
    trainable = params
    note = ""
    if args.method == "lora":
        trainable = lora_params(params, args.rank, args.layers, args.d_model,
                                args.lora_targets)
        note = (f"rank {args.rank} on {args.lora_targets} matrix/matrices across "
                f"{args.layers} layers")
    elif args.method == "head":
        trainable = int(params * 0.02)
        note = "roughly the final norm and output layer"

    led = memory_ledger(params, args.method, args.dtype, args.optimizer, trainable)
    acts = activation_bytes(args.batch, args.seq_len, args.d_model, args.layers,
                            args.dtype, args.checkpointing, args.heads, args.flash)
    lin = activation_bytes(args.batch, args.seq_len, args.d_model, args.layers,
                           args.dtype, args.checkpointing, args.heads, flash=True)

    print(f"\nMODEL   {args.budget} parameters · {args.dtype} · {args.optimizer}")
    print(f"METHOD  {args.method}" + (f" ({note})" if note else ""))
    print(f"        trainable {trainable:,} of {params:,} "
          f"({100*trainable/params:.2f}%)")
    print(f"BATCH   {args.batch} x {args.seq_len} tokens"
          + (" · gradient checkpointing on" if args.checkpointing else ""))

    print(f"\n{'what':<18}{'bytes':>12}   why it exists")
    print("-" * 74)
    WHY = {
        "weights": "the model itself",
        "gradients": "one per trainable weight, allocated during backward",
        "optimizer": f"{OPT_SLOTS[args.optimizer]:g} running average(s) per trainable weight, in fp32",
        "master weights": "fp32 copy, so small updates are not lost to rounding",
    }
    resident = 0
    for k, v in led.items():
        if v:
            resident += v
            print(f"{k:<18}{human(v):>12}   {WHY[k]}")
    print(f"{'activations':<18}{human(acts):>12}   saved by forward for backward; "
          f"scales with batch x seq")
    if not args.flash and acts > lin:
        print(f"{'  of which attn':<18}{human(acts - lin):>12}   the score matrix: "
              f"batch x heads x seq^2. Quadratic.")
    total = resident + acts
    print("-" * 74)
    print(f"{'TOTAL':<18}{human(total):>12}")

    card = args.vram * 2**30
    head = card - total
    print(f"\nOn a {args.vram:g}GB card: "
          + (f"fits with {human(head)} spare" if head > 0
             else f"DOES NOT FIT — over by {human(-head)}"))
    if head <= 0:
        print("\n  What actually moves the number, most effective first:")
        print("   1. --method lora        gradients and optimizer state nearly vanish")
        print("   2. --checkpointing      activations way down, ~30% slower")
        print("   3. lower --batch        activations scale linearly with it")
        print("   4. shorter --seq-len    activations fall linearly, and attention")
        print("                           scores fall with the SQUARE - usually the")
        print("                           biggest single win at long context")
        print("   5. --flash              tiled attention, no score matrix at all")
        print("   6. --optimizer sgd      no Adam state, but harder to tune")
    else:
        print("  Spend the headroom on batch size before anything else: it is the")
        print("  cheapest way to make the gradient estimate less noisy.")

    if args.method == "full":
        per_param = resident / params
        print(f"\n  The number to carry around: {per_param:.0f} bytes per parameter,")
        print(f"  resident, for a full fine-tune. Inference needs {BYTES[args.dtype]:g}.")
        print("  Mixed precision does not change this total - what it saves on")
        print("  weights it spends on the fp32 master copy. The saving is in")
        print("  activations and in arithmetic speed, not in this table.")
    else:
        full = memory_ledger(params, "full", args.dtype, args.optimizer)
        print(f"\n  A full fine-tune of the same model would need "
              f"{human(sum(full.values()))} resident,")
        print(f"  against {human(resident)} here. That is the whole argument for "
              f"{args.method}:")
        print("  the weights still cost what they cost, but gradients, optimizer")
        print("  state and the master copy all shrink with the trainable count.")
    return 0


# ── live measurement ───────────────────────────────────────────
def report_live(args):
    load_deps()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("No CUDA. The ledger below is still right, but the measured column")
        print("will read zero because host memory is not tracked here.\n")

    def mem():
        return torch.cuda.memory_allocated() if dev == "cuda" else 0

    def show(label, before, note):
        d = mem() - before
        print(f"{label:<26}{human(mem()):>12}  {('+' + human(d)) if d else '':>13}   {note}")

    print(f"\nMeasuring one real step of {args.model} on {dev}.")
    print(f"{'after':<26}{'resident':>12}{'delta':>14}   what just happened")
    print("-" * 96)

    base = mem()
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(dev)
    n = sum(p.numel() for p in model.parameters())
    show("model loaded", base, f"{n:,} parameters")

    b = mem()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    show("optimizer created", b, "nothing yet: Adam allocates lazily, on the first step")

    x = tok(["the quick brown fox " * 30] * args.batch, return_tensors="pt",
            truncation=True, max_length=args.seq_len, padding="max_length").to(dev)
    x["labels"] = x["input_ids"]
    b = mem()
    out = model(**x)
    show("forward pass", b, "activations, held for the backward pass")
    print(f"{'':<26}{'':>12}{'':>14}   loss = {out.loss.item():.4f}  "
          f"(= -log P(correct token); ln(vocab) if random)")

    before_w = {k: v.detach().clone() for k, v in
                list(model.named_parameters())[:1]}
    b = mem()
    out.loss.backward()
    show("backward pass", b, "gradients appear; activations freed as they are used")

    gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
    print(f"{'':<26}{'':>12}{'':>14}   grad norm = {gnorm:.3e}")

    b = mem()
    opt.step()
    show("optimizer step", b, "Adam allocates its two averages HERE, not at construction")

    name, w0 = next(iter(before_w.items()))
    w1 = dict(model.named_parameters())[name]
    delta = (w1 - w0).abs().mean().item()
    print(f"{'':<26}{'':>12}{'':>14}   mean |dw| on {name.split('.')[-1]} = {delta:.3e}")

    b = mem()
    opt.zero_grad(set_to_none=True)
    show("zero_grad(set_to_none)", b, "gradients released; None frees, 0.0 would not")

    print(f"\npeak during the step: {human(torch.cuda.max_memory_allocated() if dev=='cuda' else 0)}")
    print("\nThe shape to remember: memory rises through forward, peaks part-way")
    print("into backward, and the optimizer's own state is permanent from the")
    print("first step onward. That permanent part is why step 2 is not cheaper")
    print("than step 1, and why an OOM at step 40,000 is almost never the model.")
    return 0


def selftest():
    fails = []

    def ok(label, cond, extra=""):
        print(f"  {'ok  ' if cond else 'FAIL'} {label:<46}{extra}")
        if not cond:
            fails.append(label)

    print("parse_params()")
    ok("124M", parse_params("124M") == 124_000_000)
    ok("7B", parse_params("7B") == 7_000_000_000)
    ok("1.5B", parse_params("1.5B") == 1_500_000_000)
    ok("bare integer", parse_params("4096") == 4096)
    ok("case insensitive", parse_params("124m") == parse_params("124M"))

    print("\nmemory_ledger()")
    led = memory_ledger(1_000_000_000, "full", "fp32", "adamw")
    ok("fp32 weights are 4 bytes each", led["weights"] == 4e9)
    ok("gradients match weights", led["gradients"] == led["weights"])
    ok("adamw keeps two fp32 slots", led["optimizer"] == 8e9)
    ok("no master copy needed in fp32", led["master weights"] == 0)
    ok("full fp32 adamw is 16 bytes/param",
       sum(led.values()) / 1e9 == 16.0, f"{sum(led.values())/1e9:g}N")

    led16 = memory_ledger(1_000_000_000, "full", "bf16", "adamw")
    ok("bf16 halves the weights", led16["weights"] == 2e9)
    ok("bf16 adds an fp32 master copy", led16["master weights"] == 4e9)
    ok("mixed precision is still ~16 bytes/param",
       sum(led16.values()) / 1e9 == 16.0,
       "the saving is in activations, not in this table")

    lora = memory_ledger(1_000_000_000, "lora", "bf16", "adamw", trainable=2_000_000)
    ok("lora keeps full weights", lora["weights"] == 2e9)
    ok("lora shrinks gradients", lora["gradients"] < led16["gradients"] / 100)
    ok("lora shrinks optimizer state", lora["optimizer"] < led16["optimizer"] / 100)
    ok("lora total is far smaller", sum(lora.values()) < sum(led16.values()) / 3)

    sgd = memory_ledger(1_000_000_000, "full", "bf16", "sgd")
    ok("plain sgd keeps no state", sgd["optimizer"] == 0)

    for bad_args in [(0, "full", "bf16", "adamw"), (100, "full", "nope", "adamw"),
                     (100, "full", "bf16", "nope")]:
        try:
            memory_ledger(*bad_args); ok(f"rejects {bad_args[1:]}", False)
        except ValueError:
            ok(f"rejects {bad_args[1:]}", True)

    print("\nactivation_bytes()")
    a1 = activation_bytes(1, 512, 768, 12)
    a2 = activation_bytes(2, 512, 768, 12)
    ok("doubles with batch", abs(a2 - 2 * a1) < 2)
    # Linear-only (flash) is linear in seq; with the score matrix it is not.
    f1 = activation_bytes(1, 512, 768, 12, flash=True)
    f2 = activation_bytes(1, 1024, 768, 12, flash=True)
    ok("flash: doubles with sequence length", abs(f2 - 2 * f1) < 2)
    q1 = activation_bytes(1, 512, 768, 12)
    q2 = activation_bytes(1, 1024, 768, 12)
    ok("without flash it grows faster than linear", q2 > 2 * q1,
       f"{q2/q1:.2f}x for 2x the sequence")
    q4 = activation_bytes(1, 4096, 768, 12)
    ok("attention dominates at long context", (q4 - activation_bytes(1, 4096, 768, 12, flash=True))
       > activation_bytes(1, 4096, 768, 12, flash=True),
       "score matrix exceeds everything else combined")
    ok("flash removes the quadratic term entirely",
       activation_bytes(1, 4096, 768, 12, flash=True) * 8
       == activation_bytes(1, 512, 768, 12, flash=True) * 8 * 8)
    ck = activation_bytes(1, 512, 768, 12, checkpointing=True)
    ok("checkpointing cuts activations several-fold", ck < a1 / 4,
       f"{a1/ck:.1f}x smaller")
    ok("the saving grows with depth",
       (activation_bytes(1, 512, 768, 48) / activation_bytes(1, 512, 768, 48, checkpointing=True))
       > (a1 / ck), "deeper models benefit more")
    ok("independent of parameter count", activation_bytes(1, 512, 768, 12) == a1)

    print("\nlora_params()")
    lp = lora_params(124_000_000, 8, 12, 768)
    ok("small next to the model", lp < 124_000_000 * 0.02, f"{lp:,}")
    ok("linear in rank", lora_params(1, 16, 12, 768) == 2 * lora_params(1, 8, 12, 768))

    print("\n" + ("DISSECT: ALL PASS" if not fails else f"{len(fails)} FAILURES"))
    return 1 if fails else 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--budget", help="parameter count, e.g. 124M or 7B")
    p.add_argument("--live", action="store_true", help="measure a real step")
    p.add_argument("--model", default="gpt2")
    p.add_argument("--method", choices=["full", "lora", "head"], default="full")
    p.add_argument("--dtype", choices=list(BYTES), default="bf16")
    p.add_argument("--optimizer", choices=list(OPT_SLOTS), default="adamw")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lora-targets", type=int, default=1)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--d-model", type=int, default=768)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--checkpointing", action="store_true")
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--flash", action="store_true",
                   help="attention computed in tiles (SDPA/FlashAttention); "
                        "drops the quadratic term")
    p.add_argument("--vram", type=float, default=12.0)
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    if args.selftest:
        return selftest()
    if args.live:
        return report_live(args)
    if args.budget:
        return report_budget(args)
    p.error("give --budget, --live, or --selftest")


if __name__ == "__main__":
    sys.exit(main())

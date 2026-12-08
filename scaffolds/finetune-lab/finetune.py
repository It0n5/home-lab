#!/usr/bin/env python3
"""
Actually fine-tune something, and measure whether it worked.

    python3 finetune.py --plan                    # resolve config, no torch needed
    python3 finetune.py --selftest                # the pure logic
    python3 finetune.py --method lora
    python3 finetune.py --method full --lr 5e-5

Three methods on the same task, so the trade is visible rather than asserted:

    --method full     every weight. Most capacity, most memory, easiest to ruin.
    --method lora     low-rank adapters on attention. ~0.5% of the parameters.
    --method head     final layer norm and output only. The cheap baseline that
                      is sometimes enough, and is the honest control.

LoRA is written out here rather than imported from peft. It is about forty lines,
and a harness engineer who has read them can reason about memory, merging and
serving in a way that `get_peft_model()` does not teach.

WHAT MAKES THIS A FINE-TUNE AND NOT A LOOP

train.py in gpt2-lab runs 100 steps at a constant learning rate with no
validation split. That is deliberate - it is an instrument for finding harness
faults, not a way to obtain a model. This script is the other thing:

    train/validation split      held out, so "better" means better on unseen text
    warmup + decay schedule     constant LR is why small fine-tunes diverge
    gradient accumulation       a large effective batch on a 12GB card
    early stopping              on validation, with patience
    before/after perplexity     the number that says whether any of it worked

The last one is the point. A training run that reports only its own falling loss
has told you nothing: loss falls on the data you trained on by construction.
"""

import argparse
import json
import math
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def load_deps():
    """Deferred so --plan, --selftest and --help work without torch."""
    global torch, nn, F
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        sys.exit(f"{exc}\n\nRuns inside the training container.")


# ── pure logic (tested without torch) ──────────────────────────
def split_indices(n, val_frac=0.1, seed=0):
    """Deterministic train/validation split.

    Shuffled, because wikitext articles are ordered and a tail slice would put a
    whole topic in validation. Seeded, because a split that moves between runs
    makes every comparison meaningless.
    """
    if not 0 < val_frac < 1:
        raise ValueError("val_frac must be between 0 and 1")
    idx = list(range(n))
    rng = _Rng(seed)
    for i in range(n - 1, 0, -1):
        j = rng.below(i + 1)
        idx[i], idx[j] = idx[j], idx[i]
    cut = max(1, int(n * val_frac))
    return idx[cut:], idx[:cut]


class _Rng:
    """Tiny LCG, so the split does not depend on torch or numpy being importable."""

    def __init__(self, seed):
        self.s = (seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)

    def below(self, n):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return (self.s >> 33) % n


def lr_at(step, total, base_lr, warmup_frac=0.06, schedule="cosine", min_frac=0.1):
    """Learning rate for a step. Warmup then decay.

    Warmup exists because Adam's second-moment estimate is garbage for the first
    few dozen steps, and a full-size update against a garbage denominator is how
    a fine-tune diverges in its first minute. Decay exists because the last steps
    should be refining, not still bouncing.
    """
    if total <= 0:
        return 0.0
    warm = max(1, int(total * warmup_frac))
    if step < warm:
        return base_lr * (step + 1) / warm
    prog = (step - warm) / max(1, total - warm)
    prog = min(1.0, max(0.0, prog))
    if schedule == "linear":
        factor = 1.0 - prog
    elif schedule == "constant":
        factor = 1.0
    else:
        factor = 0.5 * (1 + math.cos(math.pi * prog))
    return base_lr * (min_frac + (1 - min_frac) * factor)


class EarlyStopper:
    """Stop when validation stops improving.

    `min_delta` matters more than patience: without it, noise counts as
    improvement and the run never stops.
    """

    def __init__(self, patience=3, min_delta=0.01):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.bad = 0
        self.best_step = -1

    def update(self, value, step):
        if value < self.best - self.min_delta:
            self.best, self.best_step, self.bad = value, step, 0
            return "improved"
        self.bad += 1
        return "stop" if self.bad >= self.patience else "waiting"


def effective_batch(batch_size, accum):
    return batch_size * accum


def trainable_summary(total, trainable):
    pct = 100.0 * trainable / total if total else 0.0
    return f"{trainable:,} / {total:,} ({pct:.2f}%)"


# ── LoRA, written out ──────────────────────────────────────────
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

def make_lora(base, rank, alpha):
    """Wrap a Linear/Conv1D so it computes  y = base(x) + (x @ A @ B) * alpha/rank.

    A is initialised random and B zero, so the adapter starts as an exact no-op
    and the model behaves identically until training moves B. Starting from a
    non-zero perturbation of a pretrained model is a good way to lose the thing
    you were fine-tuning from.
    """
    class LoRA(nn.Module):
        def __init__(self, base, rank, alpha):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            w = base.weight
            fan_in, fan_out, _ = weight_layout(type(base).__name__, tuple(w.shape))
            # device= and dtype= from the layer we are wrapping, not the defaults.
            # Without them the adapters are created on CPU while the base model
            # may already be on CUDA, and the first forward dies with
            #   Expected all tensors to be on the same device
            # Deriving them locally means this is correct whether adapters are
            # attached before or after .to(device), which is one less ordering
            # rule to remember.
            kw = {"device": w.device, "dtype": w.dtype}
            self.A = nn.Parameter(torch.randn(fan_in, rank, **kw) * (1.0 / math.sqrt(fan_in)))
            self.B = nn.Parameter(torch.zeros(rank, fan_out, **kw))
            self.scale = alpha / rank

        def forward(self, x):
            return self.base(x) + (x @ self.A @ self.B) * self.scale

    return LoRA(base, rank, alpha)


def apply_lora(model, rank, alpha, target="attn.c_attn"):
    """Attach adapters to the attention projections and freeze everything else."""
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for name, mod in list(model.named_modules()):
        if not name.endswith(target) or "." not in name:
            continue                       # a top-level module has no parent to patch
        parent_name, attr = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), attr, make_lora(mod, rank, alpha))
        n += 1
    if n == 0:
        sys.exit(f"No modules ending in {target!r}. Check --lora-target for this model.")
    return n


def apply_head_only(model):
    for p in model.parameters():
        p.requires_grad = False
    for name, p in model.named_parameters():
        if "ln_f" in name or "lm_head" in name or name.endswith("wte.weight"):
            p.requires_grad = True


# ── driver ─────────────────────────────────────────────────────
def evaluate(model, loader, dev, limit=None):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if limit and i >= limit:
                break
            batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            total += model(**batch).loss.item()
            n += 1
    model.train()
    mean = total / max(1, n)
    # min(20.0, nan) returns 20.0 in Python, which would turn a diverged model
    # into a large-but-finite perplexity and hide the divergence entirely.
    if not math.isfinite(mean):
        return float("nan")
    return math.exp(min(20.0, mean))


def run(args):
    load_deps()
    from torch.utils.data import DataLoader, Subset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from datasets import load_dataset
    try:                                    # keep the log readable
        import datasets
        datasets.disable_progress_bars()
    except Exception:                       # noqa: BLE001
        pass

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        print("[warn] no CUDA; this will be slow but correct", flush=True)
    torch.manual_seed(args.seed)
    torch.cuda.reset_peak_memory_stats() if dev == "cuda" else None

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model).to(dev)

    total_params = sum(p.numel() for p in model.parameters())
    if args.method == "lora":
        n = apply_lora(model, args.rank, args.alpha, args.lora_target)
        print(f"[lora] rank {args.rank}, alpha {args.alpha}, {n} adapters", flush=True)
    elif args.method == "head":
        apply_head_only(model)
    model.to(dev)          # adapters carry the base layer's device, but say it anyway
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[params] trainable {trainable_summary(total_params, trainable)}", flush=True)

    raw = load_dataset(args.dataset, args.dataset_config, split="train")
    raw = raw.filter(lambda r: len(r["text"].strip()) > 200)
    if args.subset:
        raw = raw.select(range(min(args.subset, len(raw))))
    ds = raw.map(lambda b: tok(b["text"], truncation=True, max_length=args.seq_len,
                               padding="max_length"),
                 batched=True, num_proc=2, remove_columns=raw.column_names)
    ds = ds.map(lambda b: {"labels": b["input_ids"]}, batched=True)
    ds.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    tr_idx, va_idx = split_indices(len(ds), args.val_frac, args.seed)
    mk = lambda sub, shuf: DataLoader(Subset(ds, sub), batch_size=args.batch_size,
                                      shuffle=shuf, num_workers=2, pin_memory=True,
                                      drop_last=shuf)
    train_loader, val_loader = mk(tr_idx, True), mk(va_idx, False)
    print(f"[data] {len(tr_idx)} train / {len(va_idx)} val · "
          f"effective batch {effective_batch(args.batch_size, args.accum)}", flush=True)

    ppl_before = evaluate(model, val_loader, dev, args.eval_batches)
    print(f"[base] validation perplexity {ppl_before:.3f}", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(dev, enabled=(args.dtype == "fp16"))
    amp = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    stopper = EarlyStopper(args.patience, args.min_delta)
    best_state = None

    import time
    t0 = time.perf_counter()
    step = 0
    history = []
    stop = False
    for epoch in range(args.epochs):
        if stop:
            break
        # An epoch that ended mid-window left gradients behind. Without this they
        # are added to the first real step of the next epoch, which is a silent
        # oversized update at exactly the point the LR schedule is lowest.
        opt.zero_grad(set_to_none=True)
        for i, batch in enumerate(train_loader):
            batch = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(dev, dtype=amp, enabled=(dev == "cuda")):
                loss = model(**batch).loss / args.accum
            scaler.scale(loss).backward()

            if (i + 1) % args.accum:
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step, args.max_steps, args.lr,
                                args.warmup_frac, args.schedule)
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % args.eval_every == 0 or step >= args.max_steps:
                ppl = evaluate(model, val_loader, dev, args.eval_batches)
                verdict = stopper.update(ppl, step)
                if verdict == "improved":
                    # Keep the weights that produced the number we are going to
                    # report. Reporting the best perplexity while holding the
                    # last, worse weights is exactly the dishonesty this script
                    # exists to argue against.
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}
                history.append({"step": step, "val_ppl": ppl,
                                "lr": opt.param_groups[0]["lr"], "verdict": verdict})
                print(f"step {step:4d}  lr {opt.param_groups[0]['lr']:.2e}  "
                      f"val_ppl {ppl:8.3f}  {verdict}", flush=True)
                if verdict == "stop":
                    print(f"[early stop] no improvement for {args.patience} evals; "
                          f"best {stopper.best:.3f} at step {stopper.best_step}", flush=True)
                    stop = True
                    break
            if step >= args.max_steps:
                stop = True
                break

    dt = time.perf_counter() - t0
    ppl_final = evaluate(model, val_loader, dev, args.eval_batches)
    if best_state is not None and stopper.best < ppl_final:
        model.load_state_dict(best_state)
        print(f"[restore] rolled back to step {stopper.best_step} "
              f"({stopper.best:.3f} beats the final {ppl_final:.3f})", flush=True)
    ppl_after = min(stopper.best, ppl_final)
    delta = (ppl_before - ppl_after) / ppl_before * 100

    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else 0.0
    print(f"\n{'method':<14}{args.method}")
    print(f"{'trainable':<14}{trainable_summary(total_params, trainable)}")
    print(f"{'steps':<14}{step}")
    print(f"{'wall clock':<14}{dt:.1f}s")
    print(f"{'peak VRAM':<14}{peak:.2f} GiB")
    print(f"{'val ppl before':<14}{ppl_before:.3f}")
    print(f"{'val ppl final':<14}{ppl_final:.3f}")
    print(f"{'val ppl best':<14}{ppl_after:.3f}   ({delta:+.1f}%)   "
          f"{'(weights restored)' if best_state is not None and stopper.best < ppl_final else ''}")
    print()
    if delta > 1:
        print(f"IMPROVED on held-out text by {delta:.1f}%.")
    elif delta > -1:
        print("NO REAL CHANGE. Either the LR is too low, the run too short, or the")
        print("adapter is attached somewhere that does not matter.")
    else:
        print(f"WORSE by {-delta:.1f}%. Usually the learning rate. Fine-tuning a")
        print("pretrained model wants roughly 10x less than training from scratch.")

    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            json.dump({"method": args.method, "lr": args.lr, "rank": args.rank,
                       "trainable": trainable, "total": total_params,
                       "steps": step, "seconds": round(dt, 1),
                       "peak_gib": round(peak, 3),
                       "ppl_before": round(ppl_before, 4),
                       "ppl_after": round(ppl_after, 4),
                       "delta_pct": round(delta, 3),
                       "history": history}, fh, indent=2)
        print(f"\nreport written to {args.report}")
    return 0


def selftest():
    fails = []

    def ok(label, cond, extra=""):
        print(f"  {'ok  ' if cond else 'FAIL'} {label:<46}{extra}")
        if not cond:
            fails.append(label)

    print("split_indices()")
    tr, va = split_indices(100, 0.1, seed=0)
    ok("sizes", len(tr) == 90 and len(va) == 10, f"{len(tr)}/{len(va)}")
    ok("disjoint", not (set(tr) & set(va)))
    ok("covers everything", sorted(tr + va) == list(range(100)))
    ok("deterministic", split_indices(100, 0.1, 0) == split_indices(100, 0.1, 0))
    ok("seed changes it", split_indices(100, 0.1, 1) != split_indices(100, 0.1, 0))
    ok("shuffled, not a tail slice", va != list(range(10)), f"val head {va[:4]}")
    try:
        split_indices(10, 1.5)
        ok("rejects a silly fraction", False)
    except ValueError:
        ok("rejects a silly fraction", True)

    print("\nlr_at()")
    ok("starts small", lr_at(0, 1000, 1e-3) < 1e-4, f"{lr_at(0,1000,1e-3):.2e}")
    ok("peaks at end of warmup", abs(lr_at(59, 1000, 1e-3) - 1e-3) < 1e-9,
       f"{lr_at(59,1000,1e-3):.2e}")
    ok("decays after", lr_at(500, 1000, 1e-3) < lr_at(60, 1000, 1e-3))
    ok("never reaches zero", lr_at(999, 1000, 1e-3) > 0)
    ok("warmup is monotonic",
       all(lr_at(i, 1000, 1e-3) <= lr_at(i + 1, 1000, 1e-3) for i in range(0, 58)))
    ok("decay is monotonic",
       all(lr_at(i, 1000, 1e-3) >= lr_at(i + 1, 1000, 1e-3) for i in range(60, 998)))
    ok("linear differs from cosine",
       lr_at(500, 1000, 1e-3, schedule="linear") != lr_at(500, 1000, 1e-3))
    ok("constant holds after warmup",
       abs(lr_at(900, 1000, 1e-3, schedule="constant") - 1e-3) < 1e-9)
    ok("zero total does not divide by zero", lr_at(0, 0, 1e-3) == 0.0)

    print("\nEarlyStopper")
    s = EarlyStopper(patience=2, min_delta=0.01)
    ok("first value improves", s.update(10.0, 1) == "improved")
    ok("a real gain improves", s.update(9.0, 2) == "improved")
    ok("noise is not improvement", s.update(8.995, 3) == "waiting",
       "within min_delta")
    ok("second miss stops", s.update(9.2, 4) == "stop")
    ok("remembers the best", s.best == 9.0 and s.best_step == 2,
       f"{s.best} at {s.best_step}")
    s2 = EarlyStopper(patience=2, min_delta=0.0)
    s2.update(10.0, 1)
    ok("min_delta=0 accepts any decrease", s2.update(9.999, 2) == "improved")

    print("\nweight_layout()")
    ok("Conv1D [in,out]", weight_layout("Conv1D", (768, 2304)) == (768, 2304, 0),
       str(weight_layout("Conv1D", (768, 2304))))
    ok("Linear [out,in]", weight_layout("Linear", (2304, 768)) == (768, 2304, 1),
       str(weight_layout("Linear", (2304, 768))))
    ok("both agree on fan_in for the same layer",
       weight_layout("Conv1D", (768, 2304))[0] == weight_layout("Linear", (2304, 768))[0])
    ok("square weights are not ambiguous",
       weight_layout("Conv1D", (768, 768))[2] != weight_layout("Linear", (768, 768))[2])
    try:
        weight_layout("SomethingElse", (4, 4)); ok("unknown class raises", False)
    except ValueError:
        ok("unknown class raises", True)

    print("\nreporting")
    ok("effective batch", effective_batch(4, 8) == 32)
    ok("trainable summary", "0.50%" in trainable_summary(1_000_000, 5_000),
       trainable_summary(1_000_000, 5_000))

    print("\n" + ("FINETUNE: ALL PASS" if not fails else f"{len(fails)} FAILURES"))
    return 1 if fails else 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="gpt2")
    p.add_argument("--dataset", default="Salesforce/wikitext")
    p.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    p.add_argument("--method", choices=["full", "lora", "head"], default="lora")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--lora-target", default="attn.c_attn")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--schedule", choices=["cosine", "linear", "constant"], default="cosine")
    p.add_argument("--warmup-frac", type=float, default=0.06)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-batches", type=int, default=20)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--min-delta", type=float, default=0.01)
    p.add_argument("--subset", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    p.add_argument("--report")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    if args.selftest:
        return selftest()
    if args.plan:
        print(f"method          {args.method}")
        if args.method == "lora":
            print(f"lora            rank {args.rank}, alpha {args.alpha}, "
                  f"target {args.lora_target}")
        print(f"lr              {args.lr:.2e} · {args.schedule} · "
              f"{args.warmup_frac:.0%} warmup")
        print(f"batch           {args.batch_size} x {args.accum} accum = "
              f"{effective_batch(args.batch_size, args.accum)} effective")
        print(f"budget          {args.max_steps} steps / {args.epochs} epochs max")
        print(f"validation      {args.val_frac:.0%} held out, every {args.eval_every} steps")
        print(f"early stop      patience {args.patience}, min_delta {args.min_delta}")
        print(f"lr at step 0    {lr_at(0, args.max_steps, args.lr, args.warmup_frac, args.schedule):.3e}")
        print(f"lr at peak      {lr_at(int(args.max_steps*args.warmup_frac), args.max_steps, args.lr, args.warmup_frac, args.schedule):.3e}")
        print(f"lr at end       {lr_at(args.max_steps-1, args.max_steps, args.lr, args.warmup_frac, args.schedule):.3e}")
        return 0
    return run(args)


if __name__ == "__main__":
    sys.exit(main())

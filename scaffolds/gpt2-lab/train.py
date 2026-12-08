#!/usr/bin/env python3
"""
GPT-2 124M on wikitext-2. One 12GB card. No Trainer abstraction on purpose.

Two faults ship enabled by default. You are meant to reproduce them, see them
in the evidence, then turn them off:

    --fault-pipeline   num_workers=0, pin_memory=False, blocking transfer
    --fault-precision  fp16 autocast with no GradScaler

Typical sequence (gates 4 through 9):

    python train.py --steps 100 --profile          # both faults, watch it starve and NaN
    python train.py --steps 100 --fix-all          # fixed, should hit the targets
    python train.py --steps 100 --fix-all --save ckpt
    python train.py --resume ckpt --steps 110 --fix-all --log resumed.jsonl

Every run appends one JSON object per step to --log, which is what
check_resume.py reads to prove the resume was faithful.
"""

import argparse
import json
import os
import random
import signal
import sys
import time

# Set before torch initialises CUDA or use_deterministic_algorithms will refuse.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

STOP = False


def load_deps():
    """Import torch and numpy only once the arguments parse, so --help works on
    the host without them. Running this outside the container is a common first
    move, and an ImportError traceback is a bad way to learn that."""
    global np, torch, DataLoader
    try:
        import numpy as np
        import torch
        from torch.utils.data import DataLoader
    except ImportError as exc:
        sys.exit(
            f"{exc}\n\n"
            "This runs inside the training container:\n"
            "  docker run --gpus all -it --ipc=host -v $(pwd):/workspace -w /workspace \\\n"
            "    pytorch/pytorch:2.13.0-cuda13.0-cudnn9-devel bash")


def _on_term(signum, frame):
    """Flag only. Saving inside a handler corrupts checkpoints mid-write."""
    global STOP
    STOP = True
    print("\n[signal] SIGTERM received, will checkpoint at the next step boundary", flush=True)


signal.signal(signal.SIGTERM, _on_term)


def pin_seeds(seed, strict=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if strict:
        # warn_only: some backward kernels have no deterministic implementation,
        # and raising there kills the run instead of teaching anything. A warning
        # names the op, and that op is the reason a tolerance has to widen.
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def build_data(tok, args):
    from datasets import load_dataset
    try:                                # keep the log readable
        import datasets
        datasets.disable_progress_bars()
    except Exception:                   # noqa: BLE001
        pass

    # Namespaced id. A bare "wikitext" still resolves the repo, but newer
    # huggingface_hub rejects it when constructing the hf:// URI:
    #   HfUriError: Repository id must be 'namespace/name', got 'wikitext'
    ds = load_dataset(args.dataset, args.dataset_config, split="train")
    ds = ds.filter(lambda r: len(r["text"].strip()) > 0)
    if args.subset:
        ds = ds.select(range(min(args.subset, len(ds))))

    def encode(batch):
        return tok(batch["text"], truncation=True, max_length=args.seq_len,
                   padding="max_length")

    if args.fault_pipeline:
        # Fault: tokenise lazily on the training thread, one row at a time.
        class Lazy(torch.utils.data.Dataset):
            def __len__(self):
                return len(ds)

            def __getitem__(self, i):
                enc = tok(ds[i]["text"], truncation=True, max_length=args.seq_len,
                          padding="max_length", return_tensors="pt")
                ids = enc["input_ids"][0]
                return {"input_ids": ids, "attention_mask": enc["attention_mask"][0],
                        "labels": ids.clone()}

        data = Lazy()
    else:
        # Fixed: tokenise once, in parallel, cached to disk.
        data = ds.map(encode, batched=True, num_proc=4, remove_columns=ds.column_names)
        data = data.map(lambda b: {"labels": b["input_ids"]}, batched=True)
        data.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

    loader = DataLoader(
        data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0 if args.fault_pipeline else args.workers,
        pin_memory=not args.fault_pipeline,
        persistent_workers=(not args.fault_pipeline) and args.workers > 0,
        prefetch_factor=None if args.fault_pipeline or args.workers == 0 else 4,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    return loader


def batches(loader, skip=0):
    """Yield batches forever, skipping the first `skip` on the way in.

    Without the skip, a resumed run starts at batch 0 while its step counter
    starts at 100 - so step 100 sees the data that step 0 saw, and the loss
    curve cannot possibly match an uninterrupted run. A real harness carries a
    resumable sampler; fast-forwarding is the honest small version of that, and
    it costs one pass over the batches you already trained on.
    """
    while True:
        it = iter(loader)
        consumed = 0
        while consumed < skip:
            if next(it, None) is None:
                break                       # skip runs past this epoch; carry it
            consumed += 1
        skip -= consumed
        empty = True
        for b in it:
            empty = False
            yield b
        # An epoch that yields nothing is only wrong if we were not skipping
        # through it. Skipping exactly one epoch is legitimate and must not raise.
        if empty and consumed == 0:
            raise RuntimeError("data loader yielded nothing; is the dataset empty?")


def save_ckpt(stem, model, opt, scaler, step, args):
    """safetensors takes tensors. Everything else takes torch.save.

    param_groups and integer step counts are not tensors, so they cannot go
    into safetensors no matter how the briefing phrases it.
    """
    from safetensors.torch import save_file

    # GPT-2 ties lm_head to wte, and safetensors refuses tensors that share
    # storage. Cloning breaks the aliasing; loading re-ties them.
    flat = {k: v.detach().cpu().clone().contiguous()
            for k, v in model.state_dict().items()}
    save_file(flat, stem + ".safetensors")
    torch.save({
        "opt": opt.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "args": vars(args),
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
        "np_rng": np.random.get_state(),
        "py_rng": random.getstate(),
    }, stem + ".meta.pt")
    print(f"[ckpt] wrote {stem}.safetensors + {stem}.meta.pt at step {step}", flush=True)


def load_ckpt(stem, model, opt, scaler):
    from safetensors.torch import load_file

    # strict=False: the tied lm_head weight is absent once sharing is broken,
    # and load_state_dict re-ties it from wte.
    missing, unexpected = model.load_state_dict(load_file(stem + ".safetensors"),
                                                strict=False)
    if unexpected:
        raise RuntimeError(f"checkpoint has unexpected keys: {unexpected[:5]}")
    meta = torch.load(stem + ".meta.pt", map_location="cpu", weights_only=False)
    opt.load_state_dict(meta["opt"])
    scaler.load_state_dict(meta["scaler"])
    torch.set_rng_state(meta["rng"])
    torch.cuda.set_rng_state_all(meta["cuda_rng"])
    np.random.set_state(meta["np_rng"])
    random.setstate(meta["py_rng"])
    print(f"[ckpt] resumed from {stem} at step {meta['step']}", flush=True)
    return meta["step"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--subset", type=int, default=4000)
    p.add_argument("--dataset", default="Salesforce/wikitext",
                   help="Hub id. Must be namespace/name; bare canonical ids are rejected.")
    p.add_argument("--dataset-config", default="wikitext-2-raw-v1")
    p.add_argument("--fault-pipeline", action="store_true", default=True)
    p.add_argument("--fault-precision", action="store_true", default=True)
    p.add_argument("--fix-pipeline", dest="fault_pipeline", action="store_false")
    p.add_argument("--fix-precision", dest="fault_precision", action="store_false")
    p.add_argument("--fix-all", action="store_true")
    p.add_argument("--dtype", choices=["fp16", "bf16"], default=None,
                   help="default: fp16 while the precision fault is on, bf16 once it is off")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--strict-determinism", action="store_true")
    p.add_argument("--save")
    p.add_argument("--resume")
    p.add_argument("--log", default="run.jsonl")
    p.add_argument("--append", action="store_true",
                   help="add to the log instead of starting it fresh")
    p.add_argument("--plan", action="store_true",
                   help="resolve the configuration, print it, and exit without training")
    p.add_argument("--preempt-at", type=int, default=0,
                   help="raise SIGTERM to yourself at this step, to test spot resilience")
    args = p.parse_args()

    if args.fix_all:
        args.fault_pipeline = False
        args.fault_precision = False
    if args.dtype is None:
        args.dtype = "fp16" if args.fault_precision else "bf16"
    args.scaler_on = args.dtype == "fp16" and not args.fault_precision

    if args.plan:
        print(f"pipeline_fault  {args.fault_pipeline}")
        print(f"precision_fault {args.fault_precision}")
        print(f"dtype           {args.dtype}")
        print(f"scaler          {'on' if args.scaler_on else 'off'}")
        print(f"workers         {0 if args.fault_pipeline else args.workers}")
        print(f"pin_memory      {not args.fault_pipeline}")
        print(f"dataset         {args.dataset} / {args.dataset_config}")
        print(f"log             {args.log} "
              f"({'append' if (args.append or args.resume) else 'fresh'})")
        print(f"expect          " + (
            "NaN loss within ~dozens of steps (fp16, no scaler)"
            if args.dtype == "fp16" and not args.scaler_on
            else "stable decreasing loss"))
        return 0

    load_deps()

    if not torch.cuda.is_available():
        sys.exit("No CUDA device. Check gate 1 (driver) and gate 2 (container) first.")

    dev = "cuda"
    torch.cuda.reset_peak_memory_stats()
    pin_seeds(args.seed, strict=args.strict_determinism)

    from transformers import AutoTokenizer, AutoModelForCausalLM

    print(f"[env] torch {torch.__version__} · cuda {torch.version.cuda} · "
          f"{torch.cuda.get_device_name(0)}", flush=True)
    print(f"[cfg] pipeline_fault={args.fault_pipeline} precision_fault={args.fault_precision} "
          f"dtype={args.dtype} scaler={'on' if args.scaler_on else 'off'} "
          f"bs={args.batch_size} seq={args.seq_len}", flush=True)

    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("gpt2").to(dev)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    amp_dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler(dev, enabled=args.scaler_on)

    start_step = 0
    if args.resume:
        start_step = load_ckpt(args.resume, model, opt, scaler)

    loader = build_data(tok, args)

    prof = None
    if args.profile:
        from torch.profiler import (ProfilerActivity, profile, schedule,
                                    tensorboard_trace_handler)
        prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(wait=5, warmup=3, active=5, repeat=1),
            on_trace_ready=tensorboard_trace_handler("./runs/trace"),
            record_shapes=True, profile_memory=True, with_stack=True,
        )
        prof.start()
        print("[prof] tracing — read it with: tensorboard --logdir ./runs", flush=True)

    # Truncate by default. Appending silently mixes two runs into one file, and
    # a later comparison then reads a curve that never happened.
    mode = "a" if (args.append or args.resume) else "w"
    logf = open(args.log, mode, buffering=1)
    print(f"[log] {args.log} ({'appending' if mode == 'a' else 'fresh'})", flush=True)

    skip = 0
    if start_step:
        per_epoch = max(1, len(loader))
        skip = start_step % per_epoch
        print(f"[resume] realigning data order: skipping {skip} of {per_epoch} "
              f"batches so step {start_step} sees the batch it would have seen",
              flush=True)
    stream = batches(loader, skip)
    step = start_step
    t_start = None
    warmup = 10

    while step < args.steps:
        for batch in stream:
            if step >= args.steps:
                break

            if STOP or (args.preempt_at and step == args.preempt_at):
                if args.preempt_at and step == args.preempt_at:
                    print(f"[test] simulating preemption at step {step}", flush=True)
                if args.save:
                    save_ckpt(args.save, model, opt, scaler, step, args)
                else:
                    # Exiting cleanly with nothing written looks like success and
                    # is the opposite. The whole point of the drill is the file.
                    print("[error] preempted with no --save: nothing was written, "
                          "so there is nothing to resume from. Re-run with --save.",
                          flush=True)
                    logf.close()
                    sys.exit(2)
                logf.close()
                sys.exit(0)                       # zero: expected, not a failure

            if step == warmup:
                torch.cuda.synchronize()
                t_start = time.perf_counter()     # measure steady state only

            batch = {k: v.to(dev, non_blocking=not args.fault_pipeline)
                     for k, v in batch.items()}

            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev, dtype=amp_dtype):
                loss = model(**batch).loss

            if args.fault_precision:
                # Fault: fp16 gradients underflow and nothing raises.
                loss.backward()
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"))
                opt.step()
            else:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)              # before clipping, not after
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

            lv = loss.item()
            rec = {"step": step, "loss": lv, "grad_norm": float(gnorm)}
            logf.write(json.dumps(rec) + "\n")

            if step % 10 == 0 or not np.isfinite(lv):
                util = torch.cuda.max_memory_allocated() / 2 ** 30
                print(f"step {step:4d}  loss {lv:8.4f}  grad_norm {float(gnorm):9.3e}  "
                      f"peak {util:.2f} GiB", flush=True)
            if not np.isfinite(lv):
                print("  ^ non-finite loss. Under fp16 with no scaler this is underflow, "
                      "not divergence — rerun with --dtype bf16 to confirm.", flush=True)

            if prof:
                prof.step()
            step += 1

    if prof:
        prof.stop()

    if t_start is not None:
        torch.cuda.synchronize()
        dt = time.perf_counter() - t_start
        n = step - warmup
        print(f"\n[result] {n} steps in {dt:.2f}s  ·  {n / dt:.2f} it/s  ·  "
              f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        print(f"[result] 100-batch projection: {100 * dt / n:.1f}s "
              f"(target is under 15s)", flush=True)

    if args.save:
        save_ckpt(args.save, model, opt, scaler, step, args)
    logf.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Fragmentation and leaks both present as "OOM with free memory on the dashboard".
The fixes are unrelated, so guessing wrong costs you the night. This reproduces
each one separately so you can learn the signature before you meet it at 3am.

    python reproduce.py --mode leak            # monotonic growth
    python reproduce.py --mode fragmentation   # stable total, shrinking free block
    python reproduce.py --mode fragmentation --fix

Read the difference in the numbers rather than guessing:

    a leak          allocated rises without bound, reserved tracks it
    fragmentation   allocated is flat, reserved climbs away from it

That gap between reserved and allocated is the tell, and it is visible in
torch.cuda.memory_summary() in about a minute.
"""

import argparse
import os
import pickle
import sys


def load_deps():
    """Deferred so --help works outside the container."""
    global torch
    try:
        import torch
    except ImportError as exc:
        sys.exit(f"{exc}\n\nRun this inside the training container.")


def report(tag, step):
    alloc = torch.cuda.memory_allocated() / 2 ** 30
    reserved = torch.cuda.memory_reserved() / 2 ** 30
    gap = reserved - alloc
    print(f"  step {step:4d}  allocated {alloc:6.2f} GiB   reserved {reserved:6.2f} GiB   "
          f"gap {gap:6.2f} GiB  [{tag}]", flush=True)
    return alloc, reserved


def leak(steps):
    """The classic: a tensor kept alive because it was never detached from the graph."""
    print("Reproducing a LEAK — accumulating loss without .detach()\n")
    held = []
    model = torch.nn.Linear(4096, 4096).cuda()
    for step in range(steps):
        x = torch.randn(256, 4096, device="cuda")
        loss = model(x).square().mean()
        loss.backward()
        held.append(loss)                  # bug: keeps the whole graph alive
        if step % 20 == 0:
            report("leak", step)
    print("\nSignature: allocated climbs steadily and never comes back down.")
    print("Fix: held.append(loss.detach()) — or better, loss.item().")


def fragmentation(steps, fix):
    """Variable-length inputs produce an ever-changing pattern of block sizes.
    This is why a job runs clean for six weeks and then does not: the data changed."""
    mode = "expandable_segments:True" if fix else os.environ.get("PYTORCH_ALLOC_CONF", "default")
    print(f"Reproducing FRAGMENTATION — variable shapes, allocator config: {mode}\n")
    if fix:
        print("Note: PYTORCH_ALLOC_CONF must be set before the process starts to take")
        print("effect. Use the --fix run entry, which sets it in the environment.\n")

    g = torch.Generator().manual_seed(0)
    keep = []
    for step in range(steps):
        n = int(torch.randint(64, 2048, (1,), generator=g).item())   # ragged on purpose
        keep.append(torch.empty(n, 4096, device="cuda"))
        if len(keep) > 12:
            del keep[torch.randint(0, len(keep), (1,), generator=g).item()]
        if step % 20 == 0:
            report("frag", step)
    print("\nSignature: allocated stays roughly flat while reserved drifts upward.")
    print("The free memory exists — just not as one contiguous block.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["leak", "fragmentation"], default="fragmentation")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--fix", action="store_true")
    p.add_argument("--snapshot", default="oom.pickle")
    args = p.parse_args()
    load_deps()

    if not torch.cuda.is_available():
        sys.exit("No CUDA device. This one genuinely needs the GPU.")

    torch.cuda.memory._record_memory_history(max_entries=100_000)
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"PYTORCH_ALLOC_CONF={os.environ.get('PYTORCH_ALLOC_CONF', '(unset)')}\n")

    try:
        if args.mode == "leak":
            leak(args.steps)
        else:
            fragmentation(args.steps, args.fix)
    except torch.cuda.OutOfMemoryError:
        print("\nOOM reached — capturing evidence rather than just the traceback.\n")
        with open(args.snapshot, "wb") as fh:
            pickle.dump(torch.cuda.memory._snapshot(), fh)
        print(torch.cuda.memory_summary())
        print(f"\nSnapshot written to {args.snapshot}.")
        print("Load it at https://docs.pytorch.org/memory_viz to see the block layout.")
        print("Rising floor on a sawtooth is a leak. Flat total with a shrinking largest")
        print("free block is fragmentation.")
        return 0                      # reaching OOM is the goal here, not a failure

    alloc, reserved = report("final", args.steps)
    print(f"\nNo OOM in {args.steps} steps. reserved-allocated gap: {reserved - alloc:.2f} GiB")
    print("Raise --steps until it fails, or lower it if your card is smaller.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

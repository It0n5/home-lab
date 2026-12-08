#!/usr/bin/env python3
"""
Sweep hyperparameters, and be honest about what the results support.

    python3 sweep.py --plan                       # show the grid, run nothing
    python3 sweep.py --selftest
    python3 sweep.py --grid lr=1e-4,2e-4,5e-4 rank=4,8,16
    python3 sweep.py --report-dir reports/        # summarise finished runs

Stdlib only. It shells out to finetune.py and reads the JSON reports back.

THE PART PEOPLE SKIP

A sweep produces a ranked table, and the top row is almost never significantly
better than the second. Run the same configuration twice with different seeds
and the validation number moves; if that movement is larger than the gap between
your top two configs, the ranking is noise wearing a decimal point.

So this reports a **seed-noise floor** before it reports a winner, and refuses to
call anything a winner when the gap sits inside that floor. Same discipline as
the harness gate: measure the noise, then decide whether the difference clears it.

The second habit: rank on the metric you care about, but always show the cost
beside it. A configuration that wins by 0.4% perplexity and costs three times
the VRAM is usually not the one to ship, and a table that hides the cost column
makes that decision invisible.
"""

import argparse
import itertools
import json
import os
import statistics
import subprocess
import sys


# ── pure logic ─────────────────────────────────────────────────
def parse_grid(pairs):
    """['lr=1e-4,2e-4', 'rank=4,8'] -> {'lr': ['1e-4','2e-4'], 'rank': ['4','8']}"""
    grid = {}
    for p in pairs:
        if "=" not in p:
            raise ValueError(f"expected name=v1,v2 but got {p!r}")
        name, vals = p.split("=", 1)
        name = name.strip()
        items = [v.strip() for v in vals.split(",") if v.strip()]
        if not name or not items:
            raise ValueError(f"empty name or values in {p!r}")
        grid[name] = items
    return grid


def expand(grid):
    """Cartesian product, in a stable order so run N means the same thing twice."""
    if not grid:
        return []
    keys = sorted(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def noise_floor(values):
    """Spread of repeated runs of one configuration. The resolution limit."""
    if len(values) < 2:
        return None
    return max(values) - min(values)


def rank(results, metric="ppl_after", lower_is_better=True):
    return sorted(results, key=lambda r: r.get(metric, float("inf")),
                  reverse=not lower_is_better)


def verdict(ranked, floor, metric="ppl_after"):
    """Is the winner actually a winner?"""
    if len(ranked) < 2:
        return "single", 0.0
    gap = abs(ranked[0][metric] - ranked[1][metric])
    if floor is None:
        return "unmeasured", gap
    return ("real" if gap > floor else "noise"), gap


def label(cfg):
    return " ".join(f"{k}={v}" for k, v in sorted(cfg.items()))


# ── driver ─────────────────────────────────────────────────────
def run_one(cfg, args, tag):
    out = os.path.join(args.report_dir, f"{tag}.json")
    cmd = [sys.executable, args.script, "--report", out]
    for k, v in cfg.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    cmd += args.extra
    print(f"\n$ {' '.join(cmd)}", flush=True)
    rc = subprocess.call(cmd)
    if rc != 0 or not os.path.exists(out):
        print(f"  run failed (exit {rc}); skipping it in the table", flush=True)
        return None
    with open(out, encoding="utf-8") as fh:
        r = json.load(fh)
    r["_cfg"] = cfg
    return r


def summarise(results, floor, args):
    if not results:
        print("No completed runs to summarise.")
        return 1
    ranked = rank(results, args.metric)
    print(f"\n{'configuration':<34}{'val ppl':>10}{'delta':>9}{'VRAM':>9}"
          f"{'time':>8}{'trainable':>12}")
    for r in ranked:
        cfg = r.get("_cfg", {})
        print(f"{label(cfg)[:33]:<34}{r.get('ppl_after', float('nan')):>10.3f}"
              f"{r.get('delta_pct', 0):>8.1f}%{r.get('peak_gib', 0):>8.2f}G"
              f"{r.get('seconds', 0):>7.0f}s{r.get('trainable', 0):>12,}")

    if floor is not None:
        print(f"\nseed-noise floor: {floor:.3f} perplexity "
              f"(spread across {args.repeats} runs of one configuration)")
    v, gap = verdict(ranked, floor, args.metric)
    print()
    if v == "single":
        print("One configuration. Nothing to compare it against.")
    elif v == "unmeasured":
        print(f"Top two differ by {gap:.3f}, and the noise floor was not measured.")
        print("Add --repeats 3 before trusting the ranking.")
    elif v == "noise":
        print(f"NOT A WINNER. Top two differ by {gap:.3f}, inside the {floor:.3f}")
        print("noise floor. This ranking would reshuffle on another seed. Pick on")
        print("cost instead - the cheapest of the top group is the honest choice.")
    else:
        best = ranked[0]
        print(f"WINNER: {label(best.get('_cfg', {}))}")
        print(f"  ahead by {gap:.3f}, outside the {floor:.3f} noise floor.")
        cheap = min(ranked[:3], key=lambda r: r.get("peak_gib", 9e9))
        if cheap is not best:
            print(f"  note: {label(cheap.get('_cfg', {}))} uses "
                  f"{best.get('peak_gib',0) - cheap.get('peak_gib',0):.2f} GiB less"
                  f" for {abs(cheap.get(args.metric,0) - best.get(args.metric,0)):.3f}"
                  f" more perplexity. Often the better trade.")
    return 0


def selftest():
    fails = []

    def ok(label_, cond, extra=""):
        print(f"  {'ok  ' if cond else 'FAIL'} {label_:<44}{extra}")
        if not cond:
            fails.append(label_)

    print("parse_grid()")
    g = parse_grid(["lr=1e-4,2e-4", "rank=4,8,16"])
    ok("parses", g == {"lr": ["1e-4", "2e-4"], "rank": ["4", "8", "16"]}, str(g))
    ok("tolerates spaces", parse_grid(["lr = 1e-4 , 2e-4 "])["lr"] == ["1e-4", "2e-4"])
    for bad in ("lr", "=1,2", "lr="):
        try:
            parse_grid([bad]); ok(f"rejects {bad!r}", False)
        except ValueError:
            ok(f"rejects {bad!r}", True)

    print("\nexpand()")
    combos = expand({"lr": ["a", "b"], "rank": ["1", "2"]})
    ok("cartesian product", len(combos) == 4, f"{len(combos)} combos")
    ok("stable order", expand({"lr": ["a", "b"]}) == expand({"lr": ["a", "b"]}))
    ok("empty grid is empty", expand({}) == [])

    print("\nnoise_floor()")
    ok("needs repeats", noise_floor([1.0]) is None)
    ok("spread", abs(noise_floor([10.0, 10.4, 10.1]) - 0.4) < 1e-9)

    print("\nverdict()")
    res = [{"ppl_after": 10.0}, {"ppl_after": 10.05}]
    v, gap = verdict(res, floor=0.4)
    ok("gap inside the floor is noise", v == "noise", f"gap {gap:.2f} vs floor 0.4")
    v, gap = verdict([{"ppl_after": 10.0}, {"ppl_after": 12.0}], floor=0.4)
    ok("a big gap is real", v == "real", f"gap {gap:.2f}")
    ok("no floor means unmeasured", verdict(res, None)[0] == "unmeasured")
    ok("one result cannot rank", verdict([{"ppl_after": 1.0}], 0.1)[0] == "single")

    print("\npassthrough parsing")
    import shlex as _sh
    ok("dashed flags survive as one string",
       _sh.split("--max-steps 100 --seed 3") == ["--max-steps", "100", "--seed", "3"])
    ok("quoted values stay together",
       _sh.split('--grid "lr=1e-4, 2e-4"') == ["--grid", "lr=1e-4, 2e-4"])

    print("\nrank()")
    r = rank([{"ppl_after": 12.0}, {"ppl_after": 9.0}, {"ppl_after": 11.0}])
    ok("lower perplexity first", [x["ppl_after"] for x in r] == [9.0, 11.0, 12.0])

    print("\n" + ("SWEEP: ALL PASS" if not fails else f"{len(fails)} FAILURES"))
    return 1 if fails else 0


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", nargs="*", default=["lr=1e-4,2e-4,5e-4", "rank=4,16"],
                   help="name=v1,v2 pairs, passed through to finetune.py")
    p.add_argument("--script", default="finetune-lab/finetune.py")
    p.add_argument("--report-dir", default="finetune-lab/reports")
    p.add_argument("--metric", default="ppl_after")
    p.add_argument("--repeats", type=int, default=0,
                   help="repeat the first configuration N times to measure seed noise")
    # One string, split here. argparse's nargs="*" refuses values that start
    # with "-", so --passthrough --max-steps 100 is rejected outright.
    p.add_argument("--passthrough", default="--max-steps 150",
                   help='extra flags for the training script, as ONE quoted string')
    p.add_argument("--summarise-only", action="store_true")
    p.add_argument("--plan", action="store_true")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()

    if args.selftest:
        return selftest()

    import shlex
    args.extra = shlex.split(args.passthrough) if isinstance(args.passthrough, str) \
        else list(args.passthrough)
    grid = parse_grid(args.grid)
    combos = expand(grid)

    if args.plan:
        print(f"{len(combos)} configurations"
              + (f" + {args.repeats} repeats for the noise floor" if args.repeats else ""))
        for i, c in enumerate(combos):
            print(f"  {i:>2}  {label(c)}")
        if not args.repeats:
            print("\nNo --repeats. The ranking will be unmeasured: you will not know")
            print("whether the top row beat the second or just got a luckier seed.")
        return 0

    os.makedirs(args.report_dir, exist_ok=True)
    results, floor = [], None

    if not args.summarise_only:
        for i, cfg in enumerate(combos):
            r = run_one(cfg, args, f"run{i:02d}")
            if r:
                results.append(r)
        if args.repeats > 1 and combos:
            print(f"\n--- measuring the noise floor: {args.repeats} runs of "
                  f"{label(combos[0])} ---")
            vals = []
            for k in range(args.repeats):
                r = run_one(dict(combos[0], seed=k), args, f"noise{k:02d}")
                if r:
                    vals.append(r[args.metric])
            floor = noise_floor(vals)
    else:
        for f in sorted(os.listdir(args.report_dir)):
            if not f.endswith(".json"):
                continue
            with open(os.path.join(args.report_dir, f), encoding="utf-8") as fh:
                r = json.load(fh)
            r.setdefault("_cfg", {"run": f[:-5]})
            if not f.startswith("noise"):        # noise runs measure spread, not quality
                results.append(r)
        noise_vals = []
        for f in sorted(os.listdir(args.report_dir)):
            if f.startswith("noise") and f.endswith(".json"):
                with open(os.path.join(args.report_dir, f), encoding="utf-8") as fh:
                    noise_vals.append(json.load(fh)[args.metric])
        floor = noise_floor(noise_vals)

    return summarise(results, floor, args)


if __name__ == "__main__":
    sys.exit(main())

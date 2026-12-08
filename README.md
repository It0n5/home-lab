# Home lab control plane

A local dashboard, and the exercises behind it, for learning ML platform
("harness") engineering on one machine with one GPU. It checks whether the box
is ready (driver, Docker, GPU visible inside a container), walks through setup
one step at a time, and then gives you things to break and fix: a GPT-2
training run with two planted faults, a regression gate, an out-of-memory
postmortem, a LoRA fine-tune, a harness A/B gate, and neuron-level editing.

Every command the page can run is declared in `lab.config.json` or a scaffold
manifest; the page sends an id, never a command. There are two interchangeable
backends, Python and Node, both standard library only.

![The Console tab after the first probe run, showing the next step to take](docs/screenshot.png)

The Console tab on a machine with no GPU: the probes have run and the guide has
moved on to the first thing that needs fixing. More: [scenarios](docs/scenarios.png),
[lessons](docs/lessons.png).

The lab is written for Ubuntu 24.04 with an NVIDIA card of about 12GB (the
reference machine has an RTX 4070). The dashboard itself runs anywhere Python
3.9 does.

## Start it

Pick whichever of these looks easiest. They all do the same thing.

| | |
|---|---|
| **Windows** | double-click **`start.cmd`** |
| **Linux / macOS** | `sh start.sh` |
| **anywhere** | `python3 launcher` |

That is the whole startup. It copies the dashboard, server, config and
scaffolds into `homelab-data/`, finds a free port, starts the server and opens
your browser.

No `chmod` needed, no install, no `pip`, no virtualenv — just Python 3.9 or
newer, which Linux and macOS already have and Windows offers in one click. If
Python is missing, the start scripts say so and tell you how to get it rather
than failing with something cryptic.

Arguments pass straight through, so `sh start.sh --port 8080` works the same as
`python3 launcher --port 8080`.

```
--port 8080           prefer a port; steps to the next free one if taken
--runtime node        use the Node backend instead of Python
--no-browser          do not open a browser
--reinstall           repair the unpacked files, keep your workspace
--selftest            run the contract tests against both servers, then exit
--version
```

### If it says it cannot find a port

On Windows this is usually **not** ports being busy. Hyper-V, WSL2 and Docker
Desktop reserve contiguous blocks of ports, and every bind inside one is refused
with a permission error. See the reserved ranges with:

```
netsh interface ipv4 show excludedportrange protocol=tcp
```

Then start on a port outside them, e.g. `start.cmd --port 39500`. The launcher
already spreads its search across widely separated ports and falls back to an
OS-assigned one, so this should be rare — but the `netsh` output tells you
exactly which ranges to avoid.

Stop it with Ctrl-C. Everything it unpacks lives in `homelab-data/`; delete that
directory and the next start rebuilds it. Your `workspace/` inside it —
checkpoints, run logs, edits — survives upgrades and `--reinstall`.

If the file sits somewhere unwritable, like Program Files, it falls back to
`%LOCALAPPDATA%` or your home directory instead of failing.

## One file to carry to another machine

```bash
python3 build.py          # writes dist/labctl.pyz
```

`labctl.pyz` is a Python zipapp holding the launcher and everything it unpacks.
Copy that one file anywhere and run `python3 labctl.pyz`; it behaves exactly
like a checkout. If a `labctl.pyz` sits beside `start.sh` or `start.cmd`, they
use it. There is no native `.exe` build: the zipapp needs Python 3.9 or newer
on the machine it runs on.

## Windows notes

The lab itself targets Ubuntu 24.04 with Docker and the NVIDIA container
toolkit. On Windows the real path is WSL2, and Docker Desktop with the WSL2
backend passes the GPU through.

The dashboard runs natively on Windows either way. Checks that cannot work there
report **not applicable** rather than a misleading failure, and Windows
equivalents are used where they exist. Two host checks are Linux and WSL2 only:
the disk probe (a PowerShell version runs instead) and `nvidia-ctk`. Everything
that runs inside the training image works the same on both hosts, because that
image is Linux regardless.

## Do this next

The Console tab opens on a box called **Do this next**. It shows exactly one
action, worked out from what has actually happened — probe results, what is
installed, which gates you have ticked — rather than from anything you have to
remember. Press the button. When it finishes, the box moves on.

Nine steps, honest times, and only two of them happen in a terminal:

```
1  Run all probes                    30 sec
2  Update the NVIDIA driver          45 min    terminal
3  Install Docker + NVIDIA toolkit   40 min    terminal
4  Pull the base image               10 min    9GB
5  Build the training image           2 min
6  Download model and dataset         5 min    600MB
7  Harness exercises                 20 min    no GPU needed
8  Reproduce the two planted faults   1 hr
9  Fix them and hit the targets       2 hr
```

Each step carries a **Stuck?** button with the specific thing to try, and
**All steps** if you want the whole list. When a step is a long download, the
box offers the no-GPU exercises to do in parallel — a ten-minute wait is exactly
when attention goes elsewhere.

Stopping mid-way costs nothing. The box recomputes from scratch every time, so
there is no "where was I". `QUICKSTART.md` is the same thing on one page for
when the browser is closed.

## What it does

**Probes** — rendered from the server's registry rather than duplicated in the
page, so the list you see is exactly what the backend will run. Thirteen of them, Driver version compared against the
CUDA 13 floor, Docker daemon reachable, container able to see the GPU, torch
reporting `cuda=True`, bf16 available, `/dev/shm` raised above Docker's 64MB
default. Each returns pass, fail, or *not applicable on this OS*, with the parsed value.
A failure carries its own fix and the last lines of output. Results are kept
between sessions and stamped with their age, because a green light from
yesterday is not evidence about a machine you have rebooted since.

The first three setup gates are wired to their probe, so the Setup tab shows a
live status pill and a Run button without leaving the page. Ticking a gate stays
manual — evidence is offered, never assumed.

**Actions** — cancellable. Pull the 9GB training image, cache GPT-2 and wikitext-2, sample GPU
utilization, print a host environment report you can paste into a bug report.
Output streams into the page while it runs, and **Stop job** ends it. Cancelling
signals the whole process group, so a cancelled `docker run` takes its container
down with it instead of orphaning one. Stopping the server does the same.

**Scaffolds** — three runnable projects, copied into `workspace/` on demand:

| id | what it is | needs |
|---|---|---|
| `trainer-image` | **Build this first.** Dockerfile for the training image. | Docker |
| `gpt2-lab` | GPT-2 on wikitext-2 with both faults planted. Covers gates 4–9. | GPU |
| `regression-gate` | Nightly gate that blocks regressions. Scenario 2. | CPU only |
| `oom-postmortem` | Fragmentation and leak, reproduced separately. Scenario 6. | GPU |
| `finetune-lab` | LoRA / full / head-only, with a held-out metric. Scenario 10. | GPU (CPU works, slowly) |
| `harness-eval` | Harness A/B gate and judge audit. Scenarios 7 and 8. | **nothing** |
| `neuron-lab` | Find, edit and measure MLP neurons. Scenario 9. | CPU (gpt2) |

Every runnable entry is declared in that scaffold's `lab.scaffold.json`. Nothing
else can be launched.

## Working sequence

```
Run all checks                     → fix whatever is red, top down
Pull the base image                → ~9GB, several minutes
Install trainer-image scaffold
  Build the training image         → ~1 minute, once
  Verify the built image
  Verify the GPU through it
Download model and dataset         → ~600MB
Install gpt2-lab
  Run with both faults             → gate 4 and 5: watch it starve and go NaN
  Run faulted, with profiler       → gate 4: read the gaps in the trace
  Control: same run in bf16        → gate 5: proves the NaN was underflow
  Run fixed                        → gates 6-8: 100 batches under 15s
  Reference run (110 steps)        → gate 9: the baseline
  Run to step 100 and checkpoint
  Resume to step 110
  Verify resume is bit-exact       → exits non-zero if it diverges past 1e-6
```

**Start with `harness-eval` while the image downloads.** It is stdlib Python
only — no GPU, no Docker, no model weights — so it runs the moment the dashboard
does. It is also the scaffold closest to harness engineering as a job:

```
Demo: the token-bloat paradox      candidate gains 3 tasks, loses 2, costs 2x
Demo: a genuine improvement        real gain at equal cost
Audit a usable judge               self-consistency, anchors, position, length
Audit a judge that fails           what a compromised evaluator looks like
```

The first one is built on Ben Sghaier et al., arXiv:2607.03691, which held the
model fixed across 35 harness releases and found no statistically significant
change in SWE-bench resolve rate. The lesson it encodes: resolve rate on ~50
tasks needs a paired significance test before you call anything an improvement,
and cost per task is a lower-variance signal that almost nobody gates on —
which is exactly why cost regressions ship.

The regression gate also runs on CPU in seconds and is a reasonable second
stop.

**`neuron-lab` runs on CPU too**, on gpt2 (124M, ~500MB). Capture MLP
activations, rank neurons by contrastive difference, edit them, and measure what
else broke. Start with `Check the maths first` — it exercises the pure logic in
all three scripts with no torch and no download.

Two rules the scaffold enforces rather than suggests. Attribution without a
third, unrelated control set returns a circuit made largely of neurons that fire
for any text at all, so both a filtered and an unfiltered run are provided and
you are meant to diff them. And no edit reports a behavioural change without
held-out perplexity beside it — neurons are polysemantic, so the one driving
your target is carrying other work, and a quality regression ships very easily
as an interpretability result.

It targets repetition loops, not safety refusal circuits. The techniques are
identical; the target set is a choice.

## Why there is a Dockerfile

The base PyTorch image ships a PEP 668 "externally managed" Python, so
`pip install` inside a running container fails with
`externally-managed-environment`. `--break-system-packages` gets past that — and
then the container exits, `--rm` deletes it, and the next run starts without the
packages anyway.

So the dependencies go in a Dockerfile layer instead. Build once, present in
every container started from the tag, no per-run cost. Two image names follow
from that:

| | |
|---|---|
| `container.baseImage` | what you **pull** — `pytorch/pytorch:...` |
| `container.image` | what you **run** — `homelab/trainer:...`, built locally |

Use `{base_image}` and `{image}` in `lab.config.json` rather than writing either
out; the test suite fails the build if a literal tag reappears, and separately
if anything tries to `pip install` inside a `--rm` container again.

Need another package? Edit `workspace/trainer-image/Dockerfile` and re-run the
build. `EXTRA` is a build arg for one-offs:

```
docker build --progress=plain -t homelab/trainer:2.13.0 \
  --build-arg EXTRA="peft bitsandbytes" \
  -f trainer-image/Dockerfile trainer-image
```

### Optional checks

`TensorFlow present` is marked optional and reports **not installed** rather than
failing. The image does not ship it and only the parity-migration scenario wants
it. That is the expected state, so it gets a dim light and a note, not a red one,
and the tally counts it apart from real failures.

When you reach that scenario, add it to the **image**:

```
Control plane → Step 1 → Build with TensorFlow (scenario 4 only)
```

which is `--build-arg EXTRA=tensorflow-cpu` on the same tag. Both frameworks in
one process is precisely what the scenario needs. `tensorflow-cpu` is the
reliable choice: GPU TensorFlow wheels carry their own CUDA and will not
generally line up with a CUDA 13 PyTorch image, and output parity — the actual
deliverable — does not need TF on the GPU.

Any `remedy` text that says `pip install` must also name the Dockerfile route.
The test suite enforces it, because advice to install inside a running container
is advice that gets discarded with the container.

### Dataset ids must be namespaced

`load_dataset('wikitext', ...)` fails on current `huggingface_hub`:

```
HfUriError: Repository id must be 'namespace/name', got 'wikitext'
```

The repo still resolves — the failure is in constructing the `hf://` URI for a
bare canonical name. Use `Salesforce/wikitext`, which works on every version.
`train.py` takes `--dataset` and `--dataset-config` if you want something else,
and the test suite fails the build if a bare id reappears anywhere.

If you have a Hub token, `export HF_TOKEN=...` before starting: the container
run passes it through when it is set and omits it when it is not, which removes
the unauthenticated rate-limit warning.

### If the build fails

The build installs under a **constraints file** generated from the base image, so
pip may add packages but may not move anything already there. That is deliberate:
`transformers>=4.44` unbounded resolves to 5.x, which can pull a newer numpy than
the image's torch was compiled against, and `import torch` then fails with an ABI
error from inside a baked layer.

If pip reports it cannot satisfy a requirement under the constraints, that is the
constraint working — it stopped a silent break. Options, in order of preference:

1. Loosen only the package you need, via `--build-arg TRANSFORMERS=...`.
2. Run **What the base image already has** to see the versions being pinned to.
3. Run **Rebuild from scratch** for the full uncached log.

The build uses `--progress=plain` so failures are readable rather than collapsed
into a status line.

The build lives in the **Console tab → Control plane → Step 1 · training image**,
above Actions, because everything containerised depends on it. It is not hidden
behind a scenario.

**If a run says `pull access denied`**, the image is not built yet. The tag is
local-only, so Docker interprets a missing local tag as a registry lookup and
reports it as an auth failure. It is not one, and `docker login` will not help.
Both servers check the image before starting a container and point at Step 1
instead.

## What is proven, and what is only reasoned about

Worth knowing before you trust a number that comes out of this.

**Proven by execution.** `python3 test.py` runs, with no GPU, Docker or torch:
both servers' API and security contracts, process lifecycle (a cancelled job
and a stopped server leave nothing running), the launcher and the packed
build, the harness gate's McNemar and Wilson statistics and the judge audit
against known-good and known-bad inputs, and argument parsing for every
scaffold script. An integrity suite also checks the config, the manifests, the
scripts and the page against each other, including the rules listed under
*Bugs found by auditing* below.

**Not covered by those tests.** The pure-logic parts of the torch scripts: the
LR schedule, the train/validation split, early stopping, the sweep statistics,
the resume assertion and the loop detector. Running them needs torch.

**Reasoned about, never executed.** Everything that needs a GPU, a CUDA
container or a network: the training step itself, autocast behaviour, profiler
traces, memory fragmentation, activation capture. It was written and reviewed
carefully, and the arithmetic around it is tested, but no tensor has ever moved
through it here.

Treat an unexpected result on the first GPU run as a possible bug in the
scaffold before assuming it is your setup. One example of exactly that: the
hand-rolled LoRA originally inferred a weight's input dimension from whichever
axis was larger. That is wrong for **both** GPT-2's `Conv1D` (which stores
`[in, out]`) and `nn.Linear` (which stores `[out, in]`), and would have raised a
shape error on the first forward pass. It is now declared per module class,
tested, and the suite rejects any return to guessing.

## Code blocks say where they go

Every snippet carries a badge, because they are not all the same kind of thing
and pasting one into the wrong place gives an error that names nothing:

| badge | what to do with it |
|---|---|
| **shell** | paste into a terminal |
| **python** | save to a file, or pipe it: `python - <<'EOF'` |
| **python · fragment** | edit into your training script — **not** a command |
| **Dockerfile** | goes in `trainer-image/Dockerfile`, then rebuild |

Of 47 blocks in the dashboard, 12 are fragments. Pasting one into bash gives
`syntax error near unexpected token`, which looks like the tool is broken rather
than like the snippet being in the wrong place.

Better still: most of those fragments correspond to flags `train.py` already
has, so you do not need to edit anything. The gate steps now name the flag —
`--fault-pipeline`, `--fix-precision`, `--fix-all` — and the fragment is there to
show what the flag sets, not to be typed.

## Bugs found by auditing, and what they teach

Seven, all in code that had never executed. Each one is now a rule the suite
enforces, because the class matters more than the instance.

| | |
|---|---|
| LoRA guessed weight layout from the larger axis | wrong for **both** Conv1D and Linear; shape error on the first forward pass |
| LoRA adapters created without `device=` | landed on CPU while the base model was on CUDA; died on the first matmul, 15s into a run that looked healthy |
| `--passthrough --max-steps 100` | `nargs="*"` refuses values starting with `-`; the sweep died before running |
| a build did not clear the image-presence cache | one early "missing" answer stuck for the session |
| best perplexity reported, last weights kept | the script's own argument is honest measurement |
| `min(20.0, nan)` returns `20.0` | a diverged model read as merely bad |
| partial accumulation window carried into the next epoch | a silent oversized step where the LR is lowest |
| preemption with no `--save` exited zero | nothing written, and it looked like success |

Both LoRA bugs were in the same forty hand-written lines, and both were found
the same way: the first by re-reading the code with one question in mind (will this
really work?), the second by running it on a real GPU. That is the honest cost of writing it out
instead of importing `peft` — paid once, in exchange for code you can reason
about. The lesson on LoRA now teaches both bugs, because you will write this
kind of wrapper and both are easy to repeat.

The recurring shape is worth naming: **every one of them fails quietly and
plausibly.** None would have thrown an obvious error; each would have produced a
number you could have believed. That is the failure mode of code that has been
reviewed but not run, and it is why the proven/reasoned split above is stated
rather than glossed over.

## Lessons

A tab of nine, for someone who builds systems and has not trained a model. They
assume you know what a transformer is and do not explain it; they explain what
exists in memory at each moment, what each number means, and which failures look
like success.

Each has the same shape: **the idea** in mechanical terms, a **predict-first**
question, something to **run**, how to **read the output**, and a collapsed
**self-check**. Six of the nine need no GPU.

The one to start with is lesson 1, which comes with `dissect.py` — a memory
ledger that itemises every resident thing during a training step:

```
python3 dissect.py --budget 7B --method full --vram 12
python3 dissect.py --budget 1.5B --method lora --rank 8 --layers 24 --d-model 2048
python3 dissect.py --live                      # measure a real step
```

It answers "will this fit?" from first principles rather than by trying it, and
the number it teaches — **16 bytes per parameter resident for a full fine-tune,
against 2 for inference** — is the one worth carrying around. The same tool shows
why LoRA is a change in what is possible rather than an optimisation: 22.8 GiB
against 5.1 GiB for the same 1.5B model.

## nvidia-smi does not tell you what your code is holding

Worth stating plainly because the tool used to get this wrong in two places.

PyTorch's caching allocator takes memory from the card and **never gives it
back**. So `nvidia-smi` shows a flat pinned number that reflects the allocator's
appetite, not your tensors. Sizing a job from it will overstate what you need.

| what | ask |
|---|---|
| utilization, temperature, power | `nvidia-smi` — correct and useful |
| what my tensors actually peaked at | `torch.cuda.max_memory_allocated()` |
| what the allocator holds (= what nvidia-smi shows) | `torch.cuda.memory_reserved()` |
| fragmentation | the **gap** between those two |

The telemetry action and the reference snippet now say this where they surface
`memory.used`, and the suite fails the build if either stops saying it.

## Sequence length is quadratic, and that is usually the surprise

The memory ledger itemises activations in two parts, because they scale
differently:

- **linear** — per-token tensors each block saves: batch x seq x d_model
- **quadratic** — the attention score matrix: batch x heads x seq²

Doubling the sequence doubles the first and **quadruples** the second. At seq 512
the quadratic term is smaller than the linear one; by seq 4096 it is several
times larger. That is why one unusually long document in an otherwise ordinary
corpus is the most common cause of an out-of-memory error deep into a run — a 4x
longer example is 16x the attention memory.

`--flash` drops the term entirely, because FlashAttention and PyTorch's SDPA
compute attention in tiles and never materialise the score matrix.

```
python3 dissect.py --budget 1.5B --method lora --seq-len 4096 --heads 16 --vram 12
python3 dissect.py --budget 1.5B --method lora --seq-len 4096 --heads 16 --flash
```

The first says 35.8 GiB and does not fit. The second fits. Same model, same
method, same card.

## How much of this is actually training

Worth being straight about, because the answer changed.

`gpt2-lab/train.py` performs real gradient descent but is an **instrument**: 100
steps at a constant learning rate with no validation split, built to expose
harness faults rather than to produce a model. It always was.

`finetune-lab` is the other thing — the parts that make a fine-tune a fine-tune:

| | |
|---|---|
| held-out validation split | shuffled and seeded, so "better" means better on unseen text |
| warmup + cosine decay | constant LR is the usual reason a small fine-tune diverges |
| gradient accumulation | a usable effective batch on 12GB |
| early stopping | with a `min_delta`, so noise does not count as progress |
| before/after perplexity | the only number that means anything |
| LoRA, written out | ~40 lines, not `get_peft_model()` |
| a sweep with a noise floor | refuses to name a winner inside measured seed variance |

Three methods on one task, so the trade is visible: **head-only** is the cheap
control, **LoRA** trains ~0.5% of the parameters, **full** trains everything.
LoRA's argument is not accuracy — it is nearly-as-good for a fraction of the
memory, and the table shows VRAM and wall-clock beside perplexity so you can see
that rather than take it on faith.

Still absent: quantisation (4-bit / QLoRA) and any TensorFlow training. The TF
gap is deliberate — briefing 1's own conclusion was read-and-recognise, not
hands-on — but it is a gap.

## Windows differences that actually bite

| | |
|---|---|
| `nvidia-smi -l/-c` with `--query-gpu` | **Rejected on Windows.** Loop in PowerShell instead. |
| `nvidia-smi dmon` | Linux only. Use a `--query-gpu` loop. |
| `watch` | Does not exist. Use `while ($true) { ...; Start-Sleep 1 }`. |
| Volume paths | Use forward slashes: `C:/Users/you/lab`. The servers convert automatically. |
| DataLoader workers | `spawn`, not `fork` — each worker re-imports your module. Use fewer than on Linux. |

The GPU-sampling action ships in both forms and the dashboard shows whichever
applies to your platform.

## Security model

This process runs shell commands on behalf of a web page. That is a remote code
execution primitive if built carelessly, so four things hold:

1. **Allowlist only.** The client sends an id. The id is looked up in
   `lab.config.json` or a scaffold manifest. A command string from the client is
   never executed, concatenated, or interpolated. There is deliberately no
   endpoint that takes a command.
2. **No shell.** Every spawn passes an argv array with `shell:false`. Where a
   config entry genuinely needs a pipeline it names `sh -c` as its own `argv[0]`,
   and that string still comes from a file on disk.
3. **Loopback only.** Binds `127.0.0.1`, and validates the `Host` header on every
   request. That header check is what stops DNS rebinding from turning a page you
   happen to visit into a shell on your GPU box.
4. **Token on writes.** A random token is minted at boot and injected into the
   served HTML. Same-origin policy stops any other site from reading it.

`selftest.py` asserts all of it, including encoded and double-encoded path
traversal against both runtimes.

**Do not bind this to `0.0.0.0`.** There is no authentication beyond the token,
and the token is handed to anything that can read the page.

## Adding your own checks

Append to `checks` in `lab.config.json`. Both servers pick it up on restart, and
the dashboard renders it — the page has no list of its own to keep in sync.

Use `{image}` anywhere in `argv` rather than writing the tag out. It expands from
`container.image`, so bumping the framework version is a one-line change and the
test suite fails if a literal tag creeps back in.

```json
{
  "id": "my-check",
  "group": "host",
  "name": "Something I care about",
  "why": "Shown in the dashboard under the check name.",
  "argv": ["my-tool", "--version"],
  "verdict": { "type": "version_gte", "value": "2.0", "extract": "([0-9.]+)" },
  "remedy": "Shown only when it fails.",
  "timeout": 15000
}
```

Verdict rules: `exit_zero`, `contains`, `not_contains`, `version_gte`,
`numeric_gte`. Add `"container": true` to run it inside the training image
instead of on the host.

## Without a backend

The dashboard is still a complete static page. Open `homelab.html` directly and
you get the gates, scenarios and briefing — you just copy commands by hand
instead of clicking Run. Every backend feature is additive and hidden when the
token is absent, so nothing breaks.

## Files

```
start.sh, start.cmd   start scripts: find Python, run the launcher
launcher/             unpacks into homelab-data/, picks a port, starts a server
build.py              packs everything into dist/labctl.pyz
homelab.html          dashboard — no dependencies, works with or without a server
lab.config.json       every check and action, shared by both servers
server.py             Python runtime
server.js             Node runtime
scaffolds/            project templates, copied into workspace/ on demand
research.md           briefing 1, loaded into the Briefing tab automatically
research2.md, research3.md   briefings 2 and 3, the background for scenarios 7 to 9
QUICKSTART.md         the setup steps on one page
selftest.py           contract and security tests for either runtime
test.py, tests/       the full test suite
homelab-data/         created on first start: the unpacked copy and your workspace/
```

## About the briefings

`research.md`, `research2.md` and `research3.md` are research reports with a
review written on top of each: what in the report checked out against primary
sources, what did not, and what the lab takes from it. The reviews are dated,
and the reports beneath them are kept as they were, errors included, because
the corrections refer to them. Read the review first.

## License

MIT. See [LICENSE](LICENSE).

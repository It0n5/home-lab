# Quickstart

**You do not need to read this.** Open the dashboard, look at the box marked
**Do this next**, press the button. That box always shows exactly one thing, and
it works out which one from what has actually happened — not from anything you
have to remember.

This page is for when the browser is closed, or you want to see the whole shape.

---

## Start it

```
Windows        double-click start.cmd
Linux / macOS  sh start.sh
anywhere       python3 launcher
```

Ctrl-C stops it. Running jobs stop with it.

---

## The nine steps

Times are honest. Anything over 10 minutes is a download, not you working.

```
1  Run all probes                    30 sec    finds out what already works
2  Update the NVIDIA driver          45 min    needs 580.65.06+, needs a reboot
3  Install Docker + NVIDIA toolkit   40 min    the GPU passthrough
4  Pull the base image               10 min    9GB, once
5  Build the training image           2 min    bakes in transformers/datasets
6  Download model and dataset         5 min    600MB, once
7  Harness exercises                 20 min    no GPU needed
8  Reproduce the two planted faults   1 hr     break it on purpose
9  Fix them and hit the targets       2 hr     the actual exercise
```

Steps 2 and 3 are the only ones you do in a terminal. Everything else is a
button.

---

## If you have twenty minutes

Do **step 7**. It needs nothing — no GPU, no Docker, no downloads — and it is
the closest thing here to harness engineering as a job. It runs in seconds.

The dashboard offers it to you while steps 4 and 6 are downloading, because a
ten-minute download is exactly when attention goes elsewhere.

---

## If you have to stop mid-way

Nothing is lost. Close the tab. Come back whenever.

- Probe results are stored with the time they were taken.
- Anything older than a day gets flagged, because a green light from before a
  reboot is not evidence.
- **Do this next** recomputes from scratch every time you open it.

There is no "where was I". The box tells you.

---

## Reading the code blocks

Each one has a badge saying where it goes.

```
shell               paste into a terminal
python              save to a file, or pipe: python - <<'EOF'
python · fragment   edit into a script — NOT a command
Dockerfile          goes in trainer-image/Dockerfile, then rebuild
```

Paste a fragment into bash and you get `syntax error near unexpected token`.
That is the snippet being in the wrong place, not the tool being broken.

Most fragments in the gates map to a flag `train.py` already has, so you usually
do not need to edit anything at all.

## When something fails

The failure carries its own fix. Read the line under the red light.

Two you may hit, and what they actually mean:

| It says | It means |
|---|---|
| `pull access denied` | The training image is not built. Step 5. Not an auth problem. |
| `externally-managed-environment` | Something tried to pip install inside a running container. Do it in the Dockerfile. |
| OOM six hours into a run | Never the model — it would have died in ten seconds. A longer document got in, or something is holding a reference. Lesson 9. |

Press **Stuck?** on the next-step box for the specific thing to try.

---

## If you have never trained a model

Open the **Lessons** tab. Nine of them, written for someone who builds systems
and knows AI but has not run a training loop. They skip what a transformer is
and go at the mechanics.

```
1  One training step, itemised          15 min   no GPU
2  What the loss number actually is     10 min   no GPU
3  Learning rate: the one knob          25 min   GPU
4  Batch size, and faking a bigger one  20 min   no GPU
5  Overfitting, made visible            30 min   GPU
6  Precision: fp16 / bf16 / fp32        15 min   no GPU
7  LoRA: why 0.5% is enough             25 min   no GPU
8  What a checkpoint has to contain     45 min   GPU
9  Why a run OOMs at hour six           40 min   GPU
10 Deciding whether it actually worked  30 min   no GPU
```

Six of the ten need no GPU. Start with 1, 2 and 4 while downloads run — they
are what make everything else legible instead of a sequence of commands.

Each lesson has a **predict first** line. Answer it in your head before running.
Guessing wrong and finding out is worth more than reading the answer, and the
self-check at the bottom is collapsed for the same reason.

## The three things worth understanding

Everything else is mechanics. These three are the ideas.

**A `--rm` container forgets everything.** Packages go in the Dockerfile, or
they are gone the moment the run ends. This is why step 5 exists.

**Neurons and metrics are both polysemantic.** One number hides several
different things. A resolve rate hides cost; a neuron carries several concepts;
an average hides the worst segment. Every gate here reports two numbers for
this reason.

**Checkpoints are more than weights.** Optimizer state, scaler state and RNG
state all have to travel, or a resumed run silently diverges from an
uninterrupted one. Gate 9 is entirely about this.

---

## Running the tests

```
python3 test.py                everything
python3 launcher --selftest    the two servers only
```

Five suites. Non-zero exit means something is genuinely broken — the suite is
what catches the class of bug that would otherwise cost you an evening.

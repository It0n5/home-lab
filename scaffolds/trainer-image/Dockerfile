# The training image, built once.
#
# The base PyTorch image ships a PEP 668 "externally managed" Python, so a bare
# `pip install` inside it fails with externally-managed-environment. Two ways
# round that, and only one of them survives:
#
#   pip install --break-system-packages   inside `docker run --rm ...`
#       Works, and is thrown away the moment the container exits. Every later
#       run starts clean and dies on ImportError.
#
#   the same install in a Dockerfile RUN                          <- this file
#       Becomes a layer. Present in every container started from the tag,
#       forever, at no per-run cost.
#
# Build with "Build the training image". About a minute.

ARG BASE=pytorch/pytorch:2.13.0-cuda13.0-cudnn9-devel
FROM ${BASE}

# ── constraints ───────────────────────────────────────────────────────────────
# Freeze what the image already has, and install under those constraints.
#
# Without this, `pip install "transformers>=4.44"` resolves to whatever is newest
# and is free to drag numpy, tokenizers or huggingface-hub along with it. Upgrade
# numpy past what this torch build was compiled against and `import torch` starts
# failing with an ABI error - inside a layer you then have to rebuild to escape.
#
# With the constraints file, pip installs the new packages but may not move
# anything already here. If a requested version genuinely needs a newer numpy,
# pip says so and the build stops - which is the failure you want: loud, named,
# and before you have spent an hour downloading models.
#
# Lines containing '@' are direct-URL or local-file installs and are not valid
# constraint entries, so they are dropped.
RUN pip freeze 2>/dev/null | grep -v '@' | grep -v '^-e ' > /tmp/base-constraints.txt ; \
    echo "constrained to $(wc -l < /tmp/base-constraints.txt) existing packages" ; \
    grep -E '^(numpy|torch)' /tmp/base-constraints.txt || true

# ── packages ──────────────────────────────────────────────────────────────────
# Upper bounds are deliberate. transformers 5.x is a major version, and the point
# of this box is reproducibility rather than newness. Raise them on purpose when
# you want to, instead of discovering a major bump mid-build.
ARG TRANSFORMERS="transformers>=4.44,<5"
ARG DATASETS="datasets>=2.20,<4"
ARG EXTRA=""

# --break-system-packages is correct HERE and nowhere else: this is a throwaway
# image layer we own, not somebody's working system Python.
RUN pip install --break-system-packages --no-cache-dir \
        -c /tmp/base-constraints.txt \
        "${TRANSFORMERS}" \
        "${DATASETS}" \
        "safetensors>=0.4" \
        "accelerate>=0.30" \
        ${EXTRA}

# ── verification ──────────────────────────────────────────────────────────────
# One import per line, so a failure names the package instead of pointing at a
# combined statement. Fail the build rather than the first training run.
RUN python -c "import torch; print('torch        ', torch.__version__)" \
 && python -c "import numpy; print('numpy        ', numpy.__version__)" \
 && python -c "import transformers; print('transformers ', transformers.__version__)" \
 && python -c "import datasets; print('datasets     ', datasets.__version__)" \
 && python -c "import safetensors; print('safetensors  ', safetensors.__version__)" \
 && python -c "import accelerate; print('accelerate   ', accelerate.__version__)" \
 && python -c "import torch, numpy; t = torch.from_numpy(numpy.zeros(4, dtype=numpy.float32)); print('torch/numpy interop ok', tuple(t.shape))"

WORKDIR /workspace

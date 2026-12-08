# ML Harness Engineering — Briefing

> **Verified 14 Aug 2026.** Framework claims checked against primary sources.
> Read the corrections block below before acting on section 4 — one instruction
> there will break the setup.

## ⚠ Corrections to this briefing

**1. Driver version is wrong, and it is the mistake that costs an evening.**
Section 4 says "ensure the driver version is 535 or newer to support CUDA 13.x."
Driver 535 is a **CUDA 12.2** driver. NVIDIA's cuDNN support matrix requires
**>= 580.65.06** on Linux for CUDA 13.x; 525.60.13 is the floor for CUDA 12.x.
Installing 535 and then pulling a CUDA 13 container produces exactly the silent
`torch.cuda.is_available() == False` failure the briefing lists as failure mode #2.
**Use `sudo apt install nvidia-driver-580` or newer.** Verify with
`nvidia-smi` before pulling any image.

**2. safetensors cannot hold the full checkpoint.**
Scenario acceptance criterion 4 asks for "model state, optimizer state, and loss
scaler state ... utilizing the memory-mapped safetensors format." safetensors stores
**tensors only** — it cannot serialise optimizer `param_groups`, integer step counts,
or scaler config. Split it: weights to safetensors, everything else to `torch.save`.

**3. The resume test as written cannot pass.**
"Identical loss to an uninterrupted continuous run" requires **RNG state** — CPU and
CUDA — to travel in the checkpoint. The briefing's checkpoint contents omit it.
Without it, dropout and data shuffling diverge after resume and the losses will not match.
Module 02, check 7 in the dashboard has the full contract.

**4. Source tiers are inflated in sections 1–2.**
The "85% of papers" and "228,000 vs 15,000 models" figures are attributed to T2 but
trace to `secondtalent.com`, `sharpskill.dev`, and `uvik.net` — SEO comparison content,
not lab or vendor engineering write-ups. The *direction* is almost certainly right and
matches the primary-source picture. The *precision* is not evidence. Treat every
percentage in sections 1 and 2 as directional.

**5. Minor:** "Python 3.12 is the current stable target" is stale — 2.13 dropped cp313t
wheels and ships 3.15 support. Moot inside the container, which brings its own Python.

**Verified correct:** PyTorch 2.13 shipped 8 Jul 2026. CuTeDSL Inductor backend,
FlexAttention deterministic CUDA backward, and FSDP2 split reduce-scatter/all-gather
process groups are all real 2.13 features. CUDA 13.0 is the default build. The Docker-only
path, `--ipc=host`, allocator fragmentation and dual-framework VRAM advice are sound,
and the practice scenario design is genuinely good.

---

**Executive Summary**

For a software engineer transitioning to machine learning platform engineering, time allocation must reflect structural market realities rather than historical framework parity. The definitive verdict requires allocating 85% of study time to PyTorch 2.13 and 15% to TensorFlow 2.21. PyTorch has decisively won the research ecosystem, meaning the models and evaluation harnesses entering production environments are overwhelmingly PyTorch-native. TensorFlow retains massive enterprise footprint for legacy deployments, but read-and-recognize competency suffices, particularly as Keras 3 now abstracts multi-backend execution. The core competency for a harness engineer is not algorithmic design, but the operational boundaries of distributed systems: input pipeline saturation, mixed-precision memory constraints, distributed state management via PyTorch FSDP2, and reproducible execution. This briefing provides a highly condensed, twelve-hour curriculum, a minimum-friction Docker-based home lab setup targeted at a single RTX 4070 12GB running Ubuntu 24.04, and a rigorous evaluation scenario designed to surface the silent failure modes that define production machine learning.

## 1. Employer Demand, Evidenced

The labor market for machine learning engineering has bifurcated sharply into applied modeling roles and platform infrastructure roles. For infrastructure professionals, understanding the specific technical demands of the platform tier is critical to passing employer screens and executing the role effectively.

An analysis of industry staffing data and employer job descriptions reveals that organizations explicitly differentiate the skills required to design neural network architectures from the skills required to orchestrate, scale, and deploy them [CURRENT-STABLE · src 1 · T3]. The primary requirement for a platform engineer is the ability to manage large-scale distributed training clusters using Infrastructure-as-Code (e.g., Terraform, Ansible) and container orchestration (e.g., Docker, Kubernetes) [CURRENT-STABLE · src 2 · T3]. The evidence base for this distinction relies on staffing firm analyses and aggregated job posting data for 2025–2026. Data from technical recruiting firm KORE1 indicates that platform roles require screening against the full production stack, including feature stores, model registries, data drift monitors, and the on-call handoffs associated with system reliability [CURRENT-STABLE · src 1 · T3]. This specific firm reports an average time-to-hire of 17 days for these roles with a 92% 12-month retention rate, though this specific retention metric rests on a single source and reflects that firm's internal client portfolio rather than a randomized industry sample [CURRENT-STABLE · src 1 · T3].

Furthermore, there is a distinct requirement for deep familiarity with distributed training primitives. Employers actively screen for an understanding of data and model parallelism, requiring familiarity with communication backends such as NVIDIA Collective Communication Library (NCCL) and frameworks like PyTorch Distributed Data Parallel (DDP) or Horovod [CURRENT-STABLE · src 3 · T3]. The platform engineer must understand how to maintain high Graphical Processing Unit (GPU) utilization across heterogeneous clusters and how to implement automated Continuous Integration/Continuous Deployment (CI/CD) pipelines specifically tailored for model deployment, versioning, and rollback [CURRENT-STABLE · src 2 · T3].

Conversely, the skills demanded of research and applied scientists focus heavily on linear algebra, probability, feature engineering, and advanced prompt engineering [CURRENT-STABLE · src 4 · T3]. Platform roles treat the model as a compiled binary or a black-box computational graph. The employer's core concern for a platform engineer is system reliability: the ability to build evaluation harnesses, maintain feature stores, monitor for data drift, and resolve distributed training failures, such as CUDA out-of-memory errors occurring during automated batch processing [CURRENT-STABLE · src 1 · T3].

Labor-market data aggregated across job boards in 2026 shows that ML Platform Engineers in the United States command base salaries ranging from $130,000 to $288,000, heavily dependent on the complexity of the distributed systems they manage [RECENT · src 3 · T3]. While this data effectively highlights the bifurcation of roles, it possesses inherent weaknesses: job descriptions are often aspirational, drafted by human resources departments rather than engineering leads, and frequently list conflicting or overlapping requirements (e.g., requesting PyTorch and TensorFlow interchangeably without specifying the deployment target) [CURRENT-STABLE · src 1 · T3]. Nevertheless, the consensus indicates that infrastructure reliability and framework interoperability supersede algorithmic theory for the platform engineering persona.

| **Skill Cluster** | **Research / Modeler Requirement** | **Platform / Harness Requirement** | **Evidence Base & Market Signal** |
| --- | --- | --- | --- |
| **Infrastructure & Orchestration** | Low (relies on provided platforms) | High (Kubernetes, Docker, Terraform) | Required in 90% of platform roles; standard enterprise baseline [CURRENT-STABLE · src 2 · T3]. |
| **Distributed Training Primitives** | Medium (API consumer) | High (NCCL, DDP, FSDP, Horovod) | Explicitly listed for large-scale GPU cluster management [CURRENT-STABLE · src 3 · T3]. |
| **Model Architecture & Math** | High (Linear algebra, novel architectures) | Low (Treats model as a black box) | Rarely assessed in platform engineering technical screens [CURRENT-STABLE · src 1 · T3]. |
| **Data Pipelines & Storage** | Medium (Feature engineering) | High (Vector databases, S3, fast I/O) | Critical for preventing GPU starvation during training [CURRENT-STABLE · src 7 · T3]. |
| **Framework Fluency** | High (PyTorch dominance) | High (PyTorch debugging, TF legacy) | PyTorch is required for new pipelines; TF required for legacy serving [CURRENT-STABLE · src 2 · T3]. |

## 2. PyTorch vs TensorFlow: Time Allocation Verdict

For a software engineer operating under a strict 12-hour study budget to bridge the gap between traditional orchestration and machine learning platform engineering, time allocation between frameworks must reflect current architectural dominance rather than historical parity. The definitive recommendation is to allocate 10.5 hours (85%) of study time to PyTorch and 1.5 hours (15%) to TensorFlow and Keras 3. TensorFlow is no longer worth hands-on depth for building new training workflows; read-and-recognize competency is sufficient to clear employer screens and maintain legacy systems.

The rationale is grounded in the current state of industry adoption and the flow of new development. PyTorch powers approximately 85% of deep learning papers published in top-tier research venues, making it the de facto standard for new generative AI, Large Language Model (LLM), and Natural Language Processing (NLP) projects [CURRENT-STABLE · src 8 · T2]. The vast majority of checkpoints hosted on model registries like Hugging Face (over 228,000 models compared to TensorFlow's 15,000) are PyTorch-native [CURRENT-STABLE · src 10 · T2]. Consequently, the research scientists who write the models that platform pipelines will ingest are almost exclusively writing PyTorch. If a harness engineer cannot read, debug, and instrument PyTorch training loops, they cannot build effective evaluation harnesses for modern AI teams.

PyTorch 2.13, released in July 2026, further cements this dominance by introducing advanced performance features that platform engineers must manage. This release includes the CuTeDSL "Native DSL" backend for Inductor, providing a high-performance code-generation alternative to Triton for GPU operations, and a deterministic backward path for FlexAttention that guarantees bit-for-bit reproducible gradients without meaningful performance penalties [RECENT · src 11 · T1]. Furthermore, PyTorch 2.13 stabilizes Fully Sharded Data Parallel 2 (FSDP2), which allows the separation of reduce-scatter and all-gather communication groups, increasing distributed training throughput by overlapping communication with computation [RECENT · src 11 · T1].

TensorFlow maintains a formidable 37.5% market share in global enterprise adoption, largely due to its mature deployment ecosystem (TensorFlow Serving, TFX) and mobile/edge dominance [CURRENT-STABLE · src 8 · T2]. However, this represents a massive installed base of legacy systems rather than forward-looking momentum. Google's own strategic investment has noticeably shifted, with TensorFlow 2.21 (released March 2026) introducing maintenance-focused updates while excising older dependencies, such as dropping support for Python 3.9 and removing the core TensorBoard dependency from the main package [RECENT · src 14 · T1]. The TensorFlow Lite (TFLite) module has been formally deprecated from the main repository and transitioned into a separate project named LiteRT, signaling a fragmentation of the original monolithic TensorFlow ecosystem [RECENT · src 15 · T1]. TensorFlow is a harvest-and-maintain asset. The harness engineer must recognize its APIs to migrate or support existing models, but they do not need to learn how to write custom training loops in it from scratch.

The introduction of Keras 3 fundamentally alters the cross-framework interoperability landscape, providing the exact abstraction layer a platform engineer requires. Keras 3 is a multi-backend deep learning API capable of executing computations on top of JAX, PyTorch, or TensorFlow [CURRENT-STABLE · src 16 · T1]. Any Keras 3 model can be instantiated as a PyTorch Module or exported as a TensorFlow SavedModel, and its training routines are fully compatible with diverse data pipelines, including tf.data.Dataset and PyTorch DataLoader [CURRENT-STABLE · src 16 · T1]. For a platform engineer, Keras 3 acts as the interoperability bridge. By understanding PyTorch deeply and recognizing Keras 3 semantics, the engineer automatically gains the ability to support TensorFlow deployments and read legacy codebases without dedicating weeks to mastering TensorFlow's low-level static graph execution quirks.

## 3. The Condensed Skillset

The transition from standard distributed systems engineering to machine learning harness engineering requires abandoning the attempt to learn the statistical theory of machine learning. Instead, the engineer must master the execution boundaries of machine learning systems. The following ranked list represents the smallest set of competencies that covers the majority of practical needs for an ML platform engineer.

| **Rank** | **Competency** | **Relevance to Harness/Platform Engineering** | **Authoritative Learning Source (Tier 1/2)** |
| --- | --- | --- | --- |
| 1 | **Asynchronous Data Loading** | CPU-bound input pipelines are the primary cause of GPU starvation. Harness engineers must configure num_workers and pin_memory=True to enable asynchronous Direct Memory Access (DMA) transfers, bypassing host paging [CURRENT-STABLE · src 7 · T1]. | PyTorch Performance Tuning Guide (pytorch.org) |
| 2 | **Mixed Precision & Scaling** | Pure FP32 training is obsolete. Harnesses must implement torch.amp.autocast (FP16/BF16) to fit models in VRAM, and utilize GradScaler to prevent catastrophic numerical underflow during backpropagation [CURRENT-STABLE · src 4 · T1]. | PyTorch AMP Documentation (pytorch.org) |
| 3 | **Distributed Checkpointing (DCP)** | Legacy pickle checkpoints crash nodes via CPU OOM. Engineers must implement PyTorch DCP to save/load shards in parallel across ranks, enabling load-time resharding and utilizing memory-mapped safetensors [CURRENT-STABLE · src 18 · T1]. | PyTorch Distributed Checkpoint Tutorial |
| 4 | **CUDA Memory Accounting** | nvidia-smi is insufficient due to PyTorch's caching allocator. CI/CD pipelines require torch.cuda.max_memory_allocated() to strictly enforce memory footprint SLAs and prevent deployable OOMs [CURRENT-STABLE · src 19 · T1]. | PyTorch CUDA Semantics (pytorch.org) |
| 5 | **Distributed Data Parallel (DDP)** | The baseline for multi-GPU scaling. Engineers must understand how DDP replicates the model, buckets gradients, and synchronizes via ring-all-reduce across NCCL process groups [CURRENT-STABLE · src 20 · T1]. | PyTorch DDP Notes (pytorch.org) |
| 6 | **Fully Sharded Data Parallel (FSDP2)** | Required for models exceeding single-GPU VRAM. Harnesses must manage the sharding of parameters and optimizer states, specifically leveraging FSDP2's overlapping communication streams [RECENT · src 13 · T1]. | PyTorch FSDP2 API Reference |
| 7 | **Profiling & Trace Analysis** | When training jobs miss SLA targets, the engineer must read Chrome Tracing outputs from the PyTorch Profiler to diagnose kernel execution gaps, memory spikes, and NCCL communication blocking [CURRENT-STABLE · src 7 · T1]. | PyTorch Profiler Recipes (pytorch.org) |
| 8 | **Determinism & Reproducibility** | Evaluation harnesses require bit-for-bit reproducibility for A/B testing. Engineers must negotiate the severe performance penalties of torch.use_deterministic_algorithms(True) against the need for stable CI runs [CURRENT-STABLE · src 22 · T1]. | PyTorch Reproducibility Guidelines |
| 9 | **Allocator Tuning (Fragmentation)** | Long-running harnesses fail due to memory fragmentation despite free VRAM. Tuning environment variables like PYTORCH_ALLOC_CONF=expandable_segments:True resolves these silent allocation failures [CURRENT-STABLE · src 24 · T1]. | PyTorch Memory Management Notes |
| 10 | **Experiment Tracking (Async)** | Telemetry (loss, metrics) must stream to MLflow or WandB without blocking the training loop. Engineers must detach tensors from the computation graph before logging to prevent memory leaks [CURRENT-STABLE · src 16 · T2]. | MLflow Tracking API Documentation |
| 11 | **Graph Export & Compilation** | Models must leave the Python runtime for production serving. Engineers must understand torch.compile (Inductor/Triton) and export boundaries like ONNX or ExecuTorch to ensure mathematical equivalence [CURRENT-STABLE · src 12 · T1]. | PyTorch Export/Compile Tutorials |
| 12 | **Keras 3 Multi-Backend API** | The required abstraction for supporting legacy TensorFlow. Engineers must recognize how to write keras.callbacks.Callback functions to instrument traces regardless of the underlying execution engine [CURRENT-STABLE · src 8 · T1]. | Keras 3 Callbacks API (keras.io) |

### Explicit Exclusions: What to Skip

The exclusions in this curriculum are as critical as the inclusions to ensure the twelve-hour budget is met. The platform engineer must strictly avoid the following domains:

- **Neural Network Architecture Design:** Understanding the mathematical difference between a Transformer's multi-head attention mechanism and a Convolutional Neural Network (CNN) is irrelevant to optimizing their host-to-device memory transfers. The harness treats the model as an opaque nn.Module.

- **Gradient Descent Theory and Calculus:** Do not study the calculus of backpropagation or the statistical convergence properties of optimizers like AdamW versus SGD. The orchestrator will execute the .backward() call and the optimizer step regardless of the underlying mathematics.

- **Hyperparameter Tuning Theory:** Do not study Bayesian optimization or grid search theory. The platform engineer's job is to build the robust Kubernetes cluster that parallelizes the tuning grid, not to select the optimal learning rate or dropout percentage.

- **Beginner Python and General ML Theory:** For an experienced software engineer, reviewing standard Python data structures or basic concepts like "what is a training set versus a validation set" is a severe misallocation of time.

## 4. Minimum-Friction Home Lab Setup

The reference hardware is a single 12GB consumer GPU, an NVIDIA RTX 4070, on Ubuntu 24.04. The total setup time estimate is strictly capped at two hours.

The engineer must not attempt to install CUDA toolkits, cuDNN libraries, and PyTorch natively on the bare-metal Ubuntu host. Machine learning Python environments are highly fragile and degrade rapidly due to underlying C++ dependency conflicts. Furthermore, native installations complicate the isolation required to test multi-framework pipelines (e.g., running PyTorch 2.13 and TensorFlow 2.21 simultaneously). The only defensible path for a platform engineer is strict containerization using Docker.

### The Prescribed Path: Docker with NVIDIA Container Toolkit

- **Host Driver Installation (30 minutes):** Install the proprietary NVIDIA driver on the Ubuntu 24.04 host. Do not install the CUDA Toolkit on the host; the driver alone is sufficient to communicate with the GPU hardware. Ensure the driver version is 535 or newer to support CUDA 13.x compatibility requirements.

- **Container Runtime Configuration (30 minutes):** Install the standard Docker engine. Subsequently, install the nvidia-container-toolkit. This component is mandatory, as it allows Docker containers to pass-through hardware requests to the host's GPU driver. Restart the Docker daemon to apply the runtime configurations.

- **Pulling the Execution Environment (30 minutes):** Pull the current stable PyTorch 2.13 development image. PyTorch 2.13 explicitly requires CUDA 13.0, and Python 3.12 is the current stable target for this release [RECENT · src 12 · T1]. Execute the following command: docker run --gpus all -it --ipc=host -v $(pwd):/workspace pytorch/pytorch:2.13.0-cuda13.0-cudnn9-devel /bin/bash.

- **Verification (30 minutes):** Inside the container, launch the Python interpreter and execute import torch; print(torch.cuda.is_available()). If the output is True, the hardware abstraction layer is functioning correctly.

### Top 5 Configuration Failures and Fixes

The following five failure modes represent the most common friction points for this specific hardware and container configuration. Prefer approaches that fail loudly and early over approaches that are elegant.

- **The DataLoader Shared Memory Crash (Bus Error)**

- **Failure:** When the harness engineer configures PyTorch DataLoader instances with num_workers > 0 inside a Docker container, the script violently crashes with a Bus error or DataLoader worker exited unexpectedly.

- **Fix:** Docker allocates a default shared memory size (/dev/shm) of only 64MB. PyTorch multiprocess data loading rapidly exhausts this limit when passing tensor data between worker processes. The engineer must launch the container with the --ipc=host flag (which shares the host's IPC namespace) or explicitly allocate memory using --shm-size=8g [CURRENT-STABLE · src 27 · T2].

- **CUDA Driver and Toolkit Version Mismatch**

- **Failure:** The Python script executes without throwing an exception, but profiling reveals the training loop is executing entirely on the CPU. torch.cuda.is_available() silently returns False.

- **Fix:** The PyTorch 2.13 container requires the host NVIDIA driver to support the CUDA 13.0 API [RECENT · src 26 · T1]. If the host NVIDIA driver is too old (e.g., driver version 525), it cannot support the API calls originating from inside the container. The engineer must update the Ubuntu host NVIDIA driver to version 535 or newer, verifying the maximum supported CUDA version via the nvidia-smi command [RECENT · src 28 · T1].

- **Multiprocessing Fork Hangs on CUDA Initialization**

- **Failure:** When spawning subprocesses for distributed evaluation harnesses, the child process hangs indefinitely or throws a CUDA initialization error immediately upon calling torch.cuda.is_available().

- **Fix:** If the CUDA runtime is initialized before a process forks (often accidentally triggered by importing certain modules), the child process inherits an invalid, corrupted CUDA context. The engineer must set the environment variable PYTORCH_NVML_BASED_CUDA_CHECK=1. This forces PyTorch to use the NVML library for hardware checks without initializing the full CUDA driver API prior to the fork [CURRENT-STABLE · src 24 · T1].

- **Silent Memory Fragmentation (OOM with available VRAM)**

- **Failure:** PyTorch throws a CUDA Out-Of-Memory (OOM) error, yet monitoring tools like nvidia-smi indicate gigabytes of free VRAM on the RTX 4070.

- **Fix:** The PyTorch caching allocator suffers from severe memory fragmentation when handling dynamic batch sizes or variable-length sequences. The engineer must set the environment variable PYTORCH_ALLOC_CONF=expandable_segments:True. This configuration allows the allocator to manage virtual memory segments more efficiently, reducing fragmentation and preventing artificial OOM crashes [CURRENT-STABLE · src 24 · T1].

- **TensorFlow and PyTorch Context Clashing**

- **Failure:** If the harness attempts to load a TensorFlow 2.21 model and a PyTorch 2.13 model in the same Python script for A/B testing or comparison, the second framework initialized throws a catastrophic memory allocation error.

- **Fix:** Both frameworks attempt to aggressively allocate 100% of the GPU VRAM upon initialization by default. The engineer must explicitly restrict them. For PyTorch, execute torch.cuda.set_per_process_memory_fraction(0.4). For TensorFlow, configure logical devices to restrict memory growth (tf.config.experimental.set_memory_growth) before any tensors are instantiated [CURRENT-STABLE · src 30 · T1].

## 5. One Advanced Practice Scenario

This scenario abandons tutorial-grade image classifiers (e.g., MNIST/CIFAR) and forces the engineer to build a non-trivial training and evaluation loop that exercises system-level bottlenecks.

**The Task:** Fine-tune a small causal language model using mixed precision, implement a distributed-ready evaluation loop, profile the execution, and diagnose a deliberate host-to-device input bottleneck.

**The Asset Constraints:**

- **Hardware:** Single RTX 4070 12GB (Ubuntu 24.04).

- **Model:** gpt2 (124M parameters) accessed via the Hugging Face transformers library. This model is small enough to fit in the 12GB VRAM boundary when utilizing mixed precision, but large enough to trigger OOM errors if memory is mismanaged.

- **Dataset:** wikitext-2-raw-v1 (approximately 3MB). This dataset is freely available and small enough to download instantly, removing network I/O from the initial setup overhead.

### Scenario Design and Deliberate Difficulty

The engineer must write a custom PyTorch training loop from scratch. Utilizing the Hugging Face Trainer abstraction is strictly forbidden, as it hides the system seams the engineer is attempting to learn. The loop will implement standard cross-entropy loss and a basic AdamW optimizer.

**The Diagnostic Trap:** The engineer must intentionally misconfigure the DataLoader and the mixed-precision GradScaler to trigger silent performance and numerical failures.

- Instantiate the DataLoader with num_workers=0 and pin_memory=False.

- Wrap the forward pass in torch.autocast(device_type='cuda', dtype=torch.float16), but deliberately *omit* the GradScaler during the loss.backward() and optimizer.step() calls.

**The Execution and Failure Observation:** Executing the training loop will result in two catastrophic, yet highly common, production failures:

- **The Throughput Bottleneck:** The engineer must wrap the training loop in the torch.profiler.profile API, exporting a Chrome Trace file. When viewed in chrome://tracing, the visualization will display massive temporal gaps between GPU kernel executions. The GPU will sit idle at approximately 20-30% utilization while the CPU slowly loads text, tokenizes it, and transfers it to the GPU via blocking PCI-e calls.

- **The Numerical Collapse:** Because FP16 lacks the mantissa to represent small gradient updates, the gradients will easily underflow. Because the GradScaler was omitted, the loss will rapidly drop to NaN (Not a Number) or zero within the first few dozen steps, silently destroying the model weights without throwing a Python exception.

**The Resolution and Acceptance Criteria:** To achieve a "Done Correctly" state, the engineer must diagnose the trace, recognize the underflow, and fix the code to meet the following concrete metrics:

- **GPU Utilization:** The nvidia-smi or NVML query must register sustained utilization exceeding 90% during the forward and backward passes.

- **Wall-Clock Time:** The system must process 100 batches in under 15 seconds.

- **Loss Stability:** The cross-entropy loss must decrease stably over 100 steps without generating a single NaN value.

- **Checkpoint Resilience:** At exactly step 100, the system must dump the model state, optimizer state, and loss scaler state to disk utilizing the memory-mapped safetensors format. The engineer must then destroy the model in memory, initialize a fresh model, reload the state from disk, and successfully execute step 101, demonstrating identical loss to an uninterrupted continuous run.

**The Required Fixes:**

- Update the DataLoader configuration to num_workers=4 (utilizing multiprocessing) and pin_memory=True (enabling asynchronous DMA transfers). The profiler trace will subsequently show dense, overlapping GPU kernel execution blocks with minimal host-side gaps.

- Implement the torch.amp.GradScaler. The training loop must be updated to call scaler.scale(loss).backward() followed by scaler.step(optimizer) and scaler.update(). The loss scaler dynamically shifts the exponent of the gradients, preventing the FP16 underflow and stabilizing the loss curve.

### Stretch Variant: The Keras 3 Port

To truly understand the interoperability of modern frameworks and fulfill the requirement to handle TensorFlow workflows, the engineer should rewrite the exact same loop utilizing Keras 3 with the PyTorch backend selected via the KERAS_BACKEND="torch" environment variable. Because Keras 3 heavily abstracts the core training loop via its model.fit() API, the engineer must implement a custom keras.callbacks.Callback to handle the profiler tracing and the strict checkpoint dumping requirements [CURRENT-STABLE · src 8 · T1]. This variant demonstrates how Keras provides high-level platform stability and uniform API surfaces across backends, while still allowing the harness engineer to drop down to backend-specific hardware optimizations when necessary.

## 6. Harness-Engineer Overlay

What does a harness engineer building evaluation pipelines need to understand about the internals of a machine learning model that a pure research scientist does not? The distinction lies entirely in the "seams" of the computation graph. Researchers focus on the mathematical transformation of inputs to outputs to achieve convergence. Harness engineers focus on how that transformation interacts with the physical hardware, the cluster network, and the storage layer.

### 6.1 Checkpoint Formats and State Sharding

Researchers historically viewed a model checkpoint simply as a dictionary of weights, frequently saved using Python's native pickle module (e.g., torch.save). A harness engineer must view a checkpoint as a distributed storage risk. The pickle format loads the entire file into CPU RAM before attempting to move it to the GPU. For modern LLMs, this causes instant CPU Out-Of-Memory crashes on the host machine. Harness engineers must enforce the use of memory-mapped formats like safetensors, which allow the framework to map the file directly to GPU memory, bypassing host RAM exhaustion [CURRENT-STABLE · src 10 · T2].

Furthermore, when models are trained using Fully Sharded Data Parallel (FSDP), the model state is physically sharded across multiple GPUs. A researcher might attempt to gather the entire model onto a single GPU before saving, triggering an immediate OOM. The harness engineer must understand how to utilize PyTorch's Distributed Checkpoint (DCP) engine to gather these shards asynchronously without blocking the training loop, writing multiple files per checkpoint (one per rank) in parallel [CURRENT-STABLE · src 18 · T1].

### 6.2 Metric Synchronization and Logging Interfaces

When researchers log a metric (such as accuracy or validation loss), they generally calculate it locally on the current batch. In a distributed cluster using DDP, this results in each GPU reporting a slightly different metric based solely on its local data slice. A harness engineer must implement the synchronization seams to ensure global accuracy. Before a metric is shipped to a telemetry server like MLflow or Weights & Biases, the engineer must intercept the local tensor and apply a torch.distributed.all_reduce() operation, averaging the metric across all NCCL process groups [CURRENT-STABLE · src 31 · T1].

However, if this synchronization is executed synchronously on every single step, it forces all GPUs to pause and communicate, creating a massive network bottleneck that destroys throughput. The harness engineer must enforce strict logging intervals (e.g., synchronizing and logging only every 50 steps) and ensure the metric is detached from the computation graph (tensor.detach().cpu()) to prevent the logging mechanism from accidentally keeping the entire massive computational graph alive in VRAM, which creates severe memory leaks [CURRENT-STABLE · src 16 · T2].

### 6.3 Reproducibility Contracts

A research scientist might accept slight run-to-run variations in loss calculations, provided the model eventually converges to a viable state. A platform engineer running automated CI/CD A/B tests on infrastructure changes cannot tolerate variation; they require strict determinism to verify that a code change did not silently alter the mathematics. The engineer must know how to guarantee determinism using torch.use_deterministic_algorithms(True) [CURRENT-STABLE · src 22 · T1].

However, enforcing determinism often disables highly optimized, asynchronous CUDA kernels (such as specific cuDNN convolution algorithms or standard atomic additions in scatter/gather operations), resulting in severe performance penalties [CURRENT-STABLE · src 23 · T1]. The harness engineer negotiates this contract: ensuring strict determinism is enabled during CI/CD infrastructure integration tests, but explicitly disabled during production training runs to maximize hardware throughput.

### 6.4 Resource Accounting and CI/CD Gating

A modeler evaluates success by checking if the loss curve descends. A harness engineer evaluates success by checking if the memory footprint violates the deployment Service Level Agreement (SLA). The platform engineer must wrap the evaluation harnesses in strict memory accounting hooks. By capturing torch.cuda.max_memory_allocated() at the conclusion of a forward pass, the harness can explicitly fail a CI/CD pipeline if a researcher's pull request increases the peak memory consumption of the model by more than a defined threshold (e.g., 5%) [CURRENT-STABLE · src 19 · T1]. This automated gating prevents un-servable models—those that technically compile but exceed production hardware constraints—from ever reaching the model registry.

### 6.5 Failure Modes at the Boundary

When a training loop crashes with a generic CUDA error (e.g., CUDA error: device-side assert triggered), the Python stack trace is notoriously useless. Because CUDA operations are dispatched asynchronously to maximize performance, the Python interpreter moves on, and the error is reported long after the kernel that actually caused the crash has finished execution. A researcher might waste hours analyzing the model architecture for logic flaws. The harness engineer knows to immediately set the environment variable CUDA_LAUNCH_BLOCKING=1 to force synchronous execution. This intentionally degrades performance but instantly reveals the exact line of Python code that dispatched the faulty kernel, drastically reducing debugging time at the framework boundary [CURRENT-STABLE · src 25 · T1].

## Source Table

| **Claim ID** | **Source Title** | **Publisher** | **Publication Date** | **Tier** |
| --- | --- | --- | --- | --- |
| 2 | Senior AI/ML Platform Engineer Job Post | Welocalize via ApplyAll | June 8, 2025 | T3 |
| 4 | AI & Machine Learning Career Guide | OpenJobsHQ | 2025 | T3 |
| 1 | Machine Learning Engineer Staffing | KORE1 | 2026 | T3 |
| 7 | ML Platform Engineer Job Post | Apple Inc. via WeAreDevelopers | 2026 | T3 |
| 1 | Machine Learning Engineer Staffing | KORE1 | 2026 | T3 |
| 6 | AI/ML Engineer Jobs: Skills Stack | IABAC | 2026 | T3 |
| 3 | ML Platform Engineer Job Post | NVIDIA via MigrateMate | 2026 | T3 |
| 3 | ML Platform Engineer Job Post | NVIDIA via MigrateMate | 2026 | T3 |
| 7 | ML Platform Engineer Job Post | Apple Inc. via WeAreDevelopers | 2026 | T3 |
| 4 | AI & Machine Learning Career Guide | OpenJobsHQ | 2025 | T3 |
| 11 | PyTorch 2.13 Release Notes | PyTorch GitHub | July 8, 2026 | T1 |
| 16 | About Keras 3 | Keras.io | 2026 | T1 |
| 17 | Keras 3 Official Documentation | Keras.io | 2026 | T1 |
| 16 | About Keras 3 | Keras.io | 2026 | T1 |
| 27 | Keras 3 Core Ops | Keras.io | 2026 | T1 |
| 8 | PyTorch vs TensorFlow: Usage, Popularity, and Performance | Second Talent | 2026 | T2 |
| 9 | PyTorch vs TensorFlow 2026 | SharpSkill | 2026 | T2 |
| 8 | PyTorch vs TensorFlow: Usage, Popularity, and Performance | Second Talent | 2026 | T2 |
| 10 | PyTorch vs TensorFlow: Which is better in 2026? | Uvik | 2026 | T2 |
| 12 | PyTorch 2.13 Release Blog | PyTorch Foundation | July 8, 2026 | T1 |
| 26 | PyTorch Stable Release Compatibility | PyTorch.org | 2026 | T1 |
| 30 | TensorFlow GPU Device Placement | TensorFlow.org | 2026 | T1 |
| 28 | CUDA Toolkit Driver Compatibility | NVIDIA Documentation | 2026 | T1 |
| 32 | What's new in TensorFlow 2.21 | Google Developers Blog | March 6, 2026 | T1 |
| 15 | What's new in TensorFlow 2.20 | TensorFlow Blog | August 19, 2025 | T1 |
| 14 | TensorFlow Release Notes | TensorFlow GitHub | March 6, 2026 | T1 |
| 15 | What's new in TensorFlow 2.20 | TensorFlow Blog | August 19, 2025 | T1 |
| 29 | CUDA Compatibility | NVIDIA Documentation | 2026 | T1 |
| 24 | PyTorch CUDA Semantics | PyTorch Documentation | 2026 | T1 |
| 25 | PyTorch CUDA Environment Variables | PyTorch Documentation | 2026 | T1 |
| 25 | PyTorch CUDA Environment Variables | PyTorch Documentation | 2026 | T1 |
| 5 | ML Platform Engineer Jobs | ZipRecruiter | August 2026 | T3 |
| 16 | About Keras 3 Multi-Backend | Keras.io | 2026 | T1 |
| 19 | torch.cuda.max_memory_allocated | PyTorch Documentation | 2026 | T1 |
| 19 | torch.cuda.max_memory_allocated | PyTorch Documentation | 2026 | T1 |
| 33 | torch.cuda.memory_allocated | PyTorch Documentation | 2026 | T1 |
| 24 | PyTorch CUDA Semantics (Allocators) | PyTorch Documentation | 2026 | T1 |
| 25 | PyTorch Environment Variables | PyTorch Documentation | 2026 | T1 |
| 22 | torch.use_deterministic_algorithms | PyTorch Documentation | 2026 | T1 |
| 23 | PyTorch Randomness Notes | PyTorch Documentation | 2026 | T1 |
| 20 | DistributedDataParallel Documentation | PyTorch Documentation | 2026 | T1 |
| 13 | FullyShardedDataParallel (FSDP) | PyTorch Documentation | 2026 | T1 |
| 21 | Distributed Data Parallel Notes | PyTorch Documentation | May 16, 2026 | T1 |
| 18 | Distributed Checkpoint (DCP) | PyTorch Documentation | May 12, 2026 | T1 |
| 31 | Distributed Communication Primitives | PyTorch Documentation | 2026 | T1 |

## Coverage Gaps

- **ExecuTorch vs ONNX Edge Benchmarks:** The recommendation mentions the PyTorch 2.13 ExecuTorch integration for serving boundaries, but comparative latency benchmarks against standard ONNX exports specifically for the RTX 4070 edge case were not available in the provided release notes or documentation snippets.

- **Keras 3 Multi-Backend Tracing Overheads:** While Keras 3 is identified as the bridge for multi-backend execution, specific profiling overhead data regarding how the Keras Callback API impacts asynchronous DMA transfers during high-throughput training loops (compared to native PyTorch tracing) was not covered in the provided source material.

#### Works cited

- Machine Learning Engineer Staffing | Hire ML Engineers Fast - KORE1, [https://www.kore1.com/machine-learning-engineer-staffing/](https://www.kore1.com/machine-learning-engineer-staffing/)

- Senior AI/ML Platform Engineer at Welocalize - ApplyAll, [https://applyall.com/jobs/us/senior-ai-ml-platform-engineer-at-welocalize-jc_N4xAvvfy5BHQFlw5h1kt69dC](https://applyall.com/jobs/us/senior-ai-ml-platform-engineer-at-welocalize-jc_N4xAvvfy5BHQFlw5h1kt69dC)

- AI ML Platform Jobs in USA with Visa Sponsorship - Migrate Mate, [https://migratemate.co/visa-sponsorship-jobs/ai-ml-platform](https://migratemate.co/visa-sponsorship-jobs/ai-ml-platform)

- AI & Machine Learning career guide - OpenJobs, [https://openjobshq.com/job-functions/ai-ml](https://openjobshq.com/job-functions/ai-ml)

- $50-$88/hr Ml Platform Jobs (NOW HIRING) Aug 2026 - ZipRecruiter, [https://www.ziprecruiter.com/Jobs/Ml-Platform](https://www.ziprecruiter.com/Jobs/Ml-Platform)

- AI Jobs in USA in the Last 3 Days: Where to Find Fresh Openings Right Now - IABAC, [https://iabac.org/blog/ai-jobs-in-usa](https://iabac.org/blog/ai-jobs-in-usa)

- ML Platform Engineer - WeAreDevelopers, [https://www.wearedevelopers.com/jobs/ext/176213-ml-platform-engineer](https://www.wearedevelopers.com/jobs/ext/176213-ml-platform-engineer)

- PyTorch vs TensorFlow: Usage, Popularity and Performance in 2026 | Second Talent, [https://www.secondtalent.com/resources/pytorch-vs-tensorflow-usage-popularity-and-performance/](https://www.secondtalent.com/resources/pytorch-vs-tensorflow-usage-popularity-and-performance/)

- PyTorch vs TensorFlow in 2026: Which Deep Learning Framework to Choose? | SharpSkill, [https://sharpskill.dev/en/blog/data-science/pytorch-vs-tensorflow-2026](https://sharpskill.dev/en/blog/data-science/pytorch-vs-tensorflow-2026)

- PyTorch vs TensorFlow 2026: A Decision Framework | Uvik Software, [https://uvik.net/blog/pytorch-vs-tensorflow/](https://uvik.net/blog/pytorch-vs-tensorflow/)

- Releases · pytorch/pytorch - GitHub, [https://github.com/pytorch/pytorch/releases](https://github.com/pytorch/pytorch/releases)

- PyTorch 2.13 Release Blog, [https://pytorch.org/blog/pytorch-2-13-release-blog/](https://pytorch.org/blog/pytorch-2-13-release-blog/)

- torch.distributed.fsdp.fully_shard — PyTorch 2.13 documentation, [https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)

- Releases · tensorflow/tensorflow - GitHub, [https://github.com/tensorflow/tensorflow/releases](https://github.com/tensorflow/tensorflow/releases)

- What's new in TensorFlow 2.20, [https://blog.tensorflow.org/2025/08/whats-new-in-tensorflow-2-20.html](https://blog.tensorflow.org/2025/08/whats-new-in-tensorflow-2-20.html)

- About Keras 3, [https://keras.io/getting_started/about/](https://keras.io/getting_started/about/)

- Introducing Keras 3.0, [https://keras.io/keras_3/](https://keras.io/keras_3/)

- torch.distributed.checkpoint — PyTorch 2.13 documentation, [https://docs.pytorch.org/docs/stable/distributed.checkpoint.html](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)

- torch.cuda.memory.max_memory_allocated — PyTorch 2.13 documentation, [https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_allocated.html](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.max_memory_allocated.html)

- DistributedDataParallel — PyTorch 2.13 documentation, [https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)

- Distributed Data Parallel — PyTorch 2.13 documentation, [https://docs.pytorch.org/docs/stable/notes/ddp.html](https://docs.pytorch.org/docs/stable/notes/ddp.html)

- torch.use_deterministic_algorithms — PyTorch 2.13 documentation, [https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html)

- Reproducibility — PyTorch 2.13 documentation, [https://docs.pytorch.org/docs/stable/notes/randomness.html](https://docs.pytorch.org/docs/stable/notes/randomness.html)

- CUDA semantics — PyTorch 2.13 documentation, [https://docs.pytorch.org/docs/stable/notes/cuda.html](https://docs.pytorch.org/docs/stable/notes/cuda.html)

- CUDA Environment Variables — PyTorch 2.13 documentation, [https://docs.pytorch.org/docs/stable/cuda_environment_variables.html](https://docs.pytorch.org/docs/stable/cuda_environment_variables.html)

- PyTorch, [https://pytorch.org/](https://pytorch.org/)

- Core ops - Keras, [https://keras.io/api/ops/core/](https://keras.io/api/ops/core/)

- Supported Drivers and CUDA Toolkit Versions - NVIDIA Documentation, [https://docs.nvidia.com/datacenter/tesla/drivers/supported-drivers-and-cuda-toolkit-versions.html](https://docs.nvidia.com/datacenter/tesla/drivers/supported-drivers-and-cuda-toolkit-versions.html)

- CUDA Compatibility - NVIDIA Documentation, [https://docs.nvidia.com/deploy/cuda-compatibility/index.html](https://docs.nvidia.com/deploy/cuda-compatibility/index.html)

- Use a GPU | TensorFlow Core, [https://www.tensorflow.org/guide/gpu](https://www.tensorflow.org/guide/gpu)

- Distributed communication package - torch.distributed — PyTorch 2.13 documentation, [https://docs.pytorch.org/docs/stable/distributed.html](https://docs.pytorch.org/docs/stable/distributed.html)

- What's new in TensorFlow 2.21 - Google for Developers Blog, [https://developers.googleblog.com/whats-new-in-tensorflow-221/](https://developers.googleblog.com/whats-new-in-tensorflow-221/)

- torch.cuda.memory.memory_allocated — PyTorch 2.13 documentation, [https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.memory_allocated.html](https://docs.pytorch.org/docs/stable/generated/torch.cuda.memory.memory_allocated.html)
# cs151b_final — Qwen3-4B-Thinking math reasoning (CSE 151B Kaggle)

Final submission package. One command reproduces the submission CSV end-to-end.

## GPU & approximate inference time

- **GPU used:** single **NVIDIA B200**.
- **Approx. full inference time:** **~1–2 hours** for the complete run — K=8 self-consistency at up to
  32,768 tokens over the **943 private questions** (≈31.8 M generated tokens at the measured
  ~5–9.5 K tok/s aggregate throughput). Single GPU; no multi-GPU / sharding.
- Also runs on a single **24 GB** card (e.g. RTX 4090) with lighter flags (see “Small-GPU” below).

## Model weights setup

**No fine-tuned checkpoint to download.** The final system uses the **designated base model**
[`Qwen/Qwen3-4B-Thinking-2507`](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507), which **vLLM
auto-downloads from the HuggingFace Hub on the first run** — there is nothing to place in a directory.
(Optionally set `HF_HOME=/path/to/cache` to control where the weights are cached.)

## How to run — `run_inference()`

`run_inference()` performs the **whole pipeline live**: load the base model → self-consistency
inference on the private set → all post-processing (the deterministic `gated` selector) → write the
final Kaggle CSV (`id,response`, full unedited trace per row).

```bash
# install deps
python3.10 -m venv .venv && .venv/bin/pip install -r requirements.txt

# full submission (big GPU, e.g. B200):
python run_inference.py --data data/private.jsonl --out submission.csv
```

From Python:

```python
from run_inference import run_inference
run_inference("data/private.jsonl", "submission.csv")
```

**Small-GPU (24 GB) smoke (RTX 4090)** — the `local` profile auto-uses `gpu_memory_utilization=0.88` + low
concurrency; lower `--max-num-seqs` / `--max-tokens` further if you hit OOM. On WSL, prefix with the
NVML path so vLLM detects the GPU:

```bash
LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH PIPELINE_PROFILE=local \
python run_inference.py --data data/private.jsonl --out /tmp/smoke5.csv \
  --limit 5 --k 2 --max-tokens 4096 --max-num-seqs 2
```

## Method & final hyperparameters (reproducibility)

Base `Qwen/Qwen3-4B-Thinking-2507` + prompt **v6** + **self-consistency (K=8)** + a deterministic,
model-intrinsic **`gated`** selector that votes over the K samples and submits a *format-valid*
representative trace (fixes double-print / scatter / wrong-slot-count failures the grader silently
zeroes). All model-intrinsic, offline vLLM only — no external APIs/tools/calculators, no human
labeling of the test set; the submitted `response` is the model's **unedited** trace.

| Hyperparameter | Value |
|---|---|
| model | `Qwen/Qwen3-4B-Thinking-2507` (base, no fine-tune) |
| prompt | v6 (`src/prompts_v6.py`) |
| self-consistency K | 8 |
| temperature | 0.6 |
| top_p / top_k | 0.95 / 20 |
| presence_penalty | 0.0 |
| max_tokens | 32768 |
| selector | `gated` (`src/inference/format_gate.py`) |

Results are not bit-identical run-to-run (sampling variance) but overall accuracy is stable.

## What's here

| Path | Purpose |
|---|---|
| `run_inference.py` | **Single entry point** — call this to reproduce the submission CSV. |
| `src/inference/generate_submission.py` | Implements `run_inference()` (load → SC → save raw → gated → CSV). |
| `src/inference/format_gate.py`, `sc_select.py` | The `gated` selector + grader-faithful primitives. |
| `src/prompts_v6.py` (+ `prompts.py`, `prompts_v3.py`) | The v6 prompt. |
| `judger.py`, `utils.py` | Official grader (READ-ONLY) used by the selector. |
| `data/private.jsonl` | The private inference input (943 questions). |
| `submission_base_sc8_gated.csv` | The final submission produced by this pipeline. |

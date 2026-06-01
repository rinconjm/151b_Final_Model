"""
Single source of truth for paths, model id, and hyperparameters.

All other modules in src/ import from here so we don't drift between SFT / GRPO /
inference distributions.
"""

import os
from pathlib import Path

# vLLM: use FlashInfer's sampler kernel (default ON — it's a real speedup; with
# it OFF the native top-k/top-p/min-p path bottlenecks decode at large batch:
# observed ~187 tok/s agg @ batch 113 on an H200, GPU underutilized). The ONE
# caveat: on a COLD box its first use JIT-compiles a kernel (~30-60s) inside the
# engine subprocess, and a stray Ctrl-C during that compile kills engine init.
# So: let init finish the first time; if a fresh box crash-JITs, set
# VLLM_USE_FLASHINFER_SAMPLER=0 to fall back. setdefault → explicit env wins.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "1")

# ── Pipeline profile ─────────────────────────────────────────────────────────
# "local" = RTX 4090 24GB (4-bit QLoRA, batch 1, trimmed data — what we ran)
# "cloud" = H200/B200 (BF16 LoRA, big batch, full data — set PIPELINE_PROFILE=cloud)
# Drives SFT_HPARAMS below + data caps in src/data/rebuild_sft.py.
PIPELINE_PROFILE = os.environ.get("PIPELINE_PROFILE", "local")

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR    = PROJECT_DIR / "data"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

PUBLIC_JSONL     = DATA_DIR / "public.jsonl"
COMP_TRAIN_JSONL = DATA_DIR / "comp_train.jsonl"
COMP_VAL_JSONL   = DATA_DIR / "comp_val.jsonl"
SFT_TRAIN_JSONL  = DATA_DIR / "sft_train.jsonl"
GRPO_MIX_JSONL   = DATA_DIR / "grpo_mix.jsonl"

SFT_OUTPUT_DIR  = OUTPUTS_DIR / "sft_qwen3_math"
GRPO_OUTPUT_DIR = OUTPUTS_DIR / "grpo_v2_qwen3_math"

# ── Model ────────────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"

# ── xgrammar / structured outputs: intentionally NOT used ────────────────────
# We do NOT use xgrammar, guided decoding, regex constraints, or vLLM's
# reasoning_parser anywhere. Enabling them causes a CPU-bound per-step bottleneck
# at large batch (~103 tok/s aggregate, GPU/KV barely used) compared to normal
# decode throughput. We parse `</think>` ourselves (`_post_think` in
# score.py / rewards.py), so neither feature is needed for correctness.
# Do NOT reintroduce a BOXED_REGEX / StructuredOutputsParams / reasoning_parser.

# ── Sampling defaults (Qwen3-Thinking recommended, per official model card) ──
# Per Qwen3-4B model card "Best Practices" section:
#   "For thinking mode, use Temperature=0.6, TopP=0.95, TopK=20, MinP=0.
#    DO NOT use greedy decoding."
#
# presence_penalty: model card recommends 0-2 range "to reduce endless repetitions"
# but warns "using a higher value may occasionally result in language mixing and
# a slight decrease in model performance." Test sweep on val[:50]:
#   v1 (presence_penalty=0.0): 68% overall, MCQ 75%, free 63.3%
#   v2 (presence_penalty=1.0): 66% overall, MCQ 80% (+5), free 56.7% (-6.7)
#   v3 (presence_penalty=0.5): TBD — sweet-spot test
# Trying 0.5 as a midpoint to find the trade-off curve.
SAMPLING_DEFAULTS = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    # 0.0 preserves the proven-good behavior seen in our best eval result.
    # A pp sweep on the SFT-tuned distribution may re-tune this later.
    "presence_penalty": 0.0,
}

# ── SFT hyperparams ──────────────────────────────────────────────────────────
_SFT_COMMON = {
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
    "learning_rate": 2e-4,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.05,
    "num_train_epochs": 1,
}

if PIPELINE_PROFILE == "cloud":
    # H200 (141GB) / B200 (192GB): no quantization needed, big batch, full context.
    # 4B BF16 weights = 8GB → trivial. LoRA optimizer is small. DoRA back ON (no QDoRA
    # concern in BF16, and we have the speed budget for its magnitude compute). r=64 for capacity.
    # max_seq_length 16384: MEASURED full-seq max=15,263 on the real retrain set → 0 truncation;
    # 32,768 also drops 0 rows but reserves 2× KV/activation memory for nothing.
    SFT_HPARAMS = {
        **_SFT_COMMON,
        "max_seq_length": 16384,   # covers real full-seq max (15,263) → 0 truncation, ½ the memory of 32K
        "lora_r": 64,
        "lora_alpha": 64,
        "load_in_4bit": False,     # BF16 base (no quantization on a big GPU)
        "use_dora": True,          # canonical DoRA (BF16, not QDoRA) — quality bump
        # batch 8 + accum 2 = effective batch 16, but ~half the peak activation memory
        # of a literal batch-16 (gradient checkpointing is also ON in sft.py).
        # H200 141GB est @16384: ~10GB fixed + ~4GB/sample → batch 8 ≈ ~45GB headroom.
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 2,   # effective batch 16, memory-safe
    }
else:  # "local" — RTX 4090 24GB
    SFT_HPARAMS = {
        **_SFT_COMMON,
        # 4-bit frees ~6GB frozen-weight VRAM, enabling larger batch without VRAM spill.
        # Adapter remains full-precision; merged to BF16 for inference (precision unchanged).
        # QLoRA paper: NF4 matches 16-bit quality at this scale.
        "max_seq_length": 12288,   # balances truncation rate (~1%) vs VRAM; verified 13.4GB@10240
        "lora_r": 32,
        "lora_alpha": 32,
        "load_in_4bit": True,
        "use_dora": False,         # plain LoRA: QDoRA less tested + DoRA ~1.5-2x slower
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 8,
    }

# ── SFT eval-during-training settings ────────────────────────────────────────
# Inline cheap eval: model.generate() on a small fixed val sample, no vLLM,
# adds ~2-4 min per check via batched HF generate. Coarse but real-time signal.
SFT_EVAL = {
    "n_items": 5,            # how many val items per check
    "max_new_tokens": 3072,  # smaller than 8192 inference cap — faster eval
    "every_n_steps": 500,    # ~5 evals across a typical SFT run
    "seed": 42,              # fixed sample across evals for trajectory tracking
}

# ── GRPO hyperparams ─────────────────────────────────────────────────────────
GRPO_HPARAMS = {
    "max_seq_length": 19456,   # 16K standard: 3072 prompt + 16384 completion (real asst-trace max=14,976 → 0 truncation; prompts > 3072 DROPPED at build, never truncated)
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    # NOTE: DoRA is NOT supported by vLLM's LoRA serving path; the GRPO trainer
    # spins up vLLM for rollouts, so we keep DoRA off here. SFT (no vLLM) can
    # still use DoRA for a small quality bump.
    "use_dora": False,
    # 4 generations per prompt (was 8): halves rollout cost so the LR schedule can span far more
    # steps (e.g. --max-steps 1500). The 100-step flat run's real problems were the SCHEDULE (no
    # warmup + decay to 0 by step 100) and an under-scaled reward — not group size. Trade-off:
    # group-of-4 yields MORE all-right/all-wrong groups (zero variance) than 8 — watch
    # frac_reward_zero_std; if it climbs > ~0.6, bump back to 6.
    "num_generations": 4,
    # lora_r 32: matches SFT cloud capacity (r=64) at the scale where DoRA is off.
    # alpha tracks r for a neutral init scale.
    "lora_r": 32,
    "lora_alpha": 32,
    # max_prompt_length 3072: MEASURED prompts (v3, public+comp_train) p50=231, p90=535, p95=770,
    # p99=1632, max=4127 → 3072 covers p99 and nearly the whole tail (only the lone 4127 outlier
    # exceeds). TRL TRUNCATES (left-cuts) any prompt over this — we MUST NOT feed a truncated
    # question into a rollout, so the GRPO-build (#28) DROPS any prompt > max_prompt_length rather
    # than letting it truncate. v7 (demo-free, our prompt) is shorter than the v3 we measured, so
    # 3072 is safe with margin. 3072 + 16384 completion = 19456 max_seq.
    "max_prompt_length": 3072,
    # 16384 completion tokens: MEASURED correct-trace max=14,976 assistant tokens
    # (p99=13,463) → 16,384 lets every observed correct trace finish with headroom (0
    # truncation). A truncated rollout scores 0 on both correctness and format, biasing
    # the group against hard problems — so 16K is the lossless minimum, not a safe cut
    # point. ~2× the concurrency of 32K for free.
    # OOM DIAL-BACK (B200 colocate-vLLM): if OOM on rollout, reduce num_generations 8→6
    # BEFORE reducing completion length (below 16K starts truncating correct traces).
    "max_completion_length": 16384,
    "max_completion_tokens": 16384,
    "learning_rate": 5e-6,
    # LR-schedule fix (the 100-step run had ZERO warmup + linear-decay-to-0 by step 100 → a non-test).
    # warmup 10% then linear decay over --max-steps. Size --max-steps LONG (e.g. 1500) so LR stays
    # sustained; save every 50 and pick the best checkpoint by eval trend.
    "lr_scheduler_type": "linear",
    "warmup_ratio": 0.1,
    "weight_decay": 0.001,
    "per_device_train_batch_size": 1,
    # grad_accum 8: gives a 64-completion effective batch (1 device × 8 generations × 8 accum),
    # which provides stable advantage estimates without requiring large per-step VRAM.
    "gradient_accumulation_steps": 8,
    # 0.8 epochs: predictive GRPO scaling law (arXiv:2507.18014) — ~80% of one epoch
    # captures ~all reward gain; beyond risks compute waste + policy drift. Override with --max-steps.
    "num_train_epochs": 0.8,
}

# ── Inference defaults ───────────────────────────────────────────────────────
INFER_DEFAULTS = {
    # 16384 tokens: MEASURED correct-trace max=14,976 assistant tokens (p99=13,463;
    # src.data.trace_length_stats). 16,384 lets every observed correct trace finish with headroom
    # (no truncation → no missing \boxed{} → no auto-0). ~2× the vLLM concurrency of 32K.
    # → max_model_len = 16384 + 2048 = 18432 (runner floor).
    # This is the PRIMARY (pass-1) inference budget. Submission uses TWO-PASS (run_two_pass.sh):
    # 16K fast pass on all items, then a 32K deep retry on only items missing a \boxed{} — the
    # safety net for hard problems that may need longer than any training trace.
    "max_tokens": 16384,
    # Profile-aware: 0.88 on the local 24GB card (leaves room for the desktop); 0.94 on a
    # headless cloud H200 → more KV cache → higher vLLM concurrency for eval/two-pass/submission.
    "gpu_memory_utilization": 0.94 if PIPELINE_PROFILE == "cloud" else 0.88,
}

# ── Precision policy (BF16 is native for Qwen3-Thinking) ─────────────────────
# BF16 base across all three stages (inference, SFT, GRPO). QLoRA (NF4) is
# allowed by the rules, but BF16 fits within the local 24 GB budget and gives
# cleaner reasoning. The 4-bit path (local profile) quantizes only the frozen
# base weights; the LoRA adapter stays full-precision and is merged to BF16.
TORCH_DTYPE = "bfloat16"

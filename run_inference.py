"""
run_inference.py — SINGLE ENTRY POINT for the CSE151B Kaggle submission.

Calling `run_inference()` performs the whole pipeline LIVE, end-to-end:
  1. loads the designated base model `Qwen/Qwen3-4B-Thinking-2507` via vLLM (no fine-tune; weights
     auto-download from the HuggingFace Hub on first run),
  2. runs self-consistency inference on the private dataset (K=8 samples, prompt v6, temp 0.6,
     max_tokens 32768),
  3. applies all post-processing — the deterministic dedup-aware `gated` selector that votes over the
     K samples and submits a format-VALID representative trace (fixes the double-print / scatter /
     wrong-slot-count failures the grader silently zeroes),
  4. writes the final Kaggle CSV (`id,response`, full unedited trace per row).

Single GPU; no multi-GPU / sharding. The implementation reuses the project's tested modules under
`src/` (prompt v6 + gated selection); this file is the thin, reproducible entry point.

Full submission (B200 / big GPU):
    python run_inference.py --data data/private.jsonl --out submission.csv

Small-GPU smoke (e.g. RTX 4090, 24 GB — the local profile auto-uses gpu_mem 0.88 + low concurrency;
lower --max-num-seqs / --max-tokens further if you hit OOM):
    PIPELINE_PROFILE=local \
    python run_inference.py --data data/private.jsonl --out /tmp/smoke5.csv --limit 5 --max-num-seqs 2
  (on WSL prefix with: LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH)

From Python:
    from run_inference import run_inference
    run_inference("data/private.jsonl", "submission.csv")
"""

from src.inference.generate_submission import run_inference  # noqa: F401  (re-exported entry point)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Generate the Kaggle submission CSV end-to-end.")
    p.add_argument("--data", default="data/private.jsonl", help="private dataset jsonl")
    p.add_argument("--out", default="submission.csv", help="output Kaggle CSV (id,response)")
    p.add_argument("--limit", type=int, default=0, help=">0 = smoke on the first N questions")
    # Resource levers for small GPUs (defaults reproduce the submission method on a big GPU):
    p.add_argument("--k", type=int, default=8, help="self-consistency samples per question")
    p.add_argument("--max-tokens", type=int, default=32768, help="lower (e.g. 8192) to fit a small GPU")
    p.add_argument("--max-num-seqs", type=int, default=0,
                   help="0 = auto (256 cloud / KV-budget local); set 1-2 on a 24 GB card if OOM")
    args = p.parse_args()
    raise SystemExit(run_inference(args.data, args.out, k=args.k, max_tokens=args.max_tokens,
                                   max_num_seqs=args.max_num_seqs, limit=args.limit))

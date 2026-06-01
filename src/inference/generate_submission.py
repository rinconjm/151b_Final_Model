"""
generate_submission.py — THE single end-to-end script that produces the Kaggle submission CSV.

This is the self-contained, reproducible "how the submission was made": load the required model,
run self-consistency inference, select one answer per question, write `id,response`. The shipped
submission was produced by the 2-GPU sharded pipeline (`scripts/run_sc_submission.sh` →
`self_consistency.py` pure-output → `select_submission.py`); THIS script is the equivalent
single-GPU, single-command version for reproducibility / grading.

Method (all model-intrinsic, legal under the rules — no external APIs/tools at inference):
  1. Load `Qwen/Qwen3-4B-Thinking-2507` via vLLM (the competition-required model).
  2. Build the v6 prompt per question (MCQ → letter in \\boxed{}; free-form → \\boxed{}; multi-part
     → ONE \\boxed{a, b, c}). Both handled by src.prompts_v6.build_prompt.
  3. Generate K samples per question at temperature > 0 (self-consistency, Wang et al. 2022).
  4. SAVE THE RAW K samples to disk FIRST (the irreplaceable artifact; selection is re-derivable).
  5. SELECT one sample per question (default: deterministic dedup-aware `gated` selector via
     src.inference.format_gate — votes on the canonical answer, then submits a FORMAT-VALID
     representative trace, fixing the double-print / scatter / wrong-slot bugs that silently fail
     the grader) and emit its FULL unedited trace — so judger.py reproduces the voted answer.
  6. Write the Kaggle CSV: header `id,response`, every field quoted, full trace incl. thinking.

Config mirrors the locked submission settings (docs/locked_decisions.md): prompt v6, K=8,
max_tokens 32768, presence_penalty 0, `gated` selector (measured +4 over plain `majority` on the
200-Q matched public set; ≥ majority by construction — it only changes format-dead majority picks).

  # full submission (one GPU; slower than the 2-GPU sharded run but identical output policy):
  .venv/bin/python -m src.inference.generate_submission \
      --data data/private.jsonl --csv outputs/results/submission_base_sc8.csv
  # smoke first (lesson from a lost run — verify the path cheaply before the full spend):
  .venv/bin/python -m src.inference.generate_submission --data data/private.jsonl \
      --csv /tmp/smoke.csv --limit 4
"""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

from transformers import AutoTokenizer  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from src.config import INFER_DEFAULTS, MODEL_ID, PIPELINE_PROFILE, SAMPLING_DEFAULTS  # noqa: E402
from src.inference.format_gate import gated_index  # deterministic format-gated selector  # noqa: E402
from src.inference.sc_select import select  # grader-faithful selection (vLLM-free)  # noqa: E402
from src.prompts_v6 import build_prompt  # locked submission prompt  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=MODEL_ID, help="REQUIRED model (do not change for submission)")
    p.add_argument("--data", type=Path, required=True, help="dataset jsonl (e.g. data/private.jsonl)")
    p.add_argument("--csv", type=Path, required=True, help="output Kaggle CSV (id,response)")
    p.add_argument("--raw-out", type=Path, default=None,
                   help="where to save the raw K samples (default: alongside --csv as *.raw.jsonl)")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--selector", choices=("gated", "majority", "string", "length"), default="gated")
    p.add_argument("--max-tokens", type=int, default=32768)
    p.add_argument("--gpu-mem", type=float, default=INFER_DEFAULTS["gpu_memory_utilization"])
    p.add_argument("--max-num-seqs", type=int, default=0, help="0 = auto (256 cloud / KV-budget local)")
    p.add_argument("--limit", type=int, default=0, help=">0 = smoke on first N items")
    return p.parse_args()


def run_inference(data_path, out_csv, *, model=MODEL_ID, k=8, max_tokens=32768,
                  selector="gated", gpu_mem=None, max_num_seqs=0, raw_out=None, limit=0) -> int:
    """THE single end-to-end entry point: load the model → self-consistency inference on the dataset →
    apply post-processing (gated selection) → write the Kaggle `id,response` CSV. Generates LIVE
    (does not read any saved file). Returns 0 on success, 1 if any response came out empty.

    Single GPU (no tensor-parallel / sharding). Defaults mirror the locked submission settings:
    prompt v6 (src.prompts_v6.build_prompt), K=8, temp 0.6, max_tokens 32768, dedup-`gated` selector.
    """
    if k < 1:
        raise SystemExit("k must be >= 1")
    temp = SAMPLING_DEFAULTS["temperature"]
    if temp <= 0:
        raise SystemExit("self-consistency needs temperature > 0 (check SAMPLING_DEFAULTS)")
    out_csv = Path(out_csv)
    raw_out = Path(raw_out) if raw_out else out_csv.with_suffix(".raw.jsonl")
    gpu_mem = INFER_DEFAULTS["gpu_memory_utilization"] if gpu_mem is None else gpu_mem

    items = [json.loads(l) for l in open(data_path) if l.strip()]
    if limit:
        items = items[:limit]

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    if max_num_seqs:
        mns = max_num_seqs
    elif PIPELINE_PROFILE == "cloud":
        mns = 256
    else:
        mns = max(4, min(32, int(90_000 / max(max_tokens, 1))))

    print(f"[submission] model={model} k={k} maxtok={max_tokens} "
          f"selector={selector} temp={temp} N={len(items)}", flush=True)
    llm = LLM(model=model, dtype="bfloat16",
              max_model_len=max(max_tokens + 2048, 18432),
              gpu_memory_utilization=gpu_mem, max_num_seqs=mns,
              trust_remote_code=True, enable_prefix_caching=True, disable_log_stats=False)
    sp = SamplingParams(
        n=k, temperature=temp,
        top_p=SAMPLING_DEFAULTS["top_p"], top_k=SAMPLING_DEFAULTS["top_k"],
        min_p=SAMPLING_DEFAULTS.get("min_p", 0.0),
        presence_penalty=SAMPLING_DEFAULTS.get("presence_penalty", 0.0),
        max_tokens=max_tokens)

    prompts = [build_prompt(it, tokenizer) for it in items]
    outs = llm.generate(prompts, sp)

    # ── SAVE RAW FIRST (internal intermediate; the only irreplaceable artifact) ──────────────────
    raw_out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with open(raw_out, "w") as f:
        for item, out in zip(items, outs):
            row = {"id": item.get("id"), "is_mcq": bool(item.get("options")),
                   "gold": item.get("answer"), "samples": [{"text": o.text} for o in out.outputs]}
            rows.append(row)
            f.write(json.dumps(row) + "\n")
    print(f"[submission] raw K={k} saved → {raw_out} ({len(rows)} questions)", flush=True)

    # ── POST-PROCESS: select one trace per question and write the CSV ────────────────────────────
    n_empty = select_and_write(rows, items, out_csv, selector)
    print(f"[submission] wrote {len(rows)} rows → {out_csv}  "
          f"({'✅ no empties' if not n_empty else f'⚠️ {n_empty} EMPTY'})", flush=True)
    return 1 if n_empty else 0


def select_and_write(rows, items, out_csv, selector="gated") -> int:
    """Post-processing only (no GPU): pick one trace per question and write the `id,response` CSV.
    `gated` (default) = dedup-aware format-gated selection; submits the UNEDITED winning trace.
    Returns the number of empty responses. Factored out so it is unit-testable from a saved raw."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    n_empty = 0
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(["id", "response"])
        for item, r in zip(items, rows):
            texts = [s["text"] for s in r["samples"]]
            if selector == "gated":
                resp = texts[gated_index(r["samples"], item)]   # needs item for [ANS] slot-count
            else:
                resp = texts[select(texts, bool(r["is_mcq"]), selector)]
            if not resp.strip():
                n_empty += 1
            w.writerow([r["id"], resp])
    return n_empty


def main() -> int:
    args = parse_args()
    return run_inference(args.data, args.csv, model=args.model, k=args.k, max_tokens=args.max_tokens,
                         selector=args.selector, gpu_mem=args.gpu_mem, max_num_seqs=args.max_num_seqs,
                         raw_out=args.raw_out, limit=args.limit)


if __name__ == "__main__":
    raise SystemExit(main())

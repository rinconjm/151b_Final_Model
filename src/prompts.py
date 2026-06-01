"""
System prompts + chat-template formatting — Option B (minimal, production prompt).

Chosen after the base-model baseline showed our previous verbose v2 prompts
("Formula-One reasoning / Phase 1 / Phase 2 / 240 words") underperformed the
legacy starter notebook's simple ~40-word prompts by 7.5pt overall (24pt on
MCQ specifically). The 4B Qwen3-Thinking model over-indexes on verbose
instructions, producing exhaustive reasoning that blows the token budget.

Design principles (from analysis):
  - NO "you are an expert X" persona — research (Salewski et al. and follow-ups)
    shows it's neutral-to-negative for math tasks; the model over-indexes on
    persona signals instead of the task.
  - One idea per sentence; instructions short and direct.
  - Concrete \\boxed{...} format examples (not abstract placeholders).
  - Awareness of [ANS] notation (67% of free-form items use it).
  - For multi-part free-form: explicitly say "in the order they appear" since
    we observed mis-ordering in the baseline (id=21).

Older prompt versions preserved alongside this file for reference:
  - src/prompts_v1.py:        the original buggy run-on (no whitespace between
                               sentences due to Python implicit-concat)
  - src/prompts_v2_verbose.py: the "Formula-One / Phase 1 / Phase 2" verbose
                               variant that we replaced
"""

# ── Free-form math problems ──────────────────────────────────────────────────
# Uses the Qwen3-4B model card's recommended phrasing exactly:
#   "Math Problems: Include 'Please reason step by step, and put your final
#    answer within \boxed{}.' in the prompt."
# Plus our domain-specific [ANS] + multi-part hints.
SYSTEM_MATH = (
    "Please reason step by step, and put your final answer within \\boxed{}. "
    "Some problems use [ANS] to mark where each answer goes — provide all of them. "
    "For multiple answers, separate them by commas in the order they appear, "
    "e.g. \\boxed{3, 7}."
)

# ── Multiple choice ──────────────────────────────────────────────────────────
SYSTEM_MCQ = (
    "Read the problem and the answer choices, then select the best one. "
    "Output ONLY the letter of your chosen option inside \\boxed{}, "
    "e.g. \\boxed{C}."
)


def build_user_text(item: dict) -> str:
    """Render the user turn for a competition item dict (free-form or MCQ)."""
    options = item.get("options")
    if options:
        labels = [chr(65 + i) for i in range(len(options))]
        opts_text = "\n".join(f"{l}. {o.strip()}" for l, o in zip(labels, options))
        return f"{item['question']}\n\nOptions:\n{opts_text}"
    return item["question"]


def system_for(item: dict) -> str:
    return SYSTEM_MCQ if item.get("options") else SYSTEM_MATH


def build_messages(item: dict) -> list[dict]:
    return [
        {"role": "system", "content": system_for(item)},
        {"role": "user", "content": build_user_text(item)},
    ]


def build_prompt(item: dict, tokenizer) -> str:
    return tokenizer.apply_chat_template(
        build_messages(item),
        tokenize=False,
        add_generation_prompt=True,
    )

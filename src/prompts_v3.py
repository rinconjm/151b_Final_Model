"""
Prompt v3 — "unified-box forcing".

Motivation: post-SFT eval on public[:50] showed multi-part free-form scoring ~0
(23/24 items). Root cause is NOT capability — the model often gets every part
right — but FORMAT: it boxes each sub-answer inline ("a = \\boxed{3} and
b = \\boxed{-5}"), and the official grader's extract_all_boxed keeps only the
LAST CONTIGUOUS group, so it sees 1 answer vs gold's N → len-mismatch → auto-0
(judger.auto_judge line 670). The 'current' prompt's gentle "separate by commas"
hint (a single clause in the system message) doesn't override the thinking
model's natural part-by-part summarizing.

v3 makes the final-answer format an explicit, forceful instruction: exactly ONE
\\boxed{}, all parts comma-separated inside it, as the last thing in the response.
MCQ prompt is unchanged (MCQ scored fine at ~69%).

Wired as --prompt-version v3 in runner.py and src/inference/prompt_sweep.py.
"""

from src.prompts import build_user_text, SYSTEM_MCQ  # MCQ + user-turn rendering unchanged

SYSTEM_MATH = (
    "Please reason step by step inside your thinking. "
    "Then write your final answer as the very last thing in your response. "
    "Put ALL final answers inside ONE single \\boxed{}. "
    "If the problem has multiple parts or asks for several values, list them all "
    "inside that one box, separated by commas, in the exact order asked — "
    "for example \\boxed{3, 7, 12}. "
    "Do NOT write a separate \\boxed{} for each part; use exactly one box total. "
    "Some problems use [ANS] to mark where each answer goes — include every one "
    "inside the single box."
)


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

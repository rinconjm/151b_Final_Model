"""
Prompt v6 — v4 + the GRADER-MATCHED decimal rule.

v4 (best base prompt, 62% public) already forces ONE box, comma-separated, in the asked
order ([ANS]-aware). The ONLY thing it's missing is the decimal-precision rule that
dig_multipart showed is the dominant multi-part loss:

  judger.is_equal does `gold_value = round(float(gold), 6)` then relative tol 1e-8.
    • 2-3 decimals (0.33)          -> FAIL (the mass failure: model rounds, key wants ~6 dp)
    • EXACTLY 6 decimal places (0.333333) -> matches round(gold,6) -> PASS
    • exact forms (\\frac, \\pi, \\sqrt) -> parsed by sympy -> PASS

We deliberately DON'T copy v5's heavy "use exact fractions/π everywhere" push — base+v5
REGRESSED (60% vs v4 62%, multi 55%->47%) because it emitted more LaTeX the grader can't
parse. v6 is the MINIMAL delta: v4 verbatim + one decimal-precision sentence + a 6-dp
decimal in the demo. A/B base+v4 (62%) vs base+v6.
"""

from src.prompts import build_user_text, SYSTEM_MCQ
from src.prompts_v3 import SYSTEM_MATH as _V4_SYSTEM_MATH  # v4 reuses v3's forcing instruction

SYSTEM_MATH = _V4_SYSTEM_MATH + (
    " If an answer is exactly a fraction, a multiple of \\pi, or a \\sqrt expression, give it in "
    "that exact form — those match exactly. If you give a decimal instead, write it to SIX decimal "
    "places and never round to fewer (for example 0.333333, not 0.33) — the answer key is matched "
    "to ~8 significant figures, so 2 or 3 decimals are scored wrong."
)

# v4's compact 2-part demo, but the second part is now a NON-terminating decimal shown to
# six places — demonstrating the rule, not just stating it.
_EX_USER = (
    "A bag has 2 red and 4 blue balls. "
    "(a) How many balls are there in total? "
    "(b) What is the probability of drawing a red ball, as a decimal?"
)
_EX_ASSISTANT = (
    "<think>\nTotal = 2 + 4 = 6. P(red) = 2/6 = 1/3 = 0.333333... (give six decimals).\n</think>\n\n"
    "Total balls: 6. Probability of red: 0.333333.\n\\boxed{6, 0.333333}"
)


def system_for(item: dict) -> str:
    return SYSTEM_MCQ if item.get("options") else SYSTEM_MATH


def build_messages(item: dict) -> list[dict]:
    msgs = [{"role": "system", "content": system_for(item)}]
    if not item.get("options"):
        msgs += [
            {"role": "user", "content": _EX_USER},
            {"role": "assistant", "content": _EX_ASSISTANT},
        ]
    msgs.append({"role": "user", "content": build_user_text(item)})
    return msgs


def build_prompt(item: dict, tokenizer) -> str:
    return tokenizer.apply_chat_template(
        build_messages(item),
        tokenize=False,
        add_generation_prompt=True,
    )

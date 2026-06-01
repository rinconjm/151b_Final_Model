"""
sc_select — SINGLE vLLM-free source of truth for self-consistency selection & grading.

Imports ONLY ``src.grading_utils`` (no vLLM / torch), so it runs locally on a SAVED raw
self-consistency file. Used by:
  • ``select_submission`` — pick a winning trace per question → Kaggle CSV.
  • ``sc_passk``         — pass@1 / maj@k / oracle decomposition + selector bake-off.
The generator (``self_consistency.py``) is PURE OUTPUT and imports NOTHING from here.

Everything is grader-faithful (mirrors judger.py exactly):
  • answers come from POST-``</think>`` text (MCQ letter / last contiguous ``\\boxed`` group),
  • free-form atoms normalized via ``JUDGER.norm_math_str``,
  • clusters merge by exact string OR the grader's own ``JUDGER.is_equal`` equivalence,
  • per-sample correctness via ``JUDGER.auto_judge`` (free-form) / letter compare (MCQ).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.grading_utils import JUDGER, all_boxed, extract_letter, post_think  # noqa: E402


def answer_key(text: str, is_mcq: bool) -> str:
    """Grader-faithful normalized answer for ONE sample. ``""`` = abstain (no answer)."""
    pt = post_think(text)
    if is_mcq:
        return extract_letter(pt).strip().upper()
    atoms = all_boxed(pt)
    if not atoms:
        return ""
    out = []
    for a in atoms:
        try:
            out.append(JUDGER.norm_math_str(a))
        except Exception:
            out.append(a.strip())
    return ", ".join(out)


def cluster(keys, isequal: bool = True):
    """Group NON-EMPTY keys into equivalence clusters → list of index-lists.

    isequal=False → exact-string groups only.
    isequal=True  → additionally merge keys the grader calls equal (``JUDGER.is_equal``),
                    so e.g. ``1/2`` ≡ ``0.5`` ≡ ``\\frac12`` count as one cluster.
    """
    idx = [i for i, k in enumerate(keys) if k]
    clusters: list[list[int]] = []
    for i in idx:
        for cl in clusters:
            same = keys[i] == keys[cl[0]]
            if not same and isequal:
                try:
                    same = JUDGER.is_equal(keys[i], keys[cl[0]])
                except Exception:
                    same = False
            if same:
                cl.append(i)
                break
        else:
            clusters.append([i])
    return clusters


def select(sample_texts, is_mcq: bool, mode: str = "majority") -> int:
    """Return the INDEX of the winning sample under ``mode``.

    majority — largest ``is_equal`` cluster, uniform weight (grader-equivalence majority) [default]
    string   — largest EXACT-string cluster, uniform weight
    length   — ``is_equal`` clusters, weight 1/len(text) (favors concise-answer clusters)

    All samples abstain → return the longest sample (most content) as a last resort, so the
    submission is never empty.
    """
    keys = [answer_key(t, is_mcq) for t in sample_texts]
    idx = [i for i, k in enumerate(keys) if k]
    if not idx:
        return max(range(len(sample_texts)), key=lambda i: len(sample_texts[i])) if sample_texts else 0
    clusters = cluster(keys, isequal=(mode != "string"))

    def weight(i: int) -> float:
        if mode == "length":
            return 1.0 / max(len(sample_texts[i]), 1)
        return 1.0  # majority / string

    win = max(clusters, key=lambda cl: sum(weight(i) for i in cl))
    return win[0]


def is_correct(text: str, is_mcq: bool, gold) -> bool:
    """Is ONE sample's answer correct, exactly as the official grader would score it?

    Requires gold (returns False if gold is None). MCQ → letter compare; free-form →
    ``JUDGER.auto_judge`` (which auto-fails on a part-count mismatch, matching the grader).
    """
    if gold is None:
        return False
    if is_mcq:
        return extract_letter(post_think(text)) == str(gold).strip().upper()
    gold_list = gold if isinstance(gold, list) else [gold]
    try:
        return bool(JUDGER.auto_judge(pred=text, gold=gold_list, options=[[]] * len(gold_list)))
    except Exception:
        return False

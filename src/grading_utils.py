"""
Shared grading primitives — single authoritative home for all extraction and
scoring helpers that mirror the official grader (judger.py, READ-ONLY).

Every caller MUST:
  - pass POST-``</think>`` text to ``extract_letter`` (and callers of ``all_boxed``
    that want final-answer boxes only should slice via ``post_think`` first).
  - treat ``JUDGER`` as a shared read-only singleton (not thread-safe for parallel
    writes, but all current callers are single-threaded or read-only).

Import pattern::

    from src.grading_utils import (
        post_think, extract_letter, all_boxed, goldlist,
        tofloat_plain, tofloat_latex, JUDGER,
    )
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# judger.py lives at repo root — make sure it is importable regardless of cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from judger import Judger  # noqa: E402

# ---------------------------------------------------------------------------
# Shared singleton — all callers use the SAME instance (avoids re-importing
# the SymPy-heavy Judger repeatedly).
# ---------------------------------------------------------------------------

JUDGER: Judger = Judger(strict_extract=False)


# ---------------------------------------------------------------------------
# post_think
# ---------------------------------------------------------------------------

def post_think(text: str) -> str:
    """Return the text after the LAST ``</think>`` tag.

    This is the only region the official grader scores (judger.py:474-476).
    If no ``</think>`` is present the full text is returned unchanged (the
    grader then scores the whole text — usually a truncation / miss).

    Args:
        text: Raw model response (may contain a ``<think>…</think>`` block).

    Returns:
        Everything strictly after the last ``</think>``, or ``text`` if there
        is no ``</think>``.

    Note:
        Authoritative copy — all duplicate ``_post_think`` / ``post_think`` /
        ``final_section`` definitions across the codebase should import this.
        The ``audit_multipart.py`` local used the magic literal ``+8`` instead
        of ``+ len("</think>")``, which happens to equal 8 but is now replaced
        by this version.
    """
    i = text.rfind("</think>")
    return text[i + len("</think>"):] if i >= 0 else text


# ---------------------------------------------------------------------------
# extract_letter
# ---------------------------------------------------------------------------

def extract_letter(text: str) -> str:
    """Extract the MCQ answer letter from POST-``</think>`` text.

    Mirrors the official grader (judger.py / score.py extract_letter):
      1. First ``\\boxed{LETTER}`` in *text* (case-insensitive, returned upper).
      2. Fallback: last standalone capital letter word-boundary match.

    Args:
        text: Text to search — **callers MUST pass post-``</think>`` text**.
              Passing the full response (including ``<think>…</think>``) will
              credit an in-think exploratory ``\\boxed{X}`` over the real final
              answer, diverging from the private grader.

    Returns:
        A single uppercase letter, or ``""`` if nothing found.

    Note:
        Canonical copy — all callers should import from here rather than
        maintaining local duplicates. See also ``src/rewards.py:extract_letter``.
    """
    m = re.search(r"\\boxed\{([A-Za-z])\}", text)
    if m:
        return m.group(1).upper()
    matches = re.findall(r"\b([A-Z])\b", text.upper())
    return matches[-1] if matches else ""


# ---------------------------------------------------------------------------
# all_boxed
# ---------------------------------------------------------------------------

def all_boxed(text: str) -> list[str]:
    r"""Return all ``\boxed{...}`` contents, brace-balanced, stripped.

    Handles one or more levels of nested braces correctly (e.g.
    ``\boxed{\frac{5}{32}}`` → ``['\frac{5}{32}']``, not ``['\frac{5']``).

    Args:
        text: LaTeX / model-response text to scan.

    Returns:
        List of stripped inner contents of every ``\boxed{…}`` found, in
        document order.

    Note:
        Reconciles the ``.strip()`` divergence: this version strips each
        content (``rewards._all_boxed_balanced`` did not strip, while
        ``canonicalize_boxes._all_boxes`` did strip).  Stripping is correct
        for downstream comparisons.
    """
    out: list[str] = []
    i = 0
    needle = "\\boxed{"
    while True:
        j = text.find(needle, i)
        if j < 0:
            break
        start = j + len(needle)
        depth = 1
        k = start
        while k < len(text) and depth > 0:
            if text[k] == "{":
                depth += 1
            elif text[k] == "}":
                depth -= 1
            k += 1
        if depth == 0:
            out.append(text[start:k - 1].strip())
        i = k
    return out


# ---------------------------------------------------------------------------
# goldlist
# ---------------------------------------------------------------------------

def goldlist(row: dict) -> list:
    """Return the gold answer for *row* as a list.

    Args:
        row: Eval-JSONL row with a ``"gold"`` key whose value is either a
             list (multi-part) or a scalar (single answer / MCQ letter).

    Returns:
        The gold as a Python list (wrapping a scalar in a 1-element list if
        necessary).

    Note:
        Identical to the triplicated ``goldlist`` in ``dig_multipart.py``,
        ``analyze_sweep.py``, and ``lenient_ceiling.py``.
    """
    g = row["gold"]
    return g if isinstance(g, list) else [g]


# ---------------------------------------------------------------------------
# tofloat helpers — TWO intentionally separate functions
# ---------------------------------------------------------------------------

def tofloat_plain(s: str | object) -> float | None:
    """Best-effort float from a plain numeric string, stripping commas only.

    Pre-normalization expected: ``str(s)`` should already have had any LaTeX
    stripped (``\\frac``, ``\\sqrt``, etc. are NOT handled here).  This matches
    what ``failure_modes._to_float`` does: it strips ``","`` to handle
    thousands-separated numbers (e.g. ``"1,234"`` → 1234.0) and casts via
    ``float()``.

    Args:
        s: Value to convert.  Usually a bare numeric string or a gold atom
           that has already been ``norm_ans_str``'d.

    Returns:
        ``float`` on success, ``None`` on any error.
    """
    try:
        return float(str(s).replace(",", "").strip())
    except Exception:
        return None


def tofloat_latex(s: str | object) -> float | None:
    """Best-effort float from a LaTeX-adjacent numeric string.

    Pre-normalization expected: the string may still contain ``$``, ``\\%``,
    or literal ``%`` (e.g. a raw gold atom before ``norm_ans_str``).  This
    matches what ``dig_lenient.tofloat`` does: it strips those tokens before
    casting.

    Args:
        s: Value to convert.  Usually a raw gold atom from a JSONL row before
           any Judger normalization.

    Returns:
        ``float`` on success, ``None`` on any error.
    """
    try:
        return float(str(s).strip().strip("$").replace("\\%", "").replace("%", ""))
    except Exception:
        return None

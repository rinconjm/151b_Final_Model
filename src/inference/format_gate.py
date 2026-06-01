"""
format_gate — deterministic, grader-faithful pre-filter + escalation classifier (no model, no GPU).

Per the judge-selector spec (docs/judge_selector_spec.md):
  • format_check(text, item) — does ONE sample produce a grader-valid final answer? (post-</think>,
    last contiguous \\boxed group, correct atom count vs num_ans, valid MCQ letter, no scatter).
    STRICTER than the grader's fallback: a bare unboxed number does NOT pass (the spec distrusts fallbacks).
  • expected_slots(item) — num_ans from the question's [ANS] markers (==gold-part count 99% on public),
    else 1 (MCQ / single free-form).
  • classify(samples, item) — bucket the question (unanimous / split) + flag structurally suspicious, and
    decide needs_judge. The Qwen judge is escalated ONLY when needs_judge (split or suspicious), protecting
    the strong-consensus majority and keeping judge calls cheap.

Reuses the official judger primitives (JUDGER.extract_all_boxed / split_by_comma / extract_letter) so the
atom count and letter are exactly what the grader will see.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.grading_utils import JUDGER, extract_letter, post_think  # noqa: E402
from src.inference.sc_select import answer_key, cluster  # noqa: E402

_DEC_RE = re.compile(r"^-?\d+\.(\d+)$")          # a plain decimal → capture fractional digits
_EXACT_RE = re.compile(r"\\frac|\\sqrt|\\pi|/|\^")  # exact symbolic forms the grader prefers


def expected_slots(item: dict) -> int:
    """num_ans for this question. [ANS] markers are authoritative (==gold parts 99% on public);
    MCQ and marker-less free-form default to 1."""
    if item.get("options"):
        return 1
    n = str(item.get("question", "")).count("[ANS]")
    if n > 0:
        return n
    g = item.get("answer")
    if isinstance(g, list):
        return len(g)
    return 1


def format_check(text: str, item: dict) -> dict:
    """{valid, reason, extracted, n_atoms, scatter} — grader-faithful validity of ONE sample."""
    is_mcq = bool(item.get("options"))
    pt = post_think(text)
    if is_mcq:
        letter = extract_letter(pt).strip().upper()
        n_opts = len(item.get("options") or [])
        valid_letters = {chr(65 + i) for i in range(n_opts)} if n_opts else set("ABCDEFGH")
        ok = bool(letter) and (letter in valid_letters)
        return {"valid": ok, "reason": "" if ok else ("no_letter" if not letter else "bad_letter"),
                "extracted": letter, "n_atoms": 1 if ok else 0, "scatter": False}

    group = JUDGER.extract_all_boxed(pt)              # last CONTIGUOUS boxed group (grader's view)
    if not group:
        return {"valid": False, "reason": "no_boxed", "extracted": "", "n_atoms": 0, "scatter": False}
    all_boxes = JUDGER.extract_all_boxed(text)        # (post-think already inside extract_boxed_answer path)
    # scatter = more boxes exist in the answer region than the contiguous group kept by the grader
    pt_all = re.findall(r"\\boxed\{", pt)
    scatter = len(pt_all) > len(group)
    extracted = ", ".join(group) if len(group) > 1 else group[0]
    atoms = JUDGER.split_by_comma(extracted)
    n_atoms = len([a for a in atoms if str(a).strip() != ""])
    need = expected_slots(item)
    ok = (n_atoms == need) and not scatter
    reason = "" if ok else ("scatter" if scatter else f"atoms{n_atoms}!=slots{need}")
    return {"valid": ok, "reason": reason, "extracted": extracted, "n_atoms": n_atoms, "scatter": scatter}


def _canonical_atoms(atoms):
    """Collapse a cleanly-DOUBLED atom list [a,b,…,a,b,…] → [a,b,…]. This is the dominant grader-fatal
    bug: the model prints its boxed answer twice, so a 1-slot answer reads as 2 atoms (148.02,148.02)."""
    n = len(atoms)
    if n >= 2 and n % 2 == 0 and atoms[: n // 2] == atoms[n // 2:]:
        return atoms[: n // 2]
    return atoms


def _canon_key(text: str, is_mcq: bool) -> str:
    """Dedup-aware grader answer for VOTING: same as answer_key but collapses doubled answers, so a
    duplicated trace still votes for the answer it expresses. '' = abstain."""
    if is_mcq:
        return answer_key(text, True)
    group = JUDGER.extract_all_boxed(post_think(text))
    if not group:
        return ""
    extracted = ", ".join(group) if len(group) > 1 else group[0]
    atoms = [a for a in JUDGER.split_by_comma(extracted) if str(a).strip() != ""]
    atoms = _canonical_atoms(atoms)
    out = []
    for a in atoms:
        try:
            out.append(JUDGER.norm_math_str(a))
        except Exception:
            out.append(str(a).strip())
    return ", ".join(out)


def _precision_score(extracted: str) -> int:
    """Higher = prefer WITHIN a grader-equivalent cluster. Exact forms (frac/√/π) win; else total
    decimal digits (so 0.333333 beats 0.33). Used only to pick the representative trace, never to
    override the vote (blanket precision-preference was previously rejected)."""
    if _EXACT_RE.search(extracted or ""):
        return 1000
    return sum(len(m) for m in re.findall(r"\.(\d+)", extracted or ""))


def _best_in_cluster(cl, gates, texts) -> int:
    """The trace to actually SUBMIT for a cluster: format-VALID first, then highest precision
    (exact / more digits), then the shortest. Shared by gated_index and canon_candidates so the
    deterministic default and the judge's per-candidate trace are picked the SAME way."""
    valids = [i for i in cl if gates[i]["valid"]] or cl
    return max(valids, key=lambda i: (_precision_score(gates[i]["extracted"]), -len(texts[i])))


def gated_index(samples, item: dict) -> int:
    """DETERMINISTIC dedup-aware format-gated selection — NO model call.
      1. Vote across ALL 8 on the DEDUP-AWARE canonical answer (so a double-printed trace still votes).
      2. Winning answer = the most-voted canonical cluster THAT HAS a format-valid trace (else most-voted).
      3. Submit the winning cluster's best representative: format-VALID first, then highest precision
         (exact / more digits), then the shortest trace.
    Fixes the double-print bug (148.02,148.02→148.02) while preserving a genuine valid majority, and
    never picks a no-box/scatter trace when a valid one of the same answer exists. Longest as last resort."""
    texts = [s.get("text", "") for s in samples]
    if not texts:
        return 0
    is_mcq = bool(item.get("options"))
    gates = [format_check(t, item) for t in texts]
    ckeys = [_canon_key(t, is_mcq) for t in texts]
    clusters = cluster(ckeys, isequal=True)                 # canonical vote over ALL samples
    if not clusters:                                        # everyone abstained → longest
        return max(range(len(texts)), key=lambda i: len(texts[i]))
    valid_clusters = [cl for cl in clusters if any(gates[i]["valid"] for i in cl)]
    pool = valid_clusters if valid_clusters else clusters
    win = max(pool, key=len)                                # consensus (prefer one with a valid trace)
    return _best_in_cluster(win, gates, texts)


def canon_candidates(samples, item: dict):
    """Dedup-aware distinct candidates for the JUDGE to choose among. Clusters on the canonical
    (dedup) answer — so a double-printed trace and its clean twin are ONE candidate — ranks by
    cluster size desc (ties → first occurrence) so candidate[0] is the plurality, and represents
    each candidate by its gated-best trace (format-valid > exact/precise > short). Abstainers
    (empty key) excluded. Empty list = every sample abstained.
        {"key": <canonical answer>, "rep_idx": <sample idx to submit>, "size": n, "valid": bool}"""
    texts = [s.get("text", "") for s in samples]
    is_mcq = bool(item.get("options"))
    gates = [format_check(t, item) for t in texts]
    ckeys = [_canon_key(t, is_mcq) for t in texts]
    clusters = cluster(ckeys, isequal=True)
    ranked = sorted(clusters, key=lambda cl: (-len(cl), min(cl)))
    out = []
    for cl in ranked:
        rep = _best_in_cluster(cl, gates, texts)
        out.append({"key": ckeys[rep] or ckeys[cl[0]], "rep_idx": rep,
                    "size": len(cl), "valid": gates[rep]["valid"]})
    return out


def _is_rounded_decimal(s: str) -> bool:
    m = _DEC_RE.match(str(s).strip())
    return bool(m) and len(m.group(1)) <= 3       # 2–3 dp → grader-fatal rounding risk


def classify(samples, item: dict) -> dict:
    """Bucket the question and decide escalation. Returns:
       {bucket: 'unanimous'|'split', needs_judge: bool, triggers: [...], maj_idx, gates: [...]}"""
    is_mcq = bool(item.get("options"))
    texts = [s.get("text", "") for s in samples]
    gates = [format_check(t, item) for t in texts]
    keys = [answer_key(t, is_mcq) for t in texts]
    clusters = cluster(keys, isequal=True)
    distinct = len(clusters)

    triggers = []
    if distinct != 1:
        triggers.append("split")
    if not clusters:
        triggers.append("all_abstain")
        return {"bucket": "split", "needs_judge": True, "triggers": triggers, "maj_idx": 0, "gates": gates}

    win = max(clusters, key=len)
    maj_idx = win[0]
    if len(win) < len(texts) / 2:
        triggers.append("low_majority")
    if not gates[maj_idx]["valid"]:
        triggers.append("majority_invalid")
    if keys[maj_idx] == "":
        triggers.append("majority_abstain")
    if not is_mcq:
        valid_atoms = [g["n_atoms"] for g in gates if g["valid"]]
        if valid_atoms and max(valid_atoms) > gates[maj_idx]["n_atoms"]:
            triggers.append("atom_deficit")
        # precision: majority is a rounded short decimal while a valid candidate is exact/more-precise
        if _is_rounded_decimal(gates[maj_idx]["extracted"]):
            for g in gates:
                if g["valid"] and (_EXACT_RE.search(g["extracted"]) or
                                   (_DEC_RE.match(g["extracted"]) and not _is_rounded_decimal(g["extracted"]))):
                    triggers.append("precision")
                    break

    bucket = "unanimous" if distinct == 1 else "split"
    needs_judge = bool(triggers)
    return {"bucket": bucket, "needs_judge": needs_judge, "triggers": triggers,
            "maj_idx": maj_idx, "gates": gates}

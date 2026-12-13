"""Rule-based scoring for MMMU (multiple choice) and MathVista (multi_choice / integer / float).

Each scorer takes a model response and the item fields and returns dict(pred, correct).
Library module, used by the metrics stage of reform.eval.evaluate.
"""
import re

LETTERS = "ABCDEFGHIJ"


# Extract a choice letter from a free-form response
def extract_letter(text, n_options):
    valid = LETTERS[:n_options]
    t = (text or "").strip()
    pats = [rf"(?:answer|option|choice)\s*(?:is|:)?\s*\(?\**([{valid}])\**\)?\b",
            rf"^\(?([{valid}])\)?(?:[.):\s]|$)",
            rf"\(([{valid}])\)",
            rf"\b([{valid}])[.)]\s",
            rf"\b([{valid}])\b\s*$"]
    for p in pats:
        m = re.findall(p, t, flags=re.I | re.M)
        if m:
            return m[-1].upper() if p != pats[1] else m[0].upper()
    m = re.findall(rf"\b([{valid}])\b", t)
    return m[-1] if m else None


# Score an MMMU multiple-choice item
def score_mmmu(text, options, answer):
    letter = extract_letter(text, len(options))
    if letter is None:
        low = (text or "").lower()
        hits = [LETTERS[i] for i, o in enumerate(options) if str(o).lower() in low]
        letter = hits[0] if len(hits) == 1 else None
    return dict(pred=letter, correct=letter == answer)


def _num(s):
    s = s.replace(",", "")
    m = re.findall(r"-?\d+(?:\.\d+)?", s)
    return m


# Score a MathVista item (multi_choice: choice text; integer/float: number with precision)
def score_mathvista(text, question_type, answer_type, answer, choices=None, precision=None):
    t = text or ""
    if question_type == "multi_choice":
        choices = list(choices) if choices is not None else []
        letter = extract_letter(t, len(choices))
        pred = choices[LETTERS.index(letter)] if letter and LETTERS.index(letter) < len(choices) else None
        if pred is None:
            hits = [c for c in choices if str(c) and str(c) in t]
            pred = hits[-1] if len(hits) == 1 else None
        return dict(pred=pred, correct=pred is not None and str(pred).strip() == str(answer).strip())
    nums = _num(t)
    if not nums:
        return dict(pred=None, correct=False)
    v = nums[-1]
    try:
        if answer_type == "integer":
            ok = int(round(float(v))) == int(float(answer)) and abs(float(v) - round(float(v))) < 1e-6
        else:
            p = int(float(precision)) if precision not in (None, "nan") and str(precision) != "nan" else 1
            ok = round(float(v), p) == round(float(answer), p)
    except Exception:
        ok = False
    return dict(pred=v, correct=bool(ok))

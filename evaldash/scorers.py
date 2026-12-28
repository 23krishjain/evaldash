"""Scoring rules, kept deliberately simple and inspectable.

Two metrics for the arithmetic set:

  final_number_correct  the last number in the model's output equals the gold
                        answer. This is the one that matters, and it is what a
                        reader can check by eye against the recorded output.
  format_ok             the output contains an "Answer:" line at all. A model
                        that reasons correctly but never states an answer is a
                        different failure from one that states the wrong number,
                        and the dashboard should not blur them.

No judge model is involved anywhere, so no score depends on another model's
opinion. That is a limit as much as a virtue: this only works because the task
has one exact answer.
"""
import re

NUMBER = re.compile(r'-?\d[\d,]*(?:\.\d+)?')
ANSWER_LINE = re.compile(r'answer\s*[:\-]', re.IGNORECASE)


def numbers_in(text):
    """Every number in the text, as floats, in order of appearance."""
    out = []
    for raw in NUMBER.findall(text or ''):
        try:
            out.append(float(raw.replace(',', '')))
        except ValueError:
            continue
    return out


def final_number(text):
    """The last number the model wrote, or None when it wrote none."""
    found = numbers_in(text)
    return found[-1] if found else None


def format_ok(text):
    return bool(ANSWER_LINE.search(text or ''))


def score_one(output, gold):
    """Score a single output against an integer gold answer."""
    got = final_number(output)
    return {'final_number': got,
            'final_number_correct': got is not None and abs(got - gold) < 1e-9,
            'format_ok': format_ok(output)}


def summarise(records):
    """Aggregate per-item scores. Rates are over all items, not over parsed ones."""
    total = len(records)
    correct = sum(1 for r in records if r['score']['final_number_correct'])
    formatted = sum(1 for r in records if r['score']['format_ok'])
    return {'items': total,
            'final_number_correct': correct,
            'final_number_accuracy': round(correct / total, 4) if total else 0.0,
            'format_ok': formatted,
            'format_rate': round(formatted / total, 4) if total else 0.0}

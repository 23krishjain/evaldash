"""Scoring rules, kept deliberately simple and inspectable.

One metric per task type, plus the same format check for both:

  final_number_correct  (number) the last number in the output equals the gold
                        answer. This is what a reader can check by eye against
                        the recorded output.
  choice_correct        (choice) the letter the model chose is the gold letter.
  format_ok             the output contains an "Answer:" line at all. A model
                        that reasons correctly but never states an answer is a
                        different failure from one that states the wrong one,
                        and the dashboard should not blur them.

No judge model is involved anywhere, so no score depends on another model's
opinion. That is a limit as much as a virtue: this only works because the task
has one exact answer.
"""
import re

NUMBER = re.compile(r'-?\d[\d,]*(?:\.\d+)?')
ANSWER_LINE = re.compile(r'answer\s*[:\-]', re.IGNORECASE)
CHOICE = re.compile(r'\b([A-F])\b')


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


def choice_from_output(text):
    """The letter the model settled on: after 'Answer:' if present, else the last
    standalone capital letter it wrote."""
    text = text or ''
    line = ANSWER_LINE.search(text)
    if line:
        after = CHOICE.search(text[line.end():])
        if after:
            return after.group(1)
    found = CHOICE.findall(text)
    return found[-1] if found else None


def score_choice(output, gold_letter):
    """Score a single output against a gold option letter."""
    got = choice_from_output(output)
    return {'choice': got,
            'choice_correct': got is not None and got == gold_letter.upper(),
            'format_ok': format_ok(output)}


def score_one_any(output, gold, task='number'):
    return score_choice(output, gold) if task == 'choice' else score_one(output, gold)


def summarise(records, task='number'):
    """Aggregate per-item scores. Rates are over all items, not over parsed ones."""
    total = len(records)
    key = 'choice_correct' if task == 'choice' else 'final_number_correct'
    correct = sum(1 for r in records if r['score'].get(key))
    formatted = sum(1 for r in records if r['score']['format_ok'])
    summary = {'task': task,
               'items': total,
               'correct': correct,
               'accuracy': round(correct / total, 4) if total else 0.0,
               'format_ok': formatted,
               'format_rate': round(formatted / total, 4) if total else 0.0}
    if task == 'choice':
        summary['choice_correct'] = correct
        summary['choice_accuracy'] = summary['accuracy']
    else:
        summary['final_number_correct'] = correct
        summary['final_number_accuracy'] = summary['accuracy']
    return summary

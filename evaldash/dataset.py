"""Dataset loading and validation.

A dataset is JSONL, one object per line. Two task types share the format:

  number  {"id", "question", "answer": 16}
          a word problem with an integer answer, scored by the last number the
          model wrote.

  choice  {"id", "question", "options": ["...", "...", "...", "..."], "answer": "C"}
          a multiple-choice question, scored by the letter the model chose. The
          answer is a capital letter and must name one of the options.

Both are exact-match, so neither needs a judge model. Rows without "options"
are number rows, which keeps the arithmetic sets working unchanged.
"""
import json
from pathlib import Path

LETTERS = 'ABCDEF'


def _check_options(row, number):
    options = row['options']
    if not isinstance(options, list) or len(options) < 2:
        raise ValueError('line %d needs at least two options' % number)
    if len(options) > len(LETTERS):
        raise ValueError('line %d has more options than letters' % number)
    for option in options:
        if not isinstance(option, str) or not option.strip():
            raise ValueError('line %d has an empty option' % number)
    answer = row['answer']
    if not isinstance(answer, str) or answer.strip().upper() not in LETTERS[:len(options)]:
        raise ValueError('line %d answer must be a letter from %s'
                         % (number, LETTERS[:len(options)]))
    return [option.strip() for option in options], answer.strip().upper()


def load(path):
    """Read and validate a JSONL dataset. Raises ValueError on the first bad row."""
    rows, seen = [], set()
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError('line %d is not valid JSON' % number) from exc
        if not isinstance(row, dict):
            raise ValueError('line %d is not a JSON object' % number)
        missing = {'id', 'question', 'answer'} - set(row)
        if missing:
            raise ValueError('line %d is missing %s' % (number, ', '.join(sorted(missing))))
        if not isinstance(row['id'], str) or not row['id']:
            raise ValueError('line %d has an empty id' % number)
        if row['id'] in seen:
            raise ValueError('duplicate id %r' % row['id'])
        if not isinstance(row['question'], str) or not row['question'].strip():
            raise ValueError('line %d has an empty question' % number)
        seen.add(row['id'])
        if 'options' in row:
            options, answer = _check_options(row, number)
            rows.append({'id': row['id'], 'question': row['question'].strip(),
                         'options': options, 'answer': answer})
        else:
            if type(row['answer']) is not int:
                raise ValueError('line %d has a non-integer answer' % number)
            rows.append({'id': row['id'], 'question': row['question'].strip(),
                         'answer': row['answer']})
    if not rows:
        raise ValueError('dataset is empty')
    kinds = {('choice' if 'options' in row else 'number') for row in rows}
    if len(kinds) > 1:
        raise ValueError('dataset mixes number and choice rows')
    return rows


def task_of(rows):
    """'choice' when the rows carry options, otherwise 'number'."""
    return 'choice' if rows and 'options' in rows[0] else 'number'

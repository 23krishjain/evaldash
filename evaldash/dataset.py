"""Dataset loading and validation.

A dataset is JSONL, one object per line: {"id", "question", "answer"}. The
answer is an integer for the arithmetic set, so scoring is exact and needs no
judge model: either the number matches or it does not.
"""
import json
from pathlib import Path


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
        if type(row['answer']) is not int:
            raise ValueError('line %d has a non-integer answer' % number)
        seen.add(row['id'])
        rows.append({'id': row['id'], 'question': row['question'].strip(),
                     'answer': row['answer']})
    if not rows:
        raise ValueError('dataset is empty')
    return rows

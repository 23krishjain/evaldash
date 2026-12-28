"""Run a dataset through a generator and record everything needed to audit it.

A run is a JSON document: what model, what settings, when, which dataset by
content hash, and one record per item holding the prompt, the raw output, the
extracted answer and the score. The dashboard renders that document and nothing
else, so a number on the page always has an output behind it.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from . import scorers

PROMPT = ('Solve the problem. Reply with one short line of working, then a final line '
          'that says exactly: Answer: <number>')


def dataset_digest(rows):
    payload = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(payload).hexdigest()


def build_prompt(question):
    return PROMPT + '\n\n' + question


def run(rows, generate, *, model, settings=None, dataset_name='', max_new_tokens=96,
        progress=None):
    """generate(prompt) -> str. Returns the run document; it never raises on a bad output."""
    if not callable(generate):
        raise ValueError('generate must be callable')
    records = []
    for index, row in enumerate(rows, 1):
        prompt = build_prompt(row['question'])
        output = generate(prompt)
        if not isinstance(output, str):
            raise ValueError('generate must return a string')
        records.append({'id': row['id'], 'question': row['question'], 'prompt': prompt,
                        'gold': row['answer'], 'output': output,
                        'score': scorers.score_one(output, row['answer'])})
        if progress is not None:
            progress(index, len(rows))
    return {'model': model,
            'settings': dict(settings or {}, max_new_tokens=max_new_tokens),
            'dataset': {'name': dataset_name, 'sha256': dataset_digest(rows),
                        'items': len(rows)},
            'created_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'prompt_template': PROMPT,
            'summary': scorers.summarise(records),
            'records': records}


def save(document, path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, indent=1) + '\n')
    return target


def load(path):
    return json.loads(Path(path).read_text())

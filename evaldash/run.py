"""Run a dataset through a generator and record everything needed to audit it.

A run is a JSON document: what model, what settings, when, which dataset by
content hash, and one record per item holding the prompt, the raw output, the
extracted answer and the score. The dashboard renders that document and nothing
else, so a number on the page always has an output behind it.

A run is saved after every item, so a long eval on a slow CPU survives an
interruption and can be picked up again with `resume`.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from . import scorers

PROMPT = ('Solve the problem. Reply with one short line of working, then a final line '
          'that says exactly: Answer: <number>')

CHOICE_PROMPT = ('Choose the correct option. Reply with one short line of reasoning, then a '
                 'final line that says exactly: Answer: <letter>')

# The same task with no room to ramble. Comparing the two separates a model that
# cannot answer from one that cannot follow the instruction.
CHOICE_PROMPT_TERSE = ('Answer the multiple-choice question. Reply with exactly one line and '
                       'nothing else: Answer: <letter>')

PROMPT_STYLES = {'default': CHOICE_PROMPT, 'terse': CHOICE_PROMPT_TERSE}


def dataset_digest(rows):
    payload = json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(payload).hexdigest()


def prompt_template(task='number', style='default'):
    if task != 'choice':
        return PROMPT
    try:
        return PROMPT_STYLES[style]
    except KeyError:
        raise ValueError('unknown prompt style %r; choose from %s'
                         % (style, ', '.join(sorted(PROMPT_STYLES)))) from None


def build_prompt(question, options=None, style='default'):
    if options is None:
        return PROMPT + '\n\n' + question
    from .dataset import LETTERS
    lines = ['%s. %s' % (LETTERS[index], option) for index, option in enumerate(options)]
    return (prompt_template('choice', style) + '\n\n' + question + '\n' + '\n'.join(lines))


def _record(row, generate, task='number', style='default'):
    prompt = build_prompt(row['question'], row.get('options'), style)
    output = generate(prompt)
    if not isinstance(output, str):
        raise ValueError('generate must return a string')
    record = {'id': row['id'], 'question': row['question'], 'prompt': prompt,
              'gold': row['answer'], 'output': output,
              'score': scorers.score_one_any(output, row['answer'], task)}
    if row.get('options'):
        record['options'] = list(row['options'])
    seconds = getattr(generate, 'last_seconds', None)
    if isinstance(seconds, (int, float)):
        record['seconds'] = round(float(seconds), 3)
    return record


def mean_seconds(records):
    """Mean time per item across every record that timed itself, or None.

    Per-item times are kept on the records so a run that was resumed still
    reports the whole run's mean rather than the last stretch's.
    """
    times = [record['seconds'] for record in records if 'seconds' in record]
    if not times or len(times) != len(records):
        return None
    return round(sum(times) / len(times), 3)


def document(rows, records, *, model, settings=None, dataset_name='', max_new_tokens=96,
             created_at=None, prompt_style='default'):
    """Assemble a run document from records; the summary is recomputed, never stored."""
    from .dataset import task_of
    settings = dict(settings or {})
    mean = mean_seconds(records)
    if mean is not None:
        settings['mean_seconds_per_item'] = mean
    task = task_of(rows)
    return {'task': task,
            'complete': len(records) == len(rows),
            'model': model,
            'settings': dict(settings, max_new_tokens=max_new_tokens),
            'dataset': {'name': dataset_name, 'sha256': dataset_digest(rows),
                        'items': len(rows)},
            'created_at': created_at or datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'prompt_template': prompt_template(task, prompt_style),
            'summary': scorers.summarise(records, task),
            'records': records}


def run(rows, generate, *, model, settings=None, dataset_name='', max_new_tokens=96,
        progress=None, on_records=None, prompt_style='default'):
    """generate(prompt) -> str. Returns the run document; it never raises on a bad output.

    `on_records` receives the records recorded so far after every item, so a
    caller can save a document as the run goes.
    """
    if not callable(generate):
        raise ValueError('generate must be callable')
    from .dataset import task_of
    task = task_of(rows)
    records = []
    for index, row in enumerate(rows, 1):
        records.append(_record(row, generate, task, prompt_style))
        if progress is not None:
            progress(index, len(rows))
        if on_records is not None:
            on_records(list(records))
    return document(rows, records, model=model, settings=settings,
                    dataset_name=dataset_name, max_new_tokens=max_new_tokens,
                    prompt_style=prompt_style)


def resume(previous, rows, generate, *, progress=None, on_records=None, prompt_style='default'):
    """Continue a partly recorded run, keeping the records it already has.

    Records are reordered to match the dataset, so an interrupted run and an
    uninterrupted one produce the same document.
    """
    if not callable(generate):
        raise ValueError('generate must be callable')
    from .dataset import task_of
    task = task_of(rows)
    kept = {record['id']: record for record in previous['records']}
    unknown = set(kept) - {row['id'] for row in rows}
    if unknown:
        raise ValueError('the saved run has records this dataset does not: %s'
                         % ', '.join(sorted(unknown)[:3]))
    done = len(kept)
    for row in rows:
        if row['id'] in kept:
            continue
        kept[row['id']] = _record(row, generate, task, prompt_style)
        done += 1
        if progress is not None:
            progress(done, len(rows))
        if on_records is not None:
            on_records([kept[row['id']] for row in rows if row['id'] in kept])
    records = [kept[row['id']] for row in rows if row['id'] in kept]
    return document(rows, records, model=previous['model'],
                    settings={k: v for k, v in previous.get('settings', {}).items()
                              if k != 'max_new_tokens'},
                    dataset_name=previous['dataset']['name'],
                    max_new_tokens=previous.get('settings', {}).get('max_new_tokens', 96),
                    created_at=previous['created_at'], prompt_style=prompt_style)


def save(document, path):
    """Write the document atomically, so a kill mid-run cannot leave half a file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.tmp')
    temporary.write_text(json.dumps(document, indent=1) + '\n')
    temporary.replace(target)
    return target


def load(path):
    return json.loads(Path(path).read_text())

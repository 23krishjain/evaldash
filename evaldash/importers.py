"""Bring a public dataset in without rewriting it by hand.

The only dataset shipped so far was written by me, which makes it a smoke test
and nothing more. This module turns a public benchmark file into the same
{id, question, answer} rows the runner already understands, so a published
number can come from data nobody on this side wrote.

Selection is by content hash, not by a random seed or by row order: the same
source file always yields the same subset, on any Python version, and a reader
can recompute the subset from the file and the rule.
"""
import hashlib
import json
from pathlib import Path


def _hash_order(question):
    return hashlib.sha256(question.encode('utf-8')).hexdigest()


def parse_gsm8k_answer(answer):
    """GSM8K keeps the final number after '####'. Return it as an int."""
    if '####' not in answer:
        raise ValueError('answer has no #### final line: %r' % answer[:60])
    tail = answer.rsplit('####', 1)[1].strip().replace(',', '')
    try:
        return int(tail)
    except ValueError as exc:
        raise ValueError('final answer is not an integer: %r' % tail[:40]) from exc


def from_gsm8k(path, count=20):
    """Read an openai/grade-school-math JSONL file and return `count` rows."""
    if count < 1:
        raise ValueError('count must be at least 1')
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError('line %d is not valid JSON' % number) from exc
        question = item.get('question')
        answer = item.get('answer')
        if not isinstance(question, str) or not question.strip():
            raise ValueError('line %d has no question' % number)
        if not isinstance(answer, str):
            raise ValueError('line %d has no answer text' % number)
        rows.append({'question': question.strip(),
                     'answer': parse_gsm8k_answer(answer)})
    if len(rows) < count:
        raise ValueError('asked for %d items, the file has %d' % (count, len(rows)))
    rows.sort(key=lambda row: _hash_order(row['question']))
    selected = rows[:count]
    return [{'id': 'gsm8k-test-%02d' % (index + 1),
             'question': row['question'], 'answer': row['answer']}
            for index, row in enumerate(selected)]


def write_jsonl(rows, path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('\n'.join(json.dumps(row, ensure_ascii=False) for row in rows) + '\n')
    return target


def provenance(source_path, rows_path, count, license_name):
    """The facts a reader needs to rebuild this subset themselves."""
    source = Path(source_path).read_bytes()
    rows = Path(rows_path).read_bytes()
    return {'source': 'https://github.com/openai/grade-school-math (test split, JSONL)',
            'license': license_name,
            'source_sha256': hashlib.sha256(source).hexdigest(),
            'source_items': source.count(b'\n'),
            'selection': 'items sorted by sha256(question), first %d kept' % count,
            'subset_items': count,
            'subset_sha256': hashlib.sha256(rows).hexdigest()}

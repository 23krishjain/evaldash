"""Render a run document as a static page.

No JavaScript, no external assets, no framework: the page is the run. Every
number in the summary is computed from the records below it on the same page,
and every record shows the model's raw output next to the gold answer, so a
reader can check the score without trusting the code that produced it.
"""
import html
from pathlib import Path

STYLE = """body{font-family:system-ui,sans-serif;max-width:60rem;margin:2rem auto;padding:0 1rem;color:#111}
h1{font-size:1.6rem;margin-bottom:.2rem}h2{font-size:1.2rem;margin-top:2rem}
.muted{color:#555}.big{font-size:2.2rem;font-weight:600;margin:.4rem 0}
table{border-collapse:collapse;width:100%;margin-top:1rem;font-size:.9rem}
th,td{border-bottom:1px solid #ddd;padding:.45rem;text-align:left;vertical-align:top}
th{background:#f6f6f6;font-weight:600}
td.num{white-space:nowrap}
.ok{color:#0a6b2e;font-weight:600}.bad{color:#a11616;font-weight:600}
pre{white-space:pre-wrap;margin:0;font-family:ui-monospace,monospace;font-size:.85rem}
dl{display:grid;grid-template-columns:max-content 1fr;gap:.2rem 1rem;font-size:.9rem}
dt{color:#555}
.framing{border-left:4px solid #111;padding:.5rem 0 .5rem .9rem;margin:1rem 0;max-width:48rem}"""


FRAMING = ('This is a harness, not a leaderboard. It runs one small model on a CPU with no '
           'paid API, on %s, and what it demonstrates is the pipeline from dataset through '
           'run to per-item outputs to a score anyone can recompute. The numbers below are '
           "that pipeline's output on these datasets, not claims about model quality.")


def _pct(value):
    return '%.1f%%' % (100 * value)


def _correct(summary):
    """Right answers, whatever the task calls them. Older run files only have
    the final_number_* names."""
    for key in ('correct', 'final_number_correct', 'choice_correct'):
        if key in summary:
            return summary[key]
    return 0


def _accuracy(summary):
    for key in ('accuracy', 'final_number_accuracy', 'choice_accuracy'):
        if key in summary:
            return summary[key]
    return 0.0


def _task(document):
    if document.get('task'):
        return document['task']
    return 'choice' if document['records'] and 'options' in document['records'][0] else 'number'


def _slug(path):
    return Path(path).stem


def render(document, index_href=None):
    """Return the HTML page for one run document."""
    summary = document['summary']
    dataset = document['dataset']
    settings = document.get('settings', {})
    esc = html.escape

    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
             '<title>evaldash: %s</title>' % esc(document['model']),
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             '<style>%s</style></head><body>' % STYLE,
             '<h1>evaldash</h1>',
             '<p class="muted"><a href="%s">all runs</a></p>' % (index_href or 'index.html'),
             '<p class="framing">This is a harness, not a leaderboard. It runs one small '
             'model on a CPU with no paid API, on a %d-item set written as a smoke test, and '
             'what it demonstrates is the pipeline from dataset through run to per-item '
             'outputs to a score anyone can recompute. The number below is that pipeline\'s '
             'output on this dataset, not a claim about model quality.</p>'
             % dataset['items'],
             '<p class="muted">One dataset, one model, one recorded run. '
             'Every score below is recomputable from the outputs on this page.</p>',
             '<p class="big">%s correct on %s</p>' % (
                 _pct(_accuracy(summary)),
                 esc(dataset['name'] or 'the dataset')),
             '<p class="muted">%d of %d items %s; %s of outputs followed the '
             'requested format.</p>' % (
                 _correct(summary), summary['items'],
                 'chose the right option' if _task(document) == 'choice'
                 else 'had the right final number',
                 _pct(summary['format_rate'])),
             '<h2>Run</h2><dl>',
             '<dt>model</dt><dd>%s</dd>' % esc(document['model']),
             '<dt>recorded</dt><dd>%s</dd>' % esc(document['created_at']),
             '<dt>dataset</dt><dd>%s, %d items, sha256 %s</dd>' % (
                 esc(dataset['name'] or '(unnamed)'), dataset['items'],
                 esc(dataset['sha256'][:16] + '...')),
             '<dt>settings</dt><dd>%s</dd>' % esc(', '.join('%s=%s' % (k, v)
                                                            for k, v in sorted(settings.items()))),
             '<dt>task</dt><dd>%s</dd>' % esc(_task(document)),
             '<dt>scoring</dt><dd>%s; no judge model is involved</dd>' % (
                 'the letter the model chose must equal the gold letter'
                 if _task(document) == 'choice'
                 else 'the last number in the output must equal the gold answer'),
             '</dl>', '<h2>Items</h2>',
             '<table><thead><tr><th>#</th><th>question</th><th>gold</th>'
             '<th>model output</th><th>scored</th></tr></thead><tbody>']

    choice_task = _task(document) == 'choice'
    for index, record in enumerate(document['records'], 1):
        score = record['score']
        correct = score.get('choice_correct') if choice_task else score.get('final_number_correct')
        got = score.get('choice') if choice_task else score.get('final_number')
        question = esc(record['question'])
        if record.get('options'):
            question += '<ol type="A">%s</ol>' % ''.join(
                '<li>%s</li>' % esc(option) for option in record['options'])
        parts.append('<tr><td class="num">%d</td><td>%s</td><td class="num">%s</td>'
                     '<td><pre>%s</pre></td><td class="num"><span class="%s">%s</span>'
                     '<br><span class="muted">%s</span></td></tr>' % (
                         index, question, esc(str(record['gold'])),
                         esc(record['output']),
                         'ok' if correct else 'bad', 'correct' if correct else 'wrong',
                         esc(str(got))))

    parts += ['</tbody></table>',
              '<h2>What this does not tell you</h2>',
              '<p class="muted">One small model, one small dataset, exact-match scoring on '
              'a task with a single right answer. It says nothing about open-ended quality, '
              'and a different dataset or a larger model would move these numbers.</p>',
              '</body></html>']
    return '\n'.join(parts)


def write(document, path):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render(document))
    return target


def render_index(documents):
    """Return the front page: what this is, then one row per recorded run.

    `documents` is a list of (slug, run document) pairs; each row links to that
    run's own page so the front page stays readable as runs accumulate.
    """
    esc = html.escape
    documents = sorted(documents,
                       key=lambda pair: (not pair[1].get('complete', True),
                                         pair[1]['model'].startswith('baseline:'),
                                         pair[1]['dataset']['name'],
                                         pair[1]['model']))
    items = sum(document['dataset']['items'] for _, document in documents)
    datasets = sorted({document['dataset']['name'] or '(unnamed)'
                       for _, document in documents})
    parts = ['<!doctype html><html lang="en"><head><meta charset="utf-8">',
             '<title>evaldash</title>',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             '<style>%s</style></head><body>' % STYLE,
             '<h1>evaldash</h1>',
             '<p class="framing">%s</p>' % esc(FRAMING % (
                 '%d recorded runs over %d items from %d dataset%s' % (
                     len(documents), items, len(datasets),
                     '' if len(datasets) == 1 else 's'))),
             '<h2>Runs</h2>',
             '<table><thead><tr><th>model</th><th>dataset</th><th>correct</th>'
             '<th>format</th><th>mean s/item</th><th>recorded</th></tr></thead><tbody>']
    for slug, document in documents:
        summary = document['summary']
        settings = document.get('settings', {})
        mean = settings.get('mean_seconds_per_item')
        complete = document.get('complete', True)
        parts.append('<tr><td><a href="run-%s.html">%s</a></td><td>%s (%d items)</td>'
                     '<td class="num"><span class="%s">%d/%d (%s)%s</span></td>'
                     '<td class="num">%s</td><td class="num">%s</td><td class="num">%s</td></tr>' % (
                         esc(slug), esc(document['model']),
                         esc(Path(document['dataset']['name'] or '(unnamed)').name),
                         summary['items'],
                         'ok' if _correct(summary) else 'bad',
                         _correct(summary), summary['items'],
                         _pct(_accuracy(summary)),
                         '' if complete else ', incomplete',
                         _pct(summary['format_rate']),
                         '%.2f' % mean if isinstance(mean, (int, float)) else 'n/a',
                         esc(document['created_at'][:10])))
    parts += ['</tbody></table>',
              '<h2>Datasets</h2>',
              '<p class="muted">data/arith-20.jsonl was written by me as a smoke test, so it '
              'measures the pipeline more than the model. data/gsm8k-test-20.jsonl and '
              'data/gsm8k-test-100.jsonl are 20 and 100 items from the public GSM8K test split '
              '(MIT), chosen by content hash; each provenance file records the source hash and '
              'the selection rule so the subset can be rebuilt. data/mmlu-hs-math-100.jsonl '
              'is 100 multiple-choice items from MMLU (high-school mathematics, MIT), fetched '
              'from the public Hugging Face datasets server and chosen the same way. The '
              'baseline rows need no '
              'model: they answer with a fixed rule, and they are what a score has to beat to '
              'mean anything.</p>',
              '<h2>What this does not tell you</h2>',
              '<p class="muted">Small models, small subsets, exact-match scoring on tasks with a '
              'single right answer. It says nothing about open-ended quality, and a larger '
              'model or the full test split would move these numbers.</p>',
              '</body></html>']
    return '\n'.join(parts)


def write_site(run_paths, out_dir):
    """Write index.html plus one page per run. Returns the paths written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pairs = sorted(((_slug(path), _load(path)) for path in run_paths),
                   key=lambda pair: (not pair[1].get('complete', True),
                                     pair[1]['model'].startswith('baseline:'),
                                     pair[1]['dataset']['name'],
                                     pair[1]['model']))
    written = []
    for slug, document in pairs:
        page = out / ('run-%s.html' % slug)
        page.write_text(render(document, index_href='index.html'))
        written.append(page)
    index = out / 'index.html'
    index.write_text(render_index(pairs))
    written.append(index)
    # drop pages for runs that are no longer here, so the site cannot keep
    # publishing a run that was withdrawn
    keep = {path.name for path in written}
    for stale in out.glob('run-*.html'):
        if stale.name not in keep:
            stale.unlink()
    return written


def _load(path):
    import json
    return json.loads(Path(path).read_text())

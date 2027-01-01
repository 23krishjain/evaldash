"""CLI: run an eval, render the dashboard, compare two runs."""
import argparse
import json
import sys
from pathlib import Path

from . import baselines, dashboard, dataset, importers, run as runmod


def main(argv=None):
    parser = argparse.ArgumentParser(description='Score a model on a small dataset and publish the numbers.')
    sub = parser.add_subparsers(dest='command', required=True)

    p_run = sub.add_parser('run', help='Run a local model over a dataset and record the run')
    p_run.add_argument('--dataset', required=True, help='JSONL with id, question, answer')
    p_run.add_argument('--model', required=True,
                       help='Hugging Face model id, or baseline:<zero|last-number> for a no-model floor')
    p_run.add_argument('--out', required=True, help='Where to write the run JSON')
    p_run.add_argument('--max-new-tokens', type=int, default=96)
    p_run.add_argument('--dtype', default='float32', choices=('float32', 'bfloat16'))
    p_run.add_argument('--limit', type=int, help='Only the first N items')
    p_run.add_argument('--prompt-style', default='default',
                       choices=('default', 'terse'),
                       help='choice tasks: let the model reason first, or demand one line')
    p_run.add_argument('--resume', action='store_true',
                       help='Continue the run already saved at --out instead of starting over')

    p_render = sub.add_parser('render', help='Render a recorded run as a static page')
    p_render.add_argument('run_json')
    p_render.add_argument('--out', required=True)

    p_site = sub.add_parser('site', help='Render the index page and one page per run')
    p_site.add_argument('--runs', nargs='+', required=True)
    p_site.add_argument('--out', required=True)

    p_imp = sub.add_parser('import-gsm8k', help='Turn the public GSM8K JSONL into dataset rows')
    p_imp.add_argument('--source', required=True)
    p_imp.add_argument('--count', type=int, default=20)
    p_imp.add_argument('--out', required=True)
    p_imp.add_argument('--provenance-out')

    p_mc = sub.add_parser('import-mmlu', help='Turn a saved MMLU rows response into choice rows')
    p_mc.add_argument('--source', required=True)
    p_mc.add_argument('--count', type=int, default=100)
    p_mc.add_argument('--out', required=True)
    p_mc.add_argument('--provenance-out')

    p_cmp = sub.add_parser('compare', help='Print two runs side by side')
    p_cmp.add_argument('first')
    p_cmp.add_argument('second')

    args = parser.parse_args(argv)
    if args.command == 'run':
        rows = dataset.load(args.dataset)
        if args.limit:
            rows = rows[:args.limit]
        if args.model.startswith('baseline:'):
            generate, settings = baselines.get(args.model.split(':', 1)[1])
        else:
            from .models import transformers_generator
            generate, settings = transformers_generator(args.model,
                                                        max_new_tokens=args.max_new_tokens,
                                                        dtype=args.dtype)
        saved = Path(args.out)

        def progress(done, total):
            print('  %d/%d' % (done, total), file=sys.stderr)

        def write_partial(records):
            current = runmod.document(rows, records, model=args.model, settings=settings,
                                      dataset_name=args.dataset,
                                      max_new_tokens=args.max_new_tokens,
                                      prompt_style=args.prompt_style)
            runmod.save(current, saved)
            return current

        if args.resume and saved.exists():
            previous = runmod.load(saved)
            if previous['model'] != args.model:
                raise SystemExit('saved run is for %s, not %s'
                                 % (previous['model'], args.model))
            document = runmod.resume(previous, rows, generate, progress=progress,
                                     on_records=write_partial,
                                     prompt_style=args.prompt_style)
        else:
            document = runmod.run(rows, generate, model=args.model, settings=settings,
                                  dataset_name=args.dataset,
                                  max_new_tokens=args.max_new_tokens,
                                  progress=progress, on_records=write_partial,
                                  prompt_style=args.prompt_style)
        if args.prompt_style != 'default':
            document['settings']['prompt_style'] = args.prompt_style
        path = runmod.save(document, args.out)
        print(json.dumps({'run': str(path), 'summary': document['summary'],
                          'records': len(document['records'])}, indent=1))
        return 0
    if args.command == 'render':
        document = runmod.load(args.run_json)
        path = dashboard.write(document, args.out)
        print(json.dumps({'page': str(path), 'summary': document['summary']}, indent=1))
        return 0
    if args.command == 'site':
        paths = dashboard.write_site(args.runs, args.out)
        print(json.dumps({'pages': [str(path) for path in paths]}, indent=1))
        return 0
    if args.command == 'import-gsm8k':
        rows = importers.from_gsm8k(args.source, args.count)
        path = importers.write_jsonl(rows, args.out)
        result = {'dataset': str(path), 'items': len(rows)}
        if args.provenance_out:
            facts = importers.provenance(args.source, path, args.count, 'MIT')
            Path(args.provenance_out).write_text(json.dumps(facts, indent=1) + '\n')
            result['provenance'] = args.provenance_out
        print(json.dumps(result, indent=1))
        return 0
    if args.command == 'import-mmlu':
        rows = importers.from_mmlu(args.source, args.count)
        path = importers.write_jsonl(rows, args.out)
        result = {'dataset': str(path), 'items': len(rows)}
        if args.provenance_out:
            facts = importers.provenance(args.source, path, args.count,
                                         'MIT (cais/mmlu on Hugging Face)')
            facts['source'] = ('https://datasets-server.huggingface.co/rows?dataset=cais/mmlu'
                               '&config=high_school_mathematics&split=test')
            Path(args.provenance_out).write_text(json.dumps(facts, indent=1) + '\n')
            result['provenance'] = args.provenance_out
        print(json.dumps(result, indent=1))
        return 0
    first, second = runmod.load(args.first), runmod.load(args.second)
    print(json.dumps({'first': {'model': first['model'], 'summary': first['summary']},
                      'second': {'model': second['model'], 'summary': second['summary']}},
                     indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())

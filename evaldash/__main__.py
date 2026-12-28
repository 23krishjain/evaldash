"""CLI: run an eval, render the dashboard, compare two runs."""
import argparse
import json
import sys

from . import dashboard, dataset, run as runmod


def main(argv=None):
    parser = argparse.ArgumentParser(description='Score a model on a small dataset and publish the numbers.')
    sub = parser.add_subparsers(dest='command', required=True)

    p_run = sub.add_parser('run', help='Run a local model over a dataset and record the run')
    p_run.add_argument('--dataset', required=True, help='JSONL with id, question, answer')
    p_run.add_argument('--model', required=True, help='Hugging Face model id, e.g. HuggingFaceTB/SmolLM2-135M-Instruct')
    p_run.add_argument('--out', required=True, help='Where to write the run JSON')
    p_run.add_argument('--max-new-tokens', type=int, default=96)
    p_run.add_argument('--dtype', default='float32', choices=('float32', 'bfloat16'))
    p_run.add_argument('--limit', type=int, help='Only the first N items')

    p_render = sub.add_parser('render', help='Render a recorded run as a static page')
    p_render.add_argument('run_json')
    p_render.add_argument('--out', required=True)

    p_cmp = sub.add_parser('compare', help='Print two runs side by side')
    p_cmp.add_argument('first')
    p_cmp.add_argument('second')

    args = parser.parse_args(argv)
    if args.command == 'run':
        rows = dataset.load(args.dataset)
        if args.limit:
            rows = rows[:args.limit]
        from .models import transformers_generator
        generate, settings = transformers_generator(args.model,
                                                    max_new_tokens=args.max_new_tokens,
                                                    dtype=args.dtype)

        def progress(done, total):
            print('  %d/%d' % (done, total), file=sys.stderr)

        document = runmod.run(rows, generate, model=args.model, settings=settings,
                              dataset_name=args.dataset, max_new_tokens=args.max_new_tokens,
                              progress=progress)
        timings = getattr(generate, 'timings', [])
        if timings:
            document['settings']['mean_seconds_per_item'] = round(sum(timings) / len(timings), 3)
        path = runmod.save(document, args.out)
        print(json.dumps({'run': str(path), 'summary': document['summary']}, indent=1))
        return 0
    if args.command == 'render':
        document = runmod.load(args.run_json)
        path = dashboard.write(document, args.out)
        print(json.dumps({'page': str(path), 'summary': document['summary']}, indent=1))
        return 0
    first, second = runmod.load(args.first), runmod.load(args.second)
    print(json.dumps({'first': {'model': first['model'], 'summary': first['summary']},
                      'second': {'model': second['model'], 'summary': second['summary']}},
                     indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())

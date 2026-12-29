# evaldash

Score a local model on a small dataset, record every output, and publish the
numbers as a static page. No API key, no hosted inference, no judge model: the
model runs on your CPU and the scoring rule is arithmetic.

Live dashboard: **https://23krishjain.github.io/evaldash/**

## The recorded runs

One small model per row, greedy decoding, the same prompt, measured on a 2-core
CPU with no GPU:

| model | dataset | correct final number | followed the format | mean time per item |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct (bfloat16) | `data/arith-20.jsonl`, 20 items | **5/20 (25%)** | 20/20 | 2.1 s |
| Qwen2.5-0.5B-Instruct (bfloat16) | `data/gsm8k-test-20.jsonl`, 20 items | **1/20 (5%)** | 20/20 | 3.4 s |
| SmolLM2-135M-Instruct (float32) | `data/arith-20.jsonl`, 20 items | **1/20 (5%)** | 0/20 | 4.5 s |

Read that honestly:

- The same model scores 25% on the set I wrote and 5% on real GSM8K questions.
  That gap is the useful finding: the self-authored set is easier, and a number
  measured only on my own questions would have flattered the model.
- GSM8K items take several reasoning steps, and a 0.5B model mostly loses the
  thread. The one it got right was a two-step problem; the misses are arithmetic
  slips in the middle of a plausible-looking solution, not format failures.
- The 135M model never produced the requested `Answer: <number>` line at all, so
  its score comes from the last number it happened to write while rambling. That
  is why format compliance is reported separately: a model that cannot follow
  the instruction is a different failure from one that answers wrongly.
- 20 items is 20 items. One item is 5 percentage points, so treat gaps as
  direction, not as a precise effect size.

## Reproduce it

```sh
pip install -r requirements.txt          # CPU torch + transformers

# the public subset, rebuilt from the source file and its selection rule
curl -O https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
python -m evaldash import-gsm8k --source test.jsonl --count 20 \
    --out data/gsm8k-test-20.jsonl --provenance-out data/gsm8k-test-20.provenance.json

python -m evaldash run --dataset data/gsm8k-test-20.jsonl \
    --model Qwen/Qwen2.5-0.5B-Instruct --dtype bfloat16 --max-new-tokens 256 \
    --out runs/qwen2.5-0.5b-instruct-gsm8k20.json

python -m evaldash site --runs runs/*.json --out docs     # index + one page per run
python -m evaldash compare runs/smollm2-135m-instruct-arith20.json \
    runs/qwen2.5-0.5b-instruct-gsm8k20.json
python -m unittest discover -s tests
```

Weights download from Hugging Face on first run (no account, no token). Every
recorded run is committed, so the numbers above can be checked without
re-running anything: the page prints each output next to its gold answer.

## What a run contains

`runs/<model>-<dataset>.json` holds the model id, decoding settings, the
dataset's SHA-256, the prompt template, the timestamp, and one record per item
with the prompt, the raw output, the gold answer, the extracted number and the
score. Pages are rendered from those files and nothing else, so every number on
the site has a visible output behind it.

Scoring, in full:

- `final_number_correct`: the last number in the output equals the gold answer.
- `format_ok`: the output contains an `Answer:` line.

Both are in `evaldash/scorers.py` and covered by tests. There is no LLM judge,
which is a limit as much as a virtue: it only works because these tasks have one
exact answer.

## The datasets

- `data/arith-20.jsonl`: 20 arithmetic word problems with integer answers,
  written for this harness. It is a smoke test, not a benchmark, and the GSM8K
  run above shows what happens when the questions are not mine.
- `data/gsm8k-test-20.jsonl`: 20 items from the public GSM8K test split (MIT
  licence, 1319 items). Selected by sorting every question by its SHA-256 and
  keeping the first 20, so the subset is reproducible on any machine without a
  random seed. `data/gsm8k-test-20.provenance.json` records the source URL, the
  source file's SHA-256, the selection rule and the subset's own SHA-256.

## What this is not

- Not a leaderboard. One model, 20 items per dataset, one task type.
- Not a claim that these models are good or bad in general. Twenty items of one
  benchmark is a smoke test with a public dataset, not a benchmark result.
- Not a hosted service: the site is static, the runs are files in the repo, and
  adding a model means running it yourself.

## Layout

```
evaldash/dataset.py     JSONL loading and validation
evaldash/importers.py   public dataset files to rows, with provenance
evaldash/scorers.py     the two scoring rules
evaldash/run.py         run a generator over a dataset, record everything
evaldash/models.py      local transformers backend (CPU, greedy decoding)
evaldash/dashboard.py   render the index page and one page per run
evaldash/__main__.py    CLI: run, site, render, import-gsm8k, compare
data/arith-20.jsonl     the self-authored smoke-test set
data/gsm8k-test-20.jsonl  the public subset, with a provenance file beside it
runs/                   recorded runs, committed
docs/                   the published site (GitHub Pages serves /docs)
tests/                  21 tests, no model needed
```

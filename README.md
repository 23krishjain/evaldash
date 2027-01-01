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
| Qwen2.5-0.5B-Instruct (bfloat16) | `data/gsm8k-test-100.jsonl`, 100 items | **7/100 (7%)** | 100/100 | 2.3 s |
| Qwen2.5-0.5B-Instruct (bfloat16) | `data/gsm8k-test-20.jsonl`, 20 items | **1/20 (5%)** | 20/20 | 3.4 s |
| Qwen2.5-0.5B-Instruct (bfloat16) | `data/arith-20.jsonl`, 20 items | **5/20 (25%)** | 20/20 | 2.1 s |
| SmolLM2-135M-Instruct (float32) | `data/arith-20.jsonl`, 20 items | **1/20 (5%)** | 0/20 | 4.5 s |
| baseline: `last-number` (no model) | `data/gsm8k-test-100.jsonl`, 100 items | **3/100 (3%)** | 100/100 | 0 s |
| baseline: `zero` (no model) | `data/gsm8k-test-100.jsonl`, 100 items | **0/100 (0%)** | 100/100 | 0 s |
| baseline: `last-number` (no model) | `data/arith-20.jsonl`, 20 items | **0/20 (0%)** | 20/20 | 0 s |
| Qwen2.5-0.5B-Instruct (bfloat16) | `data/mmlu-hs-math-100.jsonl`, first 50 items | **2/50 (4%)** | 2/50 | 5.5 s |
| baseline: `first-choice` (no model) | `data/mmlu-hs-math-100.jsonl`, first 50 items | **12/50 (24%)** | 50/50 | 0 s |
| Qwen2.5-0.5B-Instruct (bfloat16), terse prompt, 16 tokens | `data/mmlu-hs-math-100.jsonl`, 100 items | **0/100 (0%)** | 0/100 | 1.5 s |

Read that honestly:

- The floor matters. A rule that needs no model at all, "copy the last number in
  the question", scores 3/100 on GSM8K. The 0.5B model scores 7/100, so it beats
  that floor by four items out of a hundred: it is doing a little reasoning, not
  none, and not much.
- On the 20-item subset the model and that same no-model rule both scored 1/20.
  Twenty items could not tell them apart; a hundred items can, barely. That is
  the whole argument for widening the set.
- The same model scores 25% on the set I wrote and 7% on real GSM8K questions.
  That gap is the useful finding: the self-authored set is easier, and a number
  measured only on my own questions would have flattered the model.
- GSM8K items take several reasoning steps, and a 0.5B model mostly loses the
  thread. The one it got right was a two-step problem; the misses are arithmetic
  slips in the middle of a plausible-looking solution, not format failures.
- The 135M model never produced the requested `Answer: <number>` line at all, so
  its score comes from the last number it happened to write while rambling. That
  is why format compliance is reported separately: a model that cannot follow
  the instruction is a different failure from one that answers wrongly.
- The 100-item set is still small: one item is one percentage point, and 7
  against 3 is a four-item gap. Treat it as direction, not an effect size.
- On multiple choice the model is below chance: 2/50 against 12/50 for a rule
  that always picks A. The reason is in the format column: it answered in the
  requested form 2 times out of 50, and the rest of the outputs are rambling
  markdown that ran out of tokens before stating a letter.
- Asking for less made it worse, not better. Given a prompt that says "reply
  with exactly one line and nothing else" and a 16-token budget, it spent every
  item's budget reasoning out loud and answered 0 of 100 in the requested form.
  So the low score is not a scoring technicality and not only a small token
  budget: this model does not follow the instruction at all. The score is a
  statement about instruction following, not about mathematics.

## Reproduce it

```sh
pip install -r requirements.txt          # CPU torch + transformers

# the public subsets, rebuilt from the source file and its selection rule
curl -O https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
python -m evaldash import-gsm8k --source test.jsonl --count 100 \
    --out data/gsm8k-test-100.jsonl --provenance-out data/gsm8k-test-100.provenance.json

# a no-model floor first, so the model's number has something under it
python -m evaldash run --dataset data/gsm8k-test-100.jsonl \
    --model baseline:last-number --out runs/baseline-last-number-gsm8ktest100.json

# multiple choice, with its chance floor
python -m evaldash import-mmlu --source rows.json --count 100 \
    --out data/mmlu-hs-math-100.jsonl --provenance-out data/mmlu-hs-math-100.provenance.json
python -m evaldash run --dataset data/mmlu-hs-math-100.jsonl \
    --model baseline:first-choice --out runs/baseline-first-choice-mmluhsmath100.json
python -m evaldash run --dataset data/mmlu-hs-math-100.jsonl \
    --model Qwen/Qwen2.5-0.5B-Instruct --dtype bfloat16 --max-new-tokens 16 \
    --prompt-style terse --out runs/qwen2.5-0.5b-instruct-mmluhsmath100-terse.json

# the model run; --resume continues an interrupted run instead of starting over
python -m evaldash run --dataset data/gsm8k-test-100.jsonl \
    --model Qwen/Qwen2.5-0.5B-Instruct --dtype bfloat16 --max-new-tokens 256 \
    --out runs/qwen2.5-0.5b-instruct-gsm8k100.json --resume

python -m evaldash site --runs runs/*.json --out docs     # index + one page per run
python -m evaldash compare runs/smollm2-135m-instruct-arith20.json \
    runs/qwen2.5-0.5b-instruct-gsm8k20.json
python -m unittest discover -s tests
```

Weights download from Hugging Face on first run (no account, no token). Every
recorded run is committed, so the numbers above can be checked without
re-running anything: the page prints each output next to its gold answer.

## Two task types

`number` tasks are word problems with an integer answer, scored on the last
number in the output. `choice` tasks are multiple-choice questions, scored on
the letter the model chose. A row with `options` is a choice row, so the two
share one dataset format, one runner and one page. The chance floor is part of
the record: on four-option questions, `baseline:first-choice` always answers A,
and that is what a model has to beat.

## Prompt styles

A choice run records the prompt template it used, and `--prompt-style` picks
between two: `default` lets the model reason for one line first, `terse` demands
`Answer: <letter>` and nothing else. Both are on the site so the difference is
visible rather than argued about: the same model, the same items, 2/50 in the
requested form with room to think, 0/100 without.

## Long runs

A CPU eval takes time: the 100-item run is about four minutes of generation on
this 2-core machine. The run document is written after every item, atomically,
and `--resume` picks up where it stopped, keeping the records it already has and
the time each one took. An interrupted run and an uninterrupted one produce the
same document, and the reported mean is over every item, not just the last
stretch.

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
- `data/mmlu-hs-math-100.jsonl`: 100 multiple-choice items from MMLU
  (high_school_mathematics test split, MIT, 270 items), fetched from the public
  Hugging Face datasets server and selected by the same content-hash rule. Its
  provenance file records the request URL and the subset hash.
- `data/gsm8k-test-100.jsonl` and `data/gsm8k-test-20.jsonl`: 100 and 20 items
  from the public GSM8K test split (MIT licence, 1319 items). Selected by sorting
  every question by its SHA-256 and keeping the first N, so a subset is
  reproducible on any machine without a random seed, and the 20-item subset is
  exactly the first 20 of the 100-item one. Each has a provenance file recording
  the source URL, the source file's SHA-256, the selection rule and the subset's
  own SHA-256.

## What this is not

- Not a leaderboard. One model, at most 100 items per dataset, two task types.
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
evaldash/baselines.py   no-model strategies that put a floor under a score
                        (zero, last-number, first-choice)
evaldash/dashboard.py   render the index page and one page per run
evaldash/__main__.py    CLI: run (--resume, --prompt-style), site, render,
                        import-gsm8k, import-mmlu, compare
data/arith-20.jsonl     the self-authored smoke-test set
data/gsm8k-test-100.jsonl, gsm8k-test-20.jsonl  public arithmetic subsets
data/mmlu-hs-math-100.jsonl  public multiple-choice subset
runs/                   recorded runs, committed
docs/                   the published site (GitHub Pages serves /docs)
tests/                  46 tests, no model needed
```

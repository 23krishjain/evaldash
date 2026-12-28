# evaldash

Score a local model on a small dataset, record every output, and publish the
numbers as a static page. No API key, no hosted inference, no judge model: the
model runs on your CPU and the scoring rule is arithmetic.

Live dashboard: **https://23krishjain.github.io/evaldash/**

## The first real runs

Two small instruction-tuned models, the same 20-item dataset, greedy decoding,
the same prompt, recorded on 2026-12-28 on a 2-core CPU:

| model | correct final number | followed the format | mean time per item |
| --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct (bfloat16) | **5/20 (25%)** | 20/20 | 2.1 s |
| SmolLM2-135M-Instruct (float32) | **1/20 (5%)** | 0/20 | 4.5 s |

Read that honestly:

- These are tiny models and multi-step word problems are hard for them. A 25%
  score is not a good result; it is the measured result.
- The 135M model never produced the requested `Answer: <number>` line at all, so
  its score comes from the last number it happened to write while rambling. That
  is why the dashboard reports format compliance separately: a model that cannot
  follow the instruction is a different failure from one that answers wrongly.
- Four times the parameters bought five times the accuracy and full format
  compliance. That is the whole point of measuring instead of guessing.
- 20 items is 20 items. One item is 5 percentage points, so treat the gap as
  direction, not as a precise effect size.

## Reproduce it

```sh
pip install -r requirements.txt          # CPU torch + transformers
python -m evaldash run --dataset data/arith-20.jsonl \
    --model Qwen/Qwen2.5-0.5B-Instruct --dtype bfloat16 --max-new-tokens 160 \
    --out runs/qwen2.5-0.5b-instruct-arith20.json
python -m evaldash render runs/qwen2.5-0.5b-instruct-arith20.json --out docs/index.html
python -m evaldash compare runs/smollm2-135m-instruct-arith20.json \
    runs/qwen2.5-0.5b-instruct-arith20.json
python -m unittest discover -s tests
```

Weights download from Hugging Face on first run (no account, no token). The two
recorded runs are committed, so the numbers above can be checked without
re-running anything.

## What a run contains

`runs/<model>-arith20.json` holds the model id, decoding settings, the dataset's
SHA-256, the prompt template, the timestamp, and one record per item with the
prompt, the raw output, the gold answer, the extracted number and the score. The
dashboard is rendered from that file and nothing else, so every number on the
page has a visible output behind it.

Scoring, in full:

- `final_number_correct`: the last number in the output equals the gold answer.
- `format_ok`: the output contains an `Answer:` line.

Both are in `evaldash/scorers.py` and covered by tests. There is no LLM judge,
which is a limit as much as a virtue: it only works because this task has one
exact answer.

## The dataset

`data/arith-20.jsonl` is 20 arithmetic word problems with integer answers,
written for this harness. It is **not a benchmark**: it is small, self-authored,
and easy to overfit to by eye. It exists so the harness has something real to
score, and the next step is a public dataset with published answers.

## What this is not

- Not a leaderboard. Two models, 20 items, one task type.
- Not a claim that these models are good or bad in general.
- Not a hosted service: the page is static, the runs are files in the repo, and
  adding a model means running it yourself.

## Layout

```
evaldash/dataset.py     JSONL loading and validation
evaldash/scorers.py     the two scoring rules
evaldash/run.py         run a generator over a dataset, record everything
evaldash/models.py      local transformers backend (CPU, greedy decoding)
evaldash/dashboard.py   render a run as one static HTML page
evaldash/__main__.py    CLI: run, render, compare
data/arith-20.jsonl     the dataset
runs/                   recorded runs, committed
docs/index.html         the published dashboard (GitHub Pages serves /docs)
tests/                  13 tests, no model needed
```

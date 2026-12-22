# TaskForge

An automated RLVR (reinforcement-learning-from-verifiable-rewards) task-curation
pipeline. Given a bank of coding problems with golden solutions and tests, it:

1. **Verifies** the golden solution actually passes its own tests (catches bad
   entries in the task bank itself).
2. **Samples** a target model's attempts at the same problem (pass@k, not just
   one shot).
3. **Filters**: keeps a task only when the golden solution passes but the
   target model's attempts don't — that's the definition of "good data" for
   RLVR post-training (a task that verifiably has a right answer, and
   verifiably stumps the model you're training against).
4. **Dedupes** near-identical problems, by wording *and* by solution shape, so
   reworded copies of the same problem don't inflate the dataset.
5. **Reports** what was kept, excluded, and why.

## Quickstart

```bash
pip install -e .
python -m taskforge.cli --config config.yaml
```

Output:
- `output/curated_dataset.jsonl` — the kept tasks, each a full `CuratedTask`
  record (prompt, golden solution, tests, every target attempt and its
  sandboxed outcome, pass rate, verdict).
- `output/report.md` — human-readable summary.

Run with Docker instead:
```bash
docker build -t taskforge .
docker run --rm -v $(pwd)/output:/app/output taskforge
```

## Using a real target model

By default TaskForge runs entirely offline using a generic AST-level mutator
as a stand-in "target model" (see below) — no API key, fully reproducible.
To score against a real model instead:

```bash
export GROQ_API_KEY=...
python -m taskforge.cli --use-groq --groq-model llama-3.1-8b-instant
```

If the Groq call fails (missing key, rate limit, network), TaskForge falls
back to the offline mutator for that attempt rather than crashing the run,
and labels the attempt's `source` as `offline_mutator_fallback` so it's
auditable in the output.

## Why a mutator, not just "give the model a worse prompt"

The offline stand-in has to behave like a model that *sometimes* gets things
right, so the filter has something real to discriminate on. It works by
walking the golden solution's AST and applying exactly one randomly chosen,
semantically-plausible mutation — comparator flips (`<` ↔ `>=`), boolean-op
swaps (`and` ↔ `or`), off-by-one shifts (`+1` ↔ `-1`), boolean-constant flips,
or corrupting a `return` expression. It is **not** pattern-matched to any
specific problem (`sliding_window_max` and `gcd_of_list` go through the exact
same code path) — mutation sites are found generically from AST node types,
so it applies to arbitrary Python. See `src/taskforge/target_model.py`.

This also means a mutation occasionally lands on a branch the test doesn't
exercise, and the "target model" accidentally passes anyway — which is
correct, honest behavior (see `valid_anagram` / `check_anagram_pair` in the
seed bank: both get excluded as `excluded_too_easy` for exactly this reason
in the shipped run), not a bug to paper over.

## Safety: the sandbox

Every attempt — golden and target alike — runs in its own subprocess
(`src/taskforge/sandbox.py`), not in the curator process:

- wall-clock timeout (`subprocess.run(timeout=...)`)
- CPU-time and memory caps via `resource.setrlimit` (`RLIMIT_CPU`, `RLIMIT_AS`),
  applied with a `preexec_fn` so they bind only the child
- process-count cap (`RLIMIT_NPROC`) so a candidate can't fork-bomb the host
- runs under `python -I` (isolated mode) so a candidate can't import a module
  planted in the working directory (`tests/test_sandbox.py::test_candidate_cannot_import_planted_module`
  proves this)
- minimal environment (no inherited secrets/env vars)
- a syntax check before execution, so "doesn't compile" is reported distinctly
  from "fails the tests" or "times out" (`ExecutionOutcome.error_kind`)

## Project layout

```
src/taskforge/
  schema.py        pydantic models: SeedTask, ExecutionOutcome, Attempt, CuratedTask, RunConfig
  sandbox.py        isolated subprocess execution + resource limits
  target_model.py   Groq integration + generic offline mutator
  dedupe.py          shingled-Jaccard (prompt text) + AST-signature (solution shape) similarity
  curator.py         orchestrates the pipeline, parallel across tasks
  cli.py             argparse + YAML config entrypoint
data/tasks.jsonl      seed task bank (18 problems spanning easy/medium/hard,
                      plus one intentional near-duplicate pair and one
                      deliberately-broken "golden" solution, both used by
                      the tests and to demonstrate the filters catching them)
scripts/build_task_bank.py   regenerates data/tasks.jsonl from readable Python
tests/                pytest suite: sandbox containment, mutator genericity,
                      dedupe correctness, full pipeline end-to-end
.github/workflows/ci.yml   runs the test suite + a full pipeline run on
                           Python 3.10/3.11/3.12 on every push
Dockerfile             containerized run, non-root user
```

## Configuration

All knobs live in `config.yaml` (or pass the equivalent `--flag`; CLI flags
win over the config file):

| Key | Meaning |
|---|---|
| `attempts_per_task` | pass@k — how many target-model samples per task |
| `pass_rate_threshold` | a task is "good data" if the target's pass rate is ≤ this (default `0.0`: must fail every attempt) |
| `timeout_s` / `memory_limit_mb` | sandbox limits per attempt |
| `dedupe_threshold` | Jaccard/AST-signature similarity above which a task is dropped as a duplicate |
| `use_groq` / `groq_model` | real target model vs. offline mutator |
| `max_workers` | parallel worker processes (match host core count) |
| `seed` | makes offline-mutator sampling reproducible |

## Extending the task bank

Add entries to `data/tasks.jsonl` directly, or edit the readable Python list
in `scripts/build_task_bank.py` and re-run it — avoids hand-escaping newlines
in JSON strings. Each record must validate against `schema.SeedTask`
(`task_id`, `prompt`, `golden_solution`, `test_code`, `entry_point`, `tags`,
`difficulty`); `load_seed_tasks` also rejects duplicate `task_id`s outright
so a bad merge fails loudly instead of silently shadowing a task.

## Tests

```bash
pytest -q
```

17 tests covering: sandbox containment (timeout, OOM, syntax errors, import
isolation), mutator genericity and reproducibility, dedupe correctness on
both axes (wording and solution shape), and a full pipeline run against a
disposable task file (asserts the duplicate, the broken-golden, and the
kept cases all land on the right verdict).

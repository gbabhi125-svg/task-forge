<div align="center">

# ⚒️ TaskForge

### Automated RLVR Task-Curation Pipeline

**Keeps only the coding tasks that actually test a model**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?style=flat-square)
![Pytest](https://img.shields.io/badge/Tests-28%20passing-39b54a?style=flat-square&logo=pytest&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-containerized-2496ED?style=flat-square&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

*18 seed tasks → 15 kept. One golden check. Four target-model providers. Two independent dedupe signals.*

**[Live showcase →](https://task-forge-gbabhi125-svgs-projects.vercel.app)**

</div>

---

```python
# the entire question TaskForge answers, per task:
golden_passes = run(golden_solution, tests)          # verifiably correct
target_passes = run(target_model_attempt, tests)     # does the model you're training against get it?

is_good_rlvr_data = golden_passes and not target_passes
```

That single boolean, computed safely and repeatedly at scale, is what this
pipeline automates.

---

## 📌 Table of Contents

- [About The Project](#-about-the-project)
- [Architecture](#-architecture)
- [Target-Model Providers](#-target-model-providers)
- [Why A Mutator, Not Just A Worse Prompt](#-why-a-mutator-not-just-a-worse-prompt)
- [The Sandbox](#-the-sandbox)
- [Dedup On Two Independent Axes](#-dedup-on-two-independent-axes)
- [Latest Curation Run](#-latest-curation-run)
- [Run It In Your Browser](#-run-it-in-your-browser)
- [Findings](#-findings)
- [Known Limitations](#-known-limitations)
- [Tech Stack](#-tech-stack)
- [Getting Started](#-getting-started)
- [Configuration](#-configuration)
- [Project Structure](#-project-structure)
- [Tests](#-tests)
- [Author](#-author)

---

## 🧬 About The Project

### Problem Statement

RLVR (reinforcement-learning-from-verifiable-rewards) post-training needs
tasks with two properties at once: a **verifiable** right answer, and a
right answer the **target model doesn't already know**. Hand-curating a
task bank that satisfies both, at any scale, means someone manually running
the model against every candidate problem and eyeballing which ones it
already solves — slow, inconsistent across reviewers, and silently stale
the moment the target model improves.

### The Idea

Automate the eyeballing, and make it adversarially honest about two
failure modes most ad-hoc curation scripts miss:

1. **A broken task bank is worse than a small one.** If the "golden"
   solution doesn't actually pass its own tests, every downstream signal
   from that task is garbage. TaskForge verifies this *first*, before the
   target model is ever sampled — and ships with one deliberately broken
   entry (`_canary_broken_golden`) specifically to prove this check fires.
2. **One sample isn't a measurement.** A target model can pass a hard task
   on a lucky sample and fail an easy one on an unlucky parse. TaskForge
   always samples pass@k (k configurable, default 3) and verdicts on the
   *rate*, not a single coin flip.

Everything else in the pipeline — the sandbox, the provider abstraction,
the dedupe pass — exists to make those two checks trustworthy at scale
against arbitrary, possibly-adversarial model output.

---

## 🏗 Architecture

```
                     seed task (prompt, golden solution, tests)
                                    │
                                    ▼
                    ┌───────────────────────────────┐
                    │         SANDBOX                │
                    │  run golden_solution + tests    │
                    └───────────────┬───────────────┘
                                    │
                     fails ◀────────┼────────▶ passes
                     │                              │
                     ▼                              ▼
         excluded_golden_failed         ┌───────────────────────────┐
         (bad task-bank entry,          │   TARGET MODEL PROVIDER    │
          reported, not silently        │  offline | groq | gemini   │
          dropped)                      │  | openai_compatible       │
                                        └─────────────┬─────────────┘
                                                      │ k sampled attempts
                                                      ▼
                                        ┌───────────────────────────┐
                                        │         SANDBOX            │
                                        │  run each attempt + tests   │
                                        └─────────────┬─────────────┘
                                                      ▼
                                          pass_rate = passed / k
                                                      │
                               pass_rate > threshold ◀┼▶ pass_rate <= threshold
                               │                                   │
                               ▼                                   ▼
                     excluded_too_easy                           kept
                     (target already solves it)                   │
                                                                    ▼
                                                      ┌───────────────────────────┐
                                                      │          DEDUPE            │
                                                      │  shingled-Jaccard (wording) │
                                                      │  + AST signature (shape)    │
                                                      └─────────────┬─────────────┘
                                                                    │
                                           duplicate ◀──────────────┼──────────────▶ unique
                                           │                                           │
                                           ▼                                           ▼
                                 excluded_duplicate                     curated_dataset.jsonl
                                 (first occurrence wins,                + report.md
                                  this one is dropped)
```

Every exit from this diagram is a reported verdict, not a silent drop —
`output/report.md` tallies all five (`kept`, `excluded_golden_failed`,
`excluded_too_easy`, `excluded_duplicate`, plus any task whose own
processing crashed, which is caught and logged rather than taking the
whole run down).

---

## 🔌 Target-Model Providers

The "target model" is whatever model you're curating RLVR data *against*.
Switching it is a one-line config change, never a rewrite, because every
provider sits behind the same interface (`src/taskforge/providers.py`):

| Provider | Needs | Notes |
|---|---|---|
| `offline` *(default)* | nothing | Generic AST-level mutator — see below. Zero cost, fully reproducible, no network. |
| `groq` | `GROQ_API_KEY` | Groq's OpenAI-compatible chat completions API. Uses the official SDK if installed. |
| `gemini` | `GEMINI_API_KEY` | Google's Generative Language API, called over plain REST — **no SDK dependency**, nothing extra to install. |
| `openai_compatible` | optional `OPENAI_API_KEY` + `target_base_url` | Any OpenAI-compatible endpoint: OpenAI itself, OpenRouter, Together AI, or a **local vLLM / Ollama server** with no key at all. |

```yaml
# config.yaml
target_provider: groq        # or gemini / openai_compatible / offline
target_model: llama-3.1-8b-instant
# target_base_url: http://localhost:11434/v1   # openai_compatible only
```

Every provider call is wrapped in a single typed exception,
`ProviderError(provider, reason)`. A missing key, an exhausted retry
budget, a malformed response — all of it surfaces the same way, and
`target_model.generate_attempts` catches exactly that one type. **A flaky
target model degrades one attempt; it never crashes the run** — the
attempt falls back to the offline mutator and is labelled
`offline_mutator_fallback` in the output, so the fallback is auditable
rather than silently inflating the pass rate.

---

## 🧪 Why A Mutator, Not Just A Worse Prompt

The offline stand-in has to behave like a model that *sometimes* gets
things right, so the filter has something real to discriminate on. It
walks the golden solution's **AST** (`src/taskforge/target_model.py`,
`_GenericMutator`) and applies exactly one randomly chosen,
semantically-plausible mutation:

| Mutation | Example |
|---|---|
| Comparator flip | `<` ↔ `>=`, `==` ↔ `!=` |
| Boolean-op swap | `and` ↔ `or` |
| Off-by-one shift | `+1` ↔ `-1` on a binary add/subtract |
| Boolean-constant flip | `True` ↔ `False` |
| Return corruption | `return x` → `return x + 1` |

It is **not** pattern-matched to any specific problem —
`sliding_window_max` and `gcd_of_list` go through the exact same code
path, because mutation sites are found generically from AST node types,
not from problem identity. Picking the mutation (and whether one even
exists to apply) is seeded with `f"{seed}:{task_id}:{i}"`, so offline
runs are bit-for-bit reproducible and pass@k sampling still produces
varied attempts across the k samples.

A mutation occasionally lands on a branch a given test doesn't exercise,
and the "target model" accidentally passes anyway — that's correct,
honest behavior, not a bug to paper over (see [Findings](#-findings)
below for where this actually happened in the shipped run).

---

## 🔒 The Sandbox

Every attempt — golden and target alike — runs in its own subprocess
(`src/taskforge/sandbox.py`), never inside the curator process, because a
curation pipeline's entire job is executing untrusted, possibly-adversarial
code:

- Hard CPU-time and memory caps via `resource.setrlimit`
  (`RLIMIT_CPU`, `RLIMIT_AS`), bound with a `preexec_fn` so the limit
  applies only to the child, never the parent
- `RLIMIT_NPROC` cap so a candidate can't fork-bomb the host
- Runs under `python -I -B` (isolated mode, no bytecode cache) so a
  candidate can't import a module planted in the working directory —
  proven directly by
  `tests/test_sandbox.py::test_candidate_cannot_import_planted_module`
- Minimal inherited environment (`PATH` only — no secrets, no ambient
  config)
- A syntax check *before* execution, so "doesn't compile" is a distinct,
  reported `error_kind` rather than being lumped in with "fails the
  tests" or "times out"

---

## 🧬 Dedup On Two Independent Axes

A single similarity signal misses either a reworded prompt with the same
solution, or an identical prompt with cosmetically different code. TaskForge
checks both, independently, in `src/taskforge/dedupe.py`:

| Signal | What it compares | Catches |
|---|---|---|
| Shingled-Jaccard | Prompt **wording** | A copy-pasted problem reworded by hand |
| AST structural signature | Solution **shape** | The same algorithm with renamed variables and swapped phrasing |

No embeddings, no ML model — both signals are CPU-only and dependency-light
by design, so dedup never becomes the slowest or least reproducible part of
the pipeline. `data/tasks.jsonl` ships with an intentional near-duplicate
pair (`valid_anagram` / `check_anagram_pair`) specifically so the tests and
the shipped run both exercise this path on real data, not a synthetic
fixture.

---

## 📊 Latest Curation Run

Regenerated from source on every README update — not hand-written.

| Task | Difficulty | Target pass rate | Verdict |
|---|---|---|---|
| `two_sum` | easy | 0% | kept |
| `is_balanced_parens` | easy | 0% | kept |
| `binary_search` | medium | 0% | kept |
| `longest_common_subsequence` | hard | 0% | kept |
| `merge_intervals` | medium | 0% | kept |
| `detect_cycle_linked_list` | medium | 0% | kept |
| `topological_sort` | hard | 0% | kept |
| `fizzbuzz` | easy | 0% | kept |
| `matrix_rotate_90` | medium | 0% | kept |
| `longest_increasing_subsequence` | hard | 0% | kept |
| `trapping_rain_water` | hard | 0% | kept |
| `kth_largest` | medium | 0% | kept |
| `word_break` | hard | 0% | kept |
| `gcd_of_list` | easy | 0% | kept |
| `sliding_window_max` | hard | 0% | kept |
| `valid_anagram` | easy | 33% | excluded_too_easy |
| `check_anagram_pair` | easy | 100% | excluded_too_easy |
| `_canary_broken_golden` | easy | — | excluded_golden_failed |

**15 / 18 kept**, 3 attempts per task (`attempts_per_task: 3` in
`config.yaml`), `target_provider: offline`, seed `1337`.

---

## 🖥 Run It In Your Browser

The [showcase page](https://task-forge-gbabhi125-svgs-projects.vercel.app) runs the
pipeline two ways, and is explicit about which is which.

| Mode | What it actually does | Sandbox |
|---|---|---|
| **Replay recorded run** | Plays back a run of the production pipeline captured by `scripts/record_run.py` — real per-attempt failures, real durations, recorded commit and timestamp shown on the page | the real one: subprocess + `RLIMIT_CPU`/`AS`/`NPROC` |
| **Run live in your browser** | Downloads CPython compiled to WebAssembly (Pyodide, ~12 MB, first run only) and executes the curation logic in the visitor's own tab | the browser's WASM sandbox + an interpreter step budget |

**Why there is no "run it on the server" button.** Curating RLVR data means
executing untrusted, model-generated code. Exposing that as a public endpoint
means hosting a remote code execution service and defending it. Pushing the
execution into the visitor's own browser sandbox removes the attack surface
instead of guarding it — no backend, no queue, no rate limiting, no key to
leak, and nothing of mine for a visitor's code to reach.

**The honest caveat.** WebAssembly has no `subprocess` and no `resource`
module, so the production process-level sandbox cannot exist in a browser.
`web/pyodide_runner.py` substitutes a `sys.settrace` step budget — enough to
stop an off-by-one mutation that turned a loop bound into an infinite loop
from freezing the tab, but *not* the same guarantee as an OS-enforced memory
cap. The page says so where a visitor will read it.

**Why you can trust the live numbers.** The browser runner duplicates the
mutation and dedupe logic rather than importing it, and duplicated logic
drifts. So `tests/test_browser_parity.py` pins the two together on the real
task bank: same verdict and same pass rate for every task, byte-identical
mutations for the same seed, identical dedupe scores. Change a mutation rule
in `src/taskforge/` and forget the browser copy, and CI fails.

```bash
# regenerate the replay data and the browser's copy of the task bank
python scripts/record_run.py

# check the browser runner under plain CPython, no browser needed
python web/pyodide_runner.py data/tasks.jsonl
```

---

## 🔍 Findings

### 1. The "too easy" exclusions are the filter working, not failing

`valid_anagram` and `check_anagram_pair` are the shortest, simplest
solutions in the seed bank — few AST mutation sites exist, so a
substantial fraction of mutated attempts still accidentally pass their
tests. TaskForge correctly excludes both as `excluded_too_easy` rather
than forcing a fail by construction. A curation pipeline that *always*
finds a way to make every task "hard enough" is hiding information a
real target-model evaluation would need to see.

### 2. The canary proves the golden-check fires before any sampling happens

`_canary_broken_golden` is a seed task whose "golden" solution is
deliberately wrong. It is excluded as `excluded_golden_failed` in every
run, with **zero** target-model attempts generated for it — confirmed by
`tests/test_curator.py`, which asserts both the verdict and the empty
attempt list. This exists because a curation pipeline that samples a
target model against a broken task bank produces data that looks fine
and is silently useless.

### 3. A provider failure degrades one attempt, never the run

Because every online provider raises the same `ProviderError`, and
`generate_attempts` catches exactly that type per-attempt (not per-run),
a rate limit mid-run costs you one `offline_mutator_fallback`-labelled
attempt — not a crashed pipeline and a re-run from scratch. This was a
deliberate design constraint from the start, not a fix discovered after
an outage.

---

## ⚠️ Known Limitations

- **The offline mutator is a stand-in, not a model.** It approximates "a
  model that sometimes gets things right" for development and CI without
  API cost; it does not predict what any real target model will actually
  do. Conclusions about *which* tasks are "good RLVR data" are only as
  good as the real provider you point TaskForge at.
- **pass@k with k=3 is a small sample.** A pass rate of 0% over 3 attempts
  and 0% over 30 attempts are not the same claim; raise
  `attempts_per_task` for anything beyond a smoke-test run.
- **Dedup thresholds are fixed, not learned.** `dedupe_threshold: 0.85` is
  a reasonable default, not a calibrated figure — it has not been swept
  against a labelled duplicate/non-duplicate set.
- **The AST mutator only covers five mutation families.** A model's real
  failure modes (misreading the spec, off-by-N for N>1, wrong data
  structure entirely) are broader than comparator/boolop/offbyone/bool/
  return mutations.
- **`openai_compatible` trusts `base_url` as given.** There is no
  allowlist; pointing it at an untrusted endpoint sends your prompts
  there. Treat `target_base_url` the same as any other outbound
  credential-adjacent config.
- **No persistence or incremental runs.** Every invocation re-processes
  the full seed bank; there's no cache keyed on task content, so a
  10,000-task bank against a paid API will re-spend tokens on tasks that
  haven't changed since the last run.

---

## 🛠 Tech Stack

### Core

| Technology | Purpose |
|---|---|
| Python 3.10+ | Core language |
| Pydantic v2 | Typed schema for every record (`SeedTask`, `ExecutionOutcome`, `Attempt`, `CuratedTask`, `RunConfig`) |
| `ast` (stdlib) | Generic mutation + structural dedupe signature |
| `resource` / `subprocess` (stdlib) | Sandboxed, resource-capped execution |
| `urllib` (stdlib) | Gemini + OpenAI-compatible calls — no extra HTTP client dependency |
| Groq SDK *(optional)* | `target_provider: groq` |
| PyYAML | Config file parsing |

### Tooling

| Technology | Purpose |
|---|---|
| pytest | 28 tests: sandbox, mutator, providers, dedupe, full pipeline, browser parity |
| Docker | Non-root containerized run |
| GitHub Actions | CI matrix across Python 3.10 / 3.11 / 3.12 on every push |
| ProcessPoolExecutor | Real parallelism across tasks (subprocess-bound work, not threads) |

---

## 🚀 Getting Started

### Installation

```bash
git clone https://github.com/gbabhi125-svg/task-forge.git
cd task-forge
pip install -e .
```

### Configure (optional — only needed for a real target model)

```bash
cp .env.example .env
# fill in GROQ_API_KEY, GEMINI_API_KEY, or OPENAI_API_KEY depending on
# which target_provider you set in config.yaml
```

### Run

```bash
taskforge --config config.yaml
```

```
Curated 15/18 tasks -> output/curated_dataset.jsonl
Report written to output/report.md
```

### Run with Docker instead

```bash
docker build -t taskforge .
docker run --rm -v $(pwd)/output:/app/output taskforge
```

---

## ⚙️ Configuration

All knobs live in `config.yaml` (or the equivalent `--flag`; CLI flags win
over the config file):

| Key | Meaning |
|---|---|
| `attempts_per_task` | pass@k — how many target-model samples per task |
| `pass_rate_threshold` | a task is "good data" if the target's pass rate is ≤ this (default `0.0`: must fail every attempt) |
| `timeout_s` / `memory_limit_mb` | sandbox limits per attempt |
| `dedupe_threshold` | Jaccard/AST-signature similarity above which a task is dropped as a duplicate |
| `target_provider` | `offline` (default) / `groq` / `gemini` / `openai_compatible` |
| `target_model` | model name for the configured provider |
| `target_base_url` | only used with `target_provider: openai_compatible` |
| `max_workers` | parallel worker processes (match host core count) |
| `seed` | makes offline-mutator sampling reproducible |

### Extending the task bank

Add entries to `data/tasks.jsonl` directly, or edit the readable Python
list in `scripts/build_task_bank.py` and re-run it — avoids hand-escaping
newlines in JSON strings. Each record must validate against
`schema.SeedTask` (`task_id`, `prompt`, `golden_solution`, `test_code`,
`entry_point`, `tags`, `difficulty`); `load_seed_tasks` also rejects
duplicate `task_id`s outright, so a bad merge fails loudly instead of
silently shadowing a task.

---

## 📁 Project Structure

```
task-forge/
│
├── src/taskforge/
│   ├── schema.py         # SeedTask, ExecutionOutcome, Attempt, CuratedTask, RunConfig
│   ├── sandbox.py         # isolated subprocess execution + resource limits
│   ├── providers.py       # groq / gemini / openai_compatible, one typed error
│   ├── target_model.py    # offline AST mutator + provider dispatch + fallback
│   ├── dedupe.py           # shingled-Jaccard (wording) + AST-signature (shape)
│   ├── curator.py          # orchestrates the pipeline, parallel across tasks
│   └── cli.py               # argparse + YAML config entrypoint
│
├── data/tasks.jsonl         # 18-problem seed bank: easy/medium/hard, one
│                             # intentional near-duplicate pair, one
│                             # deliberately-broken golden solution
├── scripts/build_task_bank.py   # regenerates tasks.jsonl from readable Python
│
├── scripts/record_run.py        # captures a real run to web/recorded_run.json
│
├── tests/                    # 28 tests: sandbox, mutator, providers, dedupe,
│                             # pipeline, and browser/CLI verdict parity
├── web/
│   ├── index.html             # showcase page (this live link)
│   ├── pyodide_runner.py      # the pipeline, adapted to run in a browser tab
│   ├── recorded_run.json       # generated: a real production run, for replay
│   └── tasks.jsonl              # generated: copy of data/tasks.jsonl for fetch()
│
├── .github/workflows/ci.yml   # pytest + full pipeline run, Python 3.10/3.11/3.12
├── Dockerfile                  # containerized run, non-root user
├── config.yaml
├── .env.example
└── pyproject.toml
```

---

## 🧪 Tests

```bash
pytest -q
```

**28 tests**, covering:

- Sandbox containment: timeout, OOM, syntax errors, import isolation from
  the working directory
- Mutator genericity and reproducibility across structurally different
  problems
- Provider error handling: missing keys, unknown provider names — without
  making a single real network call
- Dedup correctness on both axes (wording and solution shape)
- A full pipeline run against a disposable task file, asserting the
  duplicate, the broken-golden, and the kept cases all land on the
  correct verdict
- Browser/CLI parity: the in-browser runner must produce the same verdict and
  pass rate as the production pipeline for every seed task, byte-identical
  mutations for a given seed, and identical dedupe scores — so the public demo
  cannot drift from what the CLI actually does
- The browser step budget halting a candidate that loops forever

---

## 👨‍💻 Author

**G B Abhilash**

| | |
|---|---|
| Course | MCA Final Year |
| Institution | PES University, Bengaluru |
| SRN | PES1PG25CA064 |
| Domain | RLVR Data Engineering · LLM Evaluation Infrastructure |

---

## 📄 License

MIT.

---

<div align="center">

**Built with Python · Pydantic · pytest · Docker**

*Every number in this README comes from an actual pipeline run against the
checked-in seed task bank — none is estimated.*

</div>

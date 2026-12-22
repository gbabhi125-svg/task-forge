"""The browser demo must not be allowed to lie.

web/pyodide_runner.py duplicates the mutation and dedupe logic because
WebAssembly has no subprocess sandbox to import (see that file's header).
Duplicated logic drifts, and a demo that silently drifts from the real
pipeline is worse than no demo — so these tests pin the two together on
the actual seed task bank:

  * every task gets the same verdict and the same pass rate
  * the headline counts match
  * the mutator produces byte-identical candidates for the same seed

If someone changes a mutation rule or a threshold in src/taskforge/ and
forgets the browser copy, these fail.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from taskforge import dedupe as real_dedupe
from taskforge import target_model as real_target
from taskforge.curator import run_pipeline
from taskforge.schema import RunConfig

RUNNER_PATH = Path(__file__).resolve().parents[1] / "web" / "pyodide_runner.py"
TASKS_PATH = Path(__file__).resolve().parents[1] / "data" / "tasks.jsonl"


def _load_browser_runner():
    """Import web/pyodide_runner.py by path; it is not part of the package."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("pyodide_runner", RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def browser():
    return _load_browser_runner()


@pytest.fixture(scope="module")
def seed_tasks():
    return [
        json.loads(line)
        for line in TASKS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


@pytest.fixture(scope="module")
def real_results():
    cfg = RunConfig(tasks_path=str(TASKS_PATH), output_path="/dev/null", report_path="/dev/null")
    return {c.task_id: c for c in run_pipeline(cfg)}


@pytest.fixture(scope="module")
def browser_results(browser, seed_tasks):
    final = None
    for event in browser.curate(seed_tasks):
        if event["type"] == "done":
            final = event
    assert final is not None, "browser runner never emitted a done event"
    return {r["task_id"]: r for r in final["results"]}, final


def test_every_task_gets_the_same_verdict(real_results, browser_results):
    browser_by_id, _ = browser_results
    assert set(browser_by_id) == set(real_results)
    mismatches = {
        task_id: (real_results[task_id].verdict, browser_by_id[task_id]["verdict"])
        for task_id in real_results
        if real_results[task_id].verdict != browser_by_id[task_id]["verdict"]
    }
    assert not mismatches, f"verdict drift between pipeline and browser demo: {mismatches}"


def test_every_task_gets_the_same_pass_rate(real_results, browser_results):
    browser_by_id, _ = browser_results
    for task_id, real in real_results.items():
        assert real.target_pass_rate == pytest.approx(
            browser_by_id[task_id]["pass_rate"]
        ), f"pass-rate drift on {task_id}"


def test_headline_counts_match(real_results, browser_results):
    _, final = browser_results
    real_kept = sum(1 for c in real_results.values() if c.verdict == "kept")
    assert final["kept"] == real_kept
    assert final["total"] == len(real_results)


def test_mutator_is_byte_identical_for_the_same_seed(browser, seed_tasks):
    for task in seed_tasks:
        for i in range(3):
            seed = f"1337:{task['task_id']}:{i}"
            mine = browser.mutate_offline(task["golden_solution"], random.Random(seed))
            theirs = real_target.mutate_offline(task["golden_solution"], random.Random(seed))
            assert mine == theirs, f"mutation drift on {task['task_id']} attempt {i}"


def test_dedupe_scores_are_identical(browser, seed_tasks):
    mine = browser.DedupeIndex(threshold=0.85)
    theirs = real_dedupe.DedupeIndex(threshold=0.85)
    for task in seed_tasks:
        my_dup, my_score = mine.find_duplicate(
            task["task_id"], task["prompt"], task["golden_solution"]
        )
        their_dup, their_score = theirs.find_duplicate(
            task["task_id"], task["prompt"], task["golden_solution"]
        )
        assert my_dup == their_dup
        assert my_score == pytest.approx(their_score)


def test_running_the_source_as_main_is_safe_in_the_browser(monkeypatch):
    """Regression: the page loads this file by executing its source, which
    makes __name__ "__main__" inside Pyodide as well. Before the platform
    guard, that fired the CLI block and the live demo died looking for
    data/tasks.jsonl in a filesystem that has no such file."""
    import sys as _sys

    monkeypatch.setattr(_sys, "platform", "emscripten")
    namespace = {"__name__": "__main__"}
    exec(compile(RUNNER_PATH.read_text(encoding="utf-8"), str(RUNNER_PATH), "exec"), namespace)
    assert "curate" in namespace and "start_run" in namespace


def test_step_limit_stops_a_runaway_candidate(browser):
    """An off-by-one mutation can turn a loop bound into an infinite loop.
    In the browser there is no RLIMIT_CPU, so the step budget is what keeps
    a visitor's tab alive. That guarantee gets its own test."""
    outcome = browser.run_candidate(
        "def f():\n    while True:\n        pass\n",
        "f()\n",
        step_limit=5_000,
    )
    assert outcome["passed"] is False
    assert outcome["status"] == "timeout"

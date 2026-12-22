import json

import pytest

from taskforge.curator import load_seed_tasks, run_pipeline, write_outputs
from taskforge.schema import RunConfig


@pytest.fixture
def tasks_file(tmp_path):
    tasks = [
        dict(
            task_id="add",
            prompt="add two numbers",
            golden_solution="def add(a, b):\n    return a + b\n",
            test_code="assert add(2, 3) == 5\n",
            entry_point="add", tags=[], difficulty="easy",
        ),
        dict(
            task_id="add_dup",
            prompt="add two numbers together please",
            golden_solution="def add_two(x, y):\n    return x + y\n",
            test_code="assert add_two(2, 3) == 5\n",
            entry_point="add_two", tags=[], difficulty="easy",
        ),
        dict(
            task_id="broken_golden",
            prompt="square a number",
            golden_solution="def square(x):\n    return x + x\n",
            test_code="assert square(4) == 16\n",
            entry_point="square", tags=[], difficulty="easy",
        ),
    ]
    path = tmp_path / "tasks.jsonl"
    with path.open("w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    return str(path)


def test_load_seed_tasks_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps(dict(task_id="x", prompt="p", golden_solution="def f():\n return 1\n",
                         test_code="assert f()==1\n", entry_point="f", tags=[], difficulty="easy")) + "\n"
        + json.dumps(dict(task_id="x", prompt="p2", golden_solution="def f():\n return 2\n",
                           test_code="assert f()==2\n", entry_point="f", tags=[], difficulty="easy")) + "\n"
    )
    with pytest.raises(ValueError, match="duplicate task_id"):
        load_seed_tasks(str(path))


def test_pipeline_end_to_end(tmp_path, tasks_file):
    cfg = RunConfig(
        tasks_path=tasks_file,
        output_path=str(tmp_path / "out.jsonl"),
        report_path=str(tmp_path / "report.md"),
        attempts_per_task=3,
        max_workers=1,
        dedupe_threshold=0.5,
    )
    curated = run_pipeline(cfg)
    by_id = {c.task_id: c for c in curated}

    assert by_id["broken_golden"].verdict == "excluded_golden_failed"
    # whichever of add/add_dup is processed second should be caught as a duplicate
    verdicts = {by_id["add"].verdict, by_id["add_dup"].verdict}
    assert "excluded_duplicate" in verdicts

    write_outputs(curated, cfg)
    with open(cfg.output_path) as f:
        lines = f.readlines()
    kept_ids = {json.loads(l)["task_id"] for l in lines}
    assert kept_ids == {c.task_id for c in curated if c.verdict == "kept"}
    assert "broken_golden" not in kept_ids

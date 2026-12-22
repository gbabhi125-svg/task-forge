from taskforge.sandbox import run_candidate, check_syntax


def test_passing_solution():
    outcome = run_candidate(
        "def add(a, b):\n    return a + b\n",
        "assert add(2, 3) == 5\n",
    )
    assert outcome.passed
    assert outcome.error_kind is None


def test_failing_solution_is_assertion_error():
    outcome = run_candidate(
        "def add(a, b):\n    return a - b\n",
        "assert add(2, 3) == 5\n",
    )
    assert not outcome.passed
    assert outcome.error_kind == "assertion_error"


def test_syntax_error_is_caught_before_running():
    outcome = run_candidate(
        "def add(a, b)\n    return a + b\n",  # missing colon
        "assert add(2, 3) == 5\n",
    )
    assert not outcome.passed
    assert outcome.error_kind == "compile_error"
    assert check_syntax("def f(:") is not None
    assert check_syntax("def f():\n    return 1\n") is None


def test_infinite_loop_times_out():
    outcome = run_candidate(
        "def add(a, b):\n    while True:\n        pass\n",
        "assert add(2, 3) == 5\n",
        timeout_s=1.0,
    )
    assert not outcome.passed
    assert outcome.timed_out
    assert outcome.error_kind == "timeout"


def test_memory_hog_is_contained():
    outcome = run_candidate(
        "def add(a, b):\n"
        "    hog = []\n"
        "    while True:\n"
        "        hog.append(bytearray(10 * 1024 * 1024))\n",
        "assert add(2, 3) == 5\n",
        timeout_s=5.0,
        memory_limit_mb=64,
    )
    assert not outcome.passed
    # either killed for OOM or raised MemoryError inside the sandbox --
    # both are acceptable containment outcomes, the key property is it
    # did not hang or crash the test runner itself.
    assert outcome.error_kind in ("oom", "runtime_error")


def test_candidate_cannot_import_planted_module(tmp_path, monkeypatch):
    # -I isolated mode must stop a candidate from importing a module
    # planted in the current working directory.
    planted = tmp_path / "os.py"
    planted.write_text("raise RuntimeError('planted module executed!')\n")
    monkeypatch.chdir(tmp_path)
    outcome = run_candidate(
        "import os\n\ndef add(a, b):\n    return a + b\n",
        "assert add(2, 3) == 5\n",
    )
    assert outcome.passed, outcome.stderr

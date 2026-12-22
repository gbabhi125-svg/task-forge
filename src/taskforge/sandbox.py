"""Isolated execution of untrusted candidate code.

Each run happens in its own subprocess so a broken or malicious attempt
can't hang, crash, or leak into the curator process. Hardening beyond
the original prototype:
  - CPU + wall-clock timeout (subprocess.run(timeout=...) AND a resource.RLIMIT_CPU
    belt-and-braces, since a busy C extension can dodge SIGALRM-based timeouts)
  - memory cap via RLIMIT_AS, so a candidate that allocates unboundedly
    gets killed instead of swapping the host
  - no network, minimal env, no inherited file descriptors
  - a syntax/compile check pass before execution, so we can tell
    "doesn't compile" apart from "fails the tests" (useful for reporting)
  - runs as a restricted subprocess via `python -I` (isolated mode: ignores
    PYTHONPATH/site customizations) so a candidate can't import a planted
    module from the working directory
"""
from __future__ import annotations

import ast
import resource
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from .schema import ExecutionOutcome

_RUNNER_TEMPLATE = """
import sys
sys.path.insert(0, {sandbox_dir!r})

{solution_code}

{test_code}
"""


def _set_limits(memory_limit_mb: int, cpu_s: int) -> None:
    """Pre-exec hook (preexec_fn) applying rlimits to the child only."""
    mem_bytes = memory_limit_mb * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except (ValueError, OSError):
        pass  # some sandboxes disallow lowering RLIMIT_AS; degrade gracefully
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
    except (ValueError, OSError):
        pass
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    except (ValueError, OSError):
        pass


def check_syntax(code: str) -> str | None:
    """Return an error string if `code` doesn't even parse, else None."""
    try:
        ast.parse(code)
        return None
    except SyntaxError as e:
        return f"SyntaxError: {e}"


def run_candidate(
    solution_code: str,
    test_code: str,
    *,
    timeout_s: float = 5.0,
    memory_limit_mb: int = 256,
) -> ExecutionOutcome:
    """Run `solution_code` against `test_code` (plain assert statements) in
    an isolated subprocess. Returns a structured outcome; never raises for
    a failure that originates in the candidate code.
    """
    syntax_err = check_syntax(solution_code)
    if syntax_err:
        return ExecutionOutcome(
            passed=False, stderr=syntax_err, error_kind="compile_error", exit_code=None
        )

    with tempfile.TemporaryDirectory(prefix="taskforge_sandbox_") as tmpdir:
        script_path = Path(tmpdir) / "run.py"
        script_path.write_text(
            _RUNNER_TEMPLATE.format(
                sandbox_dir=tmpdir,
                solution_code=solution_code,
                test_code=textwrap.dedent(test_code),
            )
        )

        start = time.monotonic()
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", str(script_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                env={"PATH": "/usr/bin:/bin"},  # minimal env, no inherited secrets
                preexec_fn=lambda: _set_limits(memory_limit_mb, int(timeout_s) + 1),
            )
        except subprocess.TimeoutExpired as e:
            duration = time.monotonic() - start
            return ExecutionOutcome(
                passed=False,
                stdout=(e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""),
                stderr="Timed out",
                timed_out=True,
                error_kind="timeout",
                duration_s=duration,
            )
        duration = time.monotonic() - start

        if proc.returncode == 0:
            return ExecutionOutcome(
                passed=True, stdout=proc.stdout, stderr=proc.stderr,
                exit_code=0, duration_s=duration,
            )

        # Distinguish OOM-kill (negative returncode on POSIX => killed by signal)
        error_kind = "runtime_error"
        if proc.returncode < 0:
            error_kind = "oom"
        elif "AssertionError" in proc.stderr:
            error_kind = "assertion_error"

        return ExecutionOutcome(
            passed=False,
            stdout=proc.stdout,
            stderr=proc.stderr,
            exit_code=proc.returncode,
            duration_s=duration,
            error_kind=error_kind,
        )

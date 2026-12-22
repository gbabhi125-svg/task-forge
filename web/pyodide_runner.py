"""Browser-side curation runner for the TaskForge showcase page.

This file is what actually executes when a visitor clicks "Run live in your
browser". It is loaded into Pyodide (CPython compiled to WebAssembly) and runs
entirely inside the visitor's own browser tab — nothing is sent to a server,
and no server executes any model-generated code.

WHY THIS FILE EXISTS SEPARATELY FROM src/taskforge/
---------------------------------------------------
The production pipeline isolates every candidate in its own OS subprocess with
hard RLIMIT_CPU / RLIMIT_AS / RLIMIT_NPROC caps (see src/taskforge/sandbox.py).
WebAssembly has no `subprocess` and no `resource` module, so that sandbox
cannot exist in a browser. Rather than pretend otherwise, this runner:

  * reuses the *identical* mutation and dedupe logic as the real pipeline
    (same AST transforms, same string-seeded RNG, same Jaccard + AST-signature
    dedupe, same thresholds) — so verdicts match, and
    tests/test_browser_parity.py asserts that on every seed task, and
  * replaces the subprocess sandbox with the browser's own WebAssembly
    sandbox plus a `sys.settrace` step limit, which stops a mutated candidate
    from hanging the tab in an infinite loop.

So: the curation *decisions* you see in the browser are the real ones. The
*isolation guarantees* are the browser's, not the pipeline's. The production
sandbox runs in the CLI. The page states this plainly too.
"""
from __future__ import annotations

import ast
import copy
import json
import random
import re
import sys

# ─────────────────────────────────────────────────────────────────────
# Mutation — byte-for-byte the same transforms as
# src/taskforge/target_model.py, so the browser demo mutates identically.
# ─────────────────────────────────────────────────────────────────────

CMP_FLIPS = {
    ast.Lt: ast.GtE, ast.GtE: ast.Lt,
    ast.Gt: ast.LtE, ast.LtE: ast.Gt,
    ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
}
BOOLOP_FLIPS = {ast.And: ast.Or, ast.Or: ast.And}


class _GenericMutator(ast.NodeTransformer):
    """Applies exactly one randomly-chosen mutation somewhere in the tree."""

    def __init__(self, rng: random.Random):
        self.rng = rng
        self.candidates = []

    def visit_Compare(self, node):
        self.generic_visit(node)
        for i, op in enumerate(node.ops):
            if type(op) in CMP_FLIPS:
                self.candidates.append(("cmp", node, {"index": i}))
        return node

    def visit_BoolOp(self, node):
        self.generic_visit(node)
        if type(node.op) in BOOLOP_FLIPS:
            self.candidates.append(("boolop", node, {}))
        return node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            self.candidates.append(("offbyone", node, {}))
        return node

    def visit_Return(self, node):
        self.generic_visit(node)
        if node.value is not None:
            self.candidates.append(("return_corrupt", node, {}))
        return node

    def visit_Constant(self, node):
        if isinstance(node.value, bool):
            self.candidates.append(("bool_flip", node, {}))
        return node

    def apply_one(self, tree) -> bool:
        self.visit(tree)
        if not self.candidates:
            return False
        kind, node, meta = self.rng.choice(self.candidates)
        if kind == "cmp":
            i = meta["index"]
            node.ops[i] = CMP_FLIPS[type(node.ops[i])]()
        elif kind == "boolop":
            node.op = BOOLOP_FLIPS[type(node.op)]()
        elif kind == "offbyone":
            node.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
        elif kind == "return_corrupt":
            node.value = ast.BinOp(
                left=node.value, op=ast.Add(), right=ast.Constant(value=1)
            )
        elif kind == "bool_flip":
            node.value = not node.value
        ast.fix_missing_locations(tree)
        return True


def mutate_offline(golden_solution: str, rng: random.Random) -> str:
    tree = ast.parse(golden_solution)
    mutator = _GenericMutator(rng)
    mutated = copy.deepcopy(tree)
    mutator.apply_one(mutated)
    try:
        return ast.unparse(mutated)
    except Exception:
        return golden_solution


# ─────────────────────────────────────────────────────────────────────
# Dedupe — same two independent axes as src/taskforge/dedupe.py.
# ─────────────────────────────────────────────────────────────────────

_WORD_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


def _shingles(text: str, n: int = 3) -> set:
    tokens = [t.lower() for t in _WORD_RE.findall(text)]
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i: i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def ast_signature(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    return " ".join(type(n).__name__ for n in ast.walk(tree))


class DedupeIndex:
    def __init__(self, threshold: float):
        self.threshold = threshold
        self._prompt_shingles = []
        self._solution_sigs = []

    def find_duplicate(self, task_id: str, prompt: str, golden_solution: str):
        p_shingles = _shingles(prompt)
        s_shingles = _shingles(ast_signature(golden_solution), n=5)

        best_id, best_score = None, 0.0
        for other_id, other_p in self._prompt_shingles:
            score = jaccard(p_shingles, other_p)
            if score > best_score:
                best_score, best_id = score, other_id
        for other_id, other_s in self._solution_sigs:
            score = jaccard(s_shingles, other_s)
            if score > best_score:
                best_score, best_id = score, other_id

        is_dup = best_score >= self.threshold
        self._prompt_shingles.append((task_id, p_shingles))
        self._solution_sigs.append((task_id, s_shingles))
        return (best_id if is_dup else None), best_score


# ─────────────────────────────────────────────────────────────────────
# Execution — the browser's stand-in for the subprocess sandbox.
# ─────────────────────────────────────────────────────────────────────

DEFAULT_STEP_LIMIT = 300_000


class _StepLimitExceeded(Exception):
    pass


def run_candidate(code: str, test_code: str, step_limit: int = DEFAULT_STEP_LIMIT) -> dict:
    """Execute a candidate against its tests, bounded by a line-step budget.

    Returns the same shape of outcome the production sandbox reports, so the
    UI and the parity test can treat both identically. The step budget stands
    in for RLIMIT_CPU: it stops an off-by-one mutation that turned a loop
    bound into an infinite loop from freezing the visitor's tab.
    """
    namespace: dict = {}
    steps = [0]

    def tracer(frame, event, arg):
        steps[0] += 1
        if steps[0] > step_limit:
            raise _StepLimitExceeded()
        return tracer

    previous = sys.gettrace()
    try:
        compiled_code = compile(code, "<candidate>", "exec")
        compiled_tests = compile(test_code, "<tests>", "exec")
    except SyntaxError as e:
        return {"passed": False, "status": "syntax_error", "detail": str(e)}

    sys.settrace(tracer)
    try:
        exec(compiled_code, namespace)
        exec(compiled_tests, namespace)
        return {"passed": True, "status": "passed", "detail": ""}
    except _StepLimitExceeded:
        return {"passed": False, "status": "timeout",
                "detail": f"exceeded {step_limit:,} interpreter steps"}
    except AssertionError as e:
        return {"passed": False, "status": "assertion_failed", "detail": str(e) or "assertion failed"}
    except RecursionError as e:
        return {"passed": False, "status": "recursion_error", "detail": str(e)}
    except Exception as e:
        return {"passed": False, "status": "error", "detail": f"{type(e).__name__}: {e}"}
    finally:
        sys.settrace(previous)


# ─────────────────────────────────────────────────────────────────────
# The pipeline, as a generator of UI events.
# ─────────────────────────────────────────────────────────────────────

def curate(
    tasks: list,
    *,
    k: int = 3,
    pass_rate_threshold: float = 0.0,
    dedupe_threshold: float = 0.85,
    seed: int = 1337,
    step_limit: int = DEFAULT_STEP_LIMIT,
):
    """Yield one event dict per pipeline step, in input order.

    Mirrors curator._process_one + the dedupe pass, minus the process pool
    (a browser tab is single-threaded, and determinism matters more here
    than throughput).
    """
    yield {"type": "start", "total": len(tasks)}

    results = []
    for task in tasks:
        task_id = task["task_id"]
        yield {"type": "task_start", "task_id": task_id,
               "difficulty": task.get("difficulty", "unknown")}

        golden = run_candidate(task["golden_solution"], task["test_code"], step_limit)
        yield {"type": "golden", "task_id": task_id,
               "passed": golden["passed"], "status": golden["status"]}

        if not golden["passed"]:
            record = {"task_id": task_id, "difficulty": task.get("difficulty", "unknown"),
                      "pass_rate": 0.0, "verdict": "excluded_golden_failed",
                      "golden_status": golden["status"]}
            results.append((task, record))
            yield {"type": "verdict", **record}
            continue

        passed_count = 0
        for i in range(k):
            rng = random.Random(f"{seed}:{task_id}:{i}")
            candidate = mutate_offline(task["golden_solution"], rng)
            outcome = run_candidate(candidate, task["test_code"], step_limit)
            passed_count += bool(outcome["passed"])
            yield {"type": "attempt", "task_id": task_id, "index": i, "k": k,
                   "passed": outcome["passed"], "status": outcome["status"],
                   "detail": outcome["detail"][:120]}

        pass_rate = passed_count / k if k else 0.0
        verdict = "kept" if pass_rate <= pass_rate_threshold else "excluded_too_easy"
        record = {"task_id": task_id, "difficulty": task.get("difficulty", "unknown"),
                  "pass_rate": pass_rate, "verdict": verdict,
                  "golden_status": golden["status"]}
        results.append((task, record))
        yield {"type": "verdict", **record}

    # Dedupe pass runs after filtering, over kept tasks only, in input order.
    index = DedupeIndex(threshold=dedupe_threshold)
    final = []
    for task, record in results:
        if record["verdict"] != "kept":
            final.append(record)
            continue
        dup_of, score = index.find_duplicate(
            record["task_id"], task["prompt"], task["golden_solution"]
        )
        record = dict(record, near_duplicate_score=round(score, 3))
        if dup_of is not None:
            record["verdict"] = "excluded_duplicate"
            record["duplicate_of"] = dup_of
            yield {"type": "dedupe", "task_id": record["task_id"],
                   "duplicate_of": dup_of, "score": round(score, 3)}
        final.append(record)

    by_verdict: dict = {}
    for record in final:
        by_verdict[record["verdict"]] = by_verdict.get(record["verdict"], 0) + 1

    yield {"type": "done", "total": len(final),
           "kept": by_verdict.get("kept", 0),
           "by_verdict": by_verdict, "results": final}


# ─────────────────────────────────────────────────────────────────────
# Thin JS-facing shim: the page starts a run, then pulls one event at a
# time so it can paint each step instead of blocking on the whole run.
# ─────────────────────────────────────────────────────────────────────

_RUN = None


def start_run(tasks_json: str, k: int = 3, seed: int = 1337) -> int:
    global _RUN
    tasks = json.loads(tasks_json)
    _RUN = curate(tasks, k=k, seed=seed)
    return len(tasks)


def next_event() -> str:
    """Return the next event as a JSON string, or "null" when the run ends."""
    if _RUN is None:
        return "null"
    try:
        return json.dumps(next(_RUN))
    except StopIteration:
        return "null"


if __name__ == "__main__" and sys.platform != "emscripten":
    # Lets the same file be checked under plain CPython:
    #   python3 web/pyodide_runner.py data/tasks.jsonl
    #
    # The platform guard matters: the page loads this file by running its
    # source directly, which makes __name__ "__main__" inside Pyodide too.
    # Without the guard, the browser would run the CLI block and fail
    # looking for data/tasks.jsonl in a filesystem that has no such file.
    import pathlib

    path = sys.argv[1] if len(sys.argv) > 1 else "data/tasks.jsonl"
    seed_tasks = [
        json.loads(line)
        for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    for event in curate(seed_tasks):
        if event["type"] in ("verdict", "done", "dedupe"):
            print(json.dumps({key: value for key, value in event.items() if key != "results"}))

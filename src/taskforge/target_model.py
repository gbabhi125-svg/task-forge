"""Generates the target model's attempt(s) at a task.

Two families of mode:
  - Online: a real LLM call, routed through ``providers.call_target_model``
    to one of three providers (Groq, Gemini, or any OpenAI-compatible
    endpoint) — non-deterministic, retried with backoff, rate-limit aware.
    Any failure (missing key, network error, exhausted retries) falls back
    to the offline mutator rather than crashing the run.
  - Offline (default, no key needed): a generic AST-level mutator. It is
    deliberately NOT pattern-matched to specific problems — it walks the
    golden solution's AST and applies one of a fixed set of
    semantic-preserving-looking-but-wrong mutations that apply to *any*
    Python function: comparator flips, off-by-one shifts, boolean-op
    swaps, operand swaps, and return-value corruption. Picking the
    mutation (and whether to apply one at all) is seeded, so offline
    runs are reproducible and pass@k sampling still produces varied
    attempts across the k samples.
"""
from __future__ import annotations

import ast
import copy
import random

from .providers import ProviderError, call_target_model
from .schema import Attempt, ExecutionOutcome
from .sandbox import run_candidate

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
        self.candidates: list[tuple[str, ast.AST, dict]] = []

    # -- pass 1: collect mutation sites --------------------------------
    def visit_Compare(self, node: ast.Compare):
        self.generic_visit(node)
        for i, op in enumerate(node.ops):
            if type(op) in CMP_FLIPS:
                self.candidates.append(("cmp", node, {"index": i}))
        return node

    def visit_BoolOp(self, node: ast.BoolOp):
        self.generic_visit(node)
        if type(node.op) in BOOLOP_FLIPS:
            self.candidates.append(("boolop", node, {}))
        return node

    def visit_BinOp(self, node: ast.BinOp):
        self.generic_visit(node)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            self.candidates.append(("offbyone", node, {}))
        return node

    def visit_Return(self, node: ast.Return):
        self.generic_visit(node)
        if node.value is not None:
            self.candidates.append(("return_corrupt", node, {}))
        return node

    def visit_Constant(self, node: ast.Constant):
        if isinstance(node.value, bool):
            self.candidates.append(("bool_flip", node, {}))
        return node

    def apply_one(self, tree: ast.AST) -> bool:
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
    """Return a plausible-but-wrong rewrite of the golden solution.

    Falls back to the unmodified solution only if no mutation site exists
    at all (e.g. a one-line constant return) — in which case the "target
    model" trivially succeeds, which is the correct, honest behavior
    rather than forcing a fake failure.
    """
    tree = ast.parse(golden_solution)
    mutator = _GenericMutator(rng)
    mutated = copy.deepcopy(tree)
    mutator.apply_one(mutated)
    try:
        return ast.unparse(mutated)
    except Exception:
        return golden_solution


def generate_attempts(
    *,
    task_id: str,
    prompt: str,
    golden_solution: str,
    test_code: str,
    k: int,
    target_provider: str,
    target_model: str,
    target_base_url: str | None,
    timeout_s: float,
    memory_limit_mb: int,
    seed: int,
) -> list[Attempt]:
    """Produce k attempts and immediately score each in the sandbox.

    ``target_provider`` of "offline" always uses the AST mutator. Any other
    value is routed to ``providers.call_target_model`` for a real model
    call; a ``ProviderError`` of any kind (missing key, network failure,
    exhausted retries) falls back to the offline mutator for that attempt
    rather than aborting the run — a flaky target model degrades curation
    quality for that attempt, it does not crash the pipeline.
    """
    attempts: list[Attempt] = []
    for i in range(k):
        rng = random.Random(f"{seed}:{task_id}:{i}")
        if target_provider == "offline":
            code = mutate_offline(golden_solution, rng)
            source = "offline_mutator"
        else:
            try:
                code = call_target_model(
                    target_provider, prompt, target_model, base_url=target_base_url
                )
                source = f"{target_provider}:{target_model}"
            except ProviderError:
                code = mutate_offline(golden_solution, rng)
                source = "offline_mutator_fallback"

        outcome = run_candidate(
            code, test_code, timeout_s=timeout_s, memory_limit_mb=memory_limit_mb
        )
        attempts.append(Attempt(source=source, code=code, outcome=outcome))
    return attempts

"""Near-duplicate detection across curated tasks.

No embedding model needed (keeps this CPU-only and dependency-light):
  - prompts are compared with shingled Jaccard similarity over
    normalized word tokens (robust to rewording of variable names,
    punctuation, whitespace)
  - golden solutions are compared via a structural AST signature
    (node-type sequence), so `def f(a,b): return a+b` and
    `def add(x, y):\n    return x + y` collapse to the same signature
    even though the token text differs

A task is flagged a duplicate of an earlier-kept task if EITHER
similarity clears the threshold, since either signal alone (worded
differently but same solution shape, or same wording with a trivially
rewritten solution) indicates the same underlying problem.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

_WORD_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


def _shingles(text: str, n: int = 3) -> set[str]:
    tokens = [t.lower() for t in _WORD_RE.findall(text)]
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def ast_signature(code: str) -> str:
    """Structure-only fingerprint: sequence of AST node type names, with
    identifiers/constants erased so naming differences don't matter."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    kinds = [type(n).__name__ for n in ast.walk(tree)]
    return " ".join(kinds)


@dataclass
class DedupeIndex:
    threshold: float
    _prompt_shingles: list[tuple[str, set[str]]] = None
    _solution_sigs: list[tuple[str, set[str]]] = None

    def __post_init__(self):
        self._prompt_shingles = []
        self._solution_sigs = []

    def find_duplicate(self, task_id: str, prompt: str, golden_solution: str) -> tuple[str | None, float]:
        """Return (duplicate_of_task_id, score) or (None, best_score_seen)."""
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
        # register this task regardless, so later tasks can be compared to it
        self._prompt_shingles.append((task_id, p_shingles))
        self._solution_sigs.append((task_id, s_shingles))
        return (best_id if is_dup else None), best_score

"""Typed schema for tasks and curation results.

A "task" in the RLVR sense is: prompt + golden solution + a verifiable
check (unit tests). "Good data" is a task where the golden solution is
verifiably correct but the target model's own attempt fails it.
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Difficulty(str, Enum):
    easy = "easy"
    medium = "medium"
    hard = "hard"


class SeedTask(BaseModel):
    """One entry in the raw task bank (data/tasks.jsonl)."""

    task_id: str
    prompt: str = Field(..., min_length=1)
    golden_solution: str = Field(..., min_length=1)
    test_code: str = Field(..., min_length=1, description="pytest-style assertions, run against `solution`")
    entry_point: str = Field(..., description="name of the function under test")
    tags: list[str] = Field(default_factory=list)
    difficulty: Difficulty = Difficulty.medium

    @field_validator("golden_solution", "test_code")
    @classmethod
    def _non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("must not be blank")
        return v


class ExecutionOutcome(BaseModel):
    """Result of running one candidate solution in the sandbox."""

    passed: bool
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    exit_code: Optional[int] = None
    duration_s: float = 0.0
    error_kind: Optional[str] = None  # "compile_error" | "runtime_error" | "assertion_error" | "timeout" | "oom" | None


class Attempt(BaseModel):
    source: str  # "groq:<model>" or "offline_mutator"
    code: str
    outcome: ExecutionOutcome


class CuratedTask(BaseModel):
    """Final output record — exactly the anatomy TaskForge promises downstream."""

    task_id: str
    prompt: str
    golden_solution: str
    test_code: str
    entry_point: str
    tags: list[str]
    difficulty: Difficulty
    golden_outcome: ExecutionOutcome
    target_attempts: list[Attempt]
    target_pass_rate: float = Field(..., ge=0.0, le=1.0)
    verdict: str  # "kept" | "excluded_too_easy" | "excluded_golden_failed" | "excluded_duplicate"
    duplicate_of: Optional[str] = None
    near_duplicate_score: Optional[float] = None


class RunConfig(BaseModel):
    tasks_path: str = "data/tasks.jsonl"
    output_path: str = "output/curated_dataset.jsonl"
    report_path: str = "output/report.md"
    attempts_per_task: int = Field(3, ge=1, le=10, description="pass@k sampling of the target model")
    pass_rate_threshold: float = Field(
        0.0, ge=0.0, le=1.0,
        description="task is 'good data' if target pass rate is <= this (0.0 = must fail every attempt)",
    )
    timeout_s: float = Field(5.0, gt=0)
    memory_limit_mb: int = Field(256, gt=0)
    dedupe_threshold: float = Field(0.85, ge=0.0, le=1.0)

    target_provider: str = Field(
        "offline",
        description="'offline' (AST mutator, default, no key needed) | 'groq' | 'gemini' | 'openai_compatible'",
    )
    target_model: str = "llama-3.1-8b-instant"
    target_base_url: Optional[str] = Field(
        None, description="only used when target_provider='openai_compatible' (OpenRouter, Together, local vLLM/Ollama, ...)"
    )

    seed: int = 1337
    max_workers: int = 2

    @field_validator("target_provider")
    @classmethod
    def _known_provider(cls, v: str) -> str:
        if v not in ("offline", "groq", "gemini", "openai_compatible"):
            raise ValueError(
                f"target_provider must be one of offline/groq/gemini/openai_compatible, got {v!r}"
            )
        return v

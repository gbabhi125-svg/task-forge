"""The curation pipeline: seed tasks -> verified golden -> target attempts
-> filter -> dedupe -> curated dataset + report.
"""
from __future__ import annotations

import json
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .dedupe import DedupeIndex
from .sandbox import run_candidate
from .schema import CuratedTask, RunConfig, SeedTask
from .target_model import generate_attempts

logger = logging.getLogger("taskforge")


def load_seed_tasks(path: str) -> list[SeedTask]:
    tasks = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                tasks.append(SeedTask.model_validate_json(line))
            except Exception as e:
                raise ValueError(f"{path}:{lineno}: invalid task record ({e})") from e
    ids = [t.task_id for t in tasks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate task_id(s) in {path}: {sorted(dupes)}")
    return tasks


def _process_one(task: SeedTask, cfg: RunConfig) -> CuratedTask:
    golden_outcome = run_candidate(
        task.golden_solution, task.test_code,
        timeout_s=cfg.timeout_s, memory_limit_mb=cfg.memory_limit_mb,
    )

    if not golden_outcome.passed:
        return CuratedTask(
            task_id=task.task_id, prompt=task.prompt,
            golden_solution=task.golden_solution, test_code=task.test_code,
            entry_point=task.entry_point, tags=task.tags, difficulty=task.difficulty,
            golden_outcome=golden_outcome, target_attempts=[], target_pass_rate=0.0,
            verdict="excluded_golden_failed",
        )

    attempts = generate_attempts(
        task_id=task.task_id,
        prompt=task.prompt, golden_solution=task.golden_solution, test_code=task.test_code,
        k=cfg.attempts_per_task,
        target_provider=cfg.target_provider, target_model=cfg.target_model,
        target_base_url=cfg.target_base_url,
        timeout_s=cfg.timeout_s, memory_limit_mb=cfg.memory_limit_mb, seed=cfg.seed,
    )
    pass_rate = sum(a.outcome.passed for a in attempts) / len(attempts) if attempts else 0.0

    verdict = "kept" if pass_rate <= cfg.pass_rate_threshold else "excluded_too_easy"

    return CuratedTask(
        task_id=task.task_id, prompt=task.prompt,
        golden_solution=task.golden_solution, test_code=task.test_code,
        entry_point=task.entry_point, tags=task.tags, difficulty=task.difficulty,
        golden_outcome=golden_outcome, target_attempts=attempts,
        target_pass_rate=pass_rate, verdict=verdict,
    )


def run_pipeline(cfg: RunConfig) -> list[CuratedTask]:
    seed_tasks = load_seed_tasks(cfg.tasks_path)
    logger.info("loaded %d seed tasks from %s", len(seed_tasks), cfg.tasks_path)

    results: dict[str, CuratedTask] = {}
    # ProcessPoolExecutor: each task's sandbox runs are CPU-bound subprocess
    # calls, so real parallelism (not threads) matters even on 2 cores.
    with ProcessPoolExecutor(max_workers=cfg.max_workers) as pool:
        futures = {pool.submit(_process_one, t, cfg): t.task_id for t in seed_tasks}
        for fut in as_completed(futures):
            task_id = futures[fut]
            try:
                results[task_id] = fut.result()
            except Exception:
                logger.exception("task %s crashed the pipeline; excluding", task_id)

    # Preserve input order for determinism, then dedupe in that order.
    ordered = [results[t.task_id] for t in seed_tasks if t.task_id in results]

    dedupe_index = DedupeIndex(threshold=cfg.dedupe_threshold)
    final: list[CuratedTask] = []
    for ct in ordered:
        if ct.verdict != "kept":
            final.append(ct)
            continue
        dup_of, score = dedupe_index.find_duplicate(ct.task_id, ct.prompt, ct.golden_solution)
        if dup_of is not None:
            ct = ct.model_copy(update={
                "verdict": "excluded_duplicate",
                "duplicate_of": dup_of,
                "near_duplicate_score": score,
            })
        else:
            ct = ct.model_copy(update={"near_duplicate_score": score})
        final.append(ct)

    return final


def write_outputs(curated: list[CuratedTask], cfg: RunConfig) -> None:
    out_path = Path(cfg.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ct in curated:
            if ct.verdict == "kept":
                f.write(ct.model_dump_json() + "\n")

    report_path = Path(cfg.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    kept = [c for c in curated if c.verdict == "kept"]
    by_verdict: dict[str, int] = {}
    for c in curated:
        by_verdict[c.verdict] = by_verdict.get(c.verdict, 0) + 1

    lines = [
        "# TaskForge curation report",
        "",
        f"- Seed tasks: {len(curated)}",
        f"- Kept (curated RLVR data): {len(kept)}",
        "",
        "## Breakdown",
        "",
    ]
    for verdict, count in sorted(by_verdict.items()):
        lines.append(f"- `{verdict}`: {count}")
    lines += ["", "## Kept tasks", ""]
    for c in kept:
        lines.append(
            f"- `{c.task_id}` — target pass rate {c.target_pass_rate:.0%} "
            f"over {len(c.target_attempts)} attempt(s), difficulty={c.difficulty.value}"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

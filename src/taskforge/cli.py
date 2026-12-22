from __future__ import annotations

import argparse
import logging
import sys

import yaml

from .curator import run_pipeline, write_outputs
from .schema import RunConfig


def _load_config(path: str | None) -> dict:
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="taskforge",
        description="Curate RLVR coding tasks: keep only those a target model fails but a golden solution passes.",
    )
    p.add_argument("--config", help="path to a YAML config file (CLI flags override it)")
    p.add_argument("--tasks", dest="tasks_path", help="seed task bank (JSONL)")
    p.add_argument("--output", dest="output_path", help="curated dataset output (JSONL)")
    p.add_argument("--report", dest="report_path", help="human-readable report (Markdown)")
    p.add_argument("--attempts", dest="attempts_per_task", type=int, help="pass@k samples per task")
    p.add_argument("--pass-rate-threshold", type=float, help="max target pass rate to still count as 'good data'")
    p.add_argument("--timeout", dest="timeout_s", type=float, help="per-attempt sandbox timeout (s)")
    p.add_argument("--memory-limit-mb", type=int, help="per-attempt sandbox memory cap (MB)")
    p.add_argument("--dedupe-threshold", type=float, help="similarity above which tasks are duplicates")
    p.add_argument("--use-groq", action="store_true", help="call a real Groq model instead of the offline mutator")
    p.add_argument("--groq-model", help="Groq model name")
    p.add_argument("--workers", dest="max_workers", type=int, help="parallel worker processes")
    p.add_argument("--seed", type=int, help="RNG seed for offline mutation / sampling order")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    file_cfg = _load_config(args.config)
    cli_overrides = {
        k: v for k, v in vars(args).items()
        if k not in ("config", "verbose") and v is not None and not isinstance(v, bool) or (isinstance(v, bool) and v)
    }
    # argparse store_true defaults to False, which would wrongly override a
    # config-file `use_groq: true`; only let it through when actually set.
    if not args.use_groq:
        cli_overrides.pop("use_groq", None)

    merged = {**file_cfg, **cli_overrides}
    cfg = RunConfig(**merged)

    logging.getLogger("taskforge").info("starting curation run: %s", cfg.model_dump())
    curated = run_pipeline(cfg)
    write_outputs(curated, cfg)

    kept = sum(1 for c in curated if c.verdict == "kept")
    print(f"Curated {kept}/{len(curated)} tasks -> {cfg.output_path}")
    print(f"Report written to {cfg.report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

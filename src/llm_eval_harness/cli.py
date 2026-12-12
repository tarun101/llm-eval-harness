"""CLI entrypoint for running multi-provider LLM evaluations."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from pydantic import ValidationError
import yaml

from llm_eval_harness.models import SuiteReport
from llm_eval_harness.report import render_markdown
from llm_eval_harness.runner import (
    MAX_ATTEMPTS,
    ProviderSetupError,
    UnknownModelError,
    load_models,
    load_suite,
    run_suite,
    select_models,
)

# Exit codes for `eval-harness run`.
EXIT_OK = 0  # every case ran and was graded (graded failures are results, not errors)
EXIT_CASE_ERRORS = 1  # at least one case errored (fatal, transient, truncated, grading)
EXIT_USAGE = 2  # bad arguments, config, or provider setup; no API calls were made

EXIT_CODES_HELP = (
    "exit codes: 0 = all cases graded; 1 = one or more cases errored "
    "(see the Errors column); 2 = usage, config, or provider setup error "
    "(no API calls made)"
)


def _write_reports(report: SuiteReport, json_out: Path | None, md_out: Path | None) -> str:
    """Write JSON/Markdown reports (if requested) and return the Markdown."""
    md = render_markdown(report)
    if md_out:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(md)
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(report.model_dump_json(indent=2))
    return md


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval-harness")
    sub = parser.add_subparsers(dest="command", required=True)

    list_cmd = sub.add_parser("list-models", help="List configured models")
    list_cmd.add_argument("--config", type=Path, default=Path("configs/models.yaml"))

    run_cmd = sub.add_parser("run", help="Run an evaluation suite", epilog=EXIT_CODES_HELP)
    run_cmd.add_argument("--suite", type=Path, required=True)
    run_cmd.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    run_cmd.add_argument("--models", type=str, default="", help="Comma-separated model IDs")
    run_cmd.add_argument("--dry-run", action="store_true", help="Use offline mock responses")
    run_cmd.add_argument("--json-out", type=Path, default=None)
    run_cmd.add_argument("--md-out", type=Path, default=None)
    run_cmd.add_argument(
        "--retries",
        type=int,
        default=MAX_ATTEMPTS - 1,
        help="Retries per case on transient errors, with Retry-After / exponential "
        f"backoff (default: {MAX_ATTEMPTS - 1})",
    )

    args = parser.parse_args(argv)

    try:
        models = load_models(args.config)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        print(f"error: invalid model config {args.config}: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if args.command == "list-models":
        for cfg in models:
            print(f"{cfg.id}\t{cfg.provider}\t{cfg.model}")
        return EXIT_OK

    if args.retries < 0:
        print("error: --retries must be >= 0", file=sys.stderr)
        return EXIT_USAGE
    try:
        models = select_models(models, args.models.split(","))
    except UnknownModelError as exc:
        print(f"error: {exc} (from {args.config})", file=sys.stderr)
        return EXIT_USAGE
    if not models:
        print(f"No models configured in {args.config}", file=sys.stderr)
        return EXIT_USAGE

    try:
        suite = load_suite(args.suite)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        print(f"error: invalid suite {args.suite}: {exc}", file=sys.stderr)
        return EXIT_USAGE

    # Persist a partial report after every case so an interrupted or crashed
    # run still leaves results on disk.
    latest: list[SuiteReport] = []

    def on_progress(partial: SuiteReport) -> None:
        latest[:] = [partial]
        _write_reports(partial, args.json_out, args.md_out)

    try:
        report = run_suite(
            suite,
            models,
            dry_run=args.dry_run,
            on_progress=on_progress,
            max_attempts=args.retries + 1,
        )
    except ProviderSetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except BaseException:
        if latest:
            _write_reports(latest[0], args.json_out, args.md_out)
            print("Run aborted; partial report written.", file=sys.stderr)
        raise

    md = _write_reports(report, args.json_out, args.md_out)
    print(md)

    errored = [s for s in report.summaries if s.errored_cases]
    if errored:
        for s in errored:
            detail = f" (stopped: {s.fatal_error})" if s.fatal_error else ""
            print(
                f"error: {s.model_id}: {s.errored_cases}/{s.total_cases} case(s) errored{detail}",
                file=sys.stderr,
            )
        return EXIT_CASE_ERRORS
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())

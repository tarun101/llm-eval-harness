"""CLI entrypoint for running multi-provider LLM evaluations."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from llm_eval_harness.models import SuiteReport
from llm_eval_harness.report import render_markdown
from llm_eval_harness.runner import (
    UnknownModelError,
    load_models,
    load_suite,
    run_suite,
    select_models,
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

    run_cmd = sub.add_parser("run", help="Run an evaluation suite")
    run_cmd.add_argument("--suite", type=Path, required=True)
    run_cmd.add_argument("--config", type=Path, default=Path("configs/models.yaml"))
    run_cmd.add_argument("--models", type=str, default="", help="Comma-separated model IDs")
    run_cmd.add_argument("--dry-run", action="store_true", help="Use offline mock responses")
    run_cmd.add_argument("--json-out", type=Path, default=None)
    run_cmd.add_argument("--md-out", type=Path, default=None)

    args = parser.parse_args(argv)

    if args.command == "list-models":
        for cfg in load_models(args.config):
            print(f"{cfg.id}\t{cfg.provider}\t{cfg.model}")
        return 0

    models = load_models(args.config)
    try:
        models = select_models(models, args.models.split(","))
    except UnknownModelError as exc:
        print(f"error: {exc} (from {args.config})", file=sys.stderr)
        return 2
    if not models:
        print(f"No models configured in {args.config}", file=sys.stderr)
        return 2

    suite = load_suite(args.suite)

    # Persist a partial report after every case so an interrupted or crashed
    # run still leaves results on disk.
    latest: list[SuiteReport] = []

    def on_progress(partial: SuiteReport) -> None:
        latest[:] = [partial]
        _write_reports(partial, args.json_out, args.md_out)

    try:
        report = run_suite(suite, models, dry_run=args.dry_run, on_progress=on_progress)
    except BaseException:
        if latest:
            _write_reports(latest[0], args.json_out, args.md_out)
            print("Run aborted; partial report written.", file=sys.stderr)
        raise

    md = _write_reports(report, args.json_out, args.md_out)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

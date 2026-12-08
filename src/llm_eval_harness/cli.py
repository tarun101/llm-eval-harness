"""CLI entrypoint for running multi-provider LLM evaluations."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from llm_eval_harness.report import render_markdown
from llm_eval_harness.runner import load_models, load_suite, run_suite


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
    if args.models:
        wanted = {m.strip() for m in args.models.split(",") if m.strip()}
        models = [m for m in models if m.id in wanted]
        if not models:
            print(f"No matching models in {args.config}", file=sys.stderr)
            return 2

    suite = load_suite(args.suite)
    report = run_suite(suite, models, dry_run=args.dry_run)
    md = render_markdown(report)
    print(md)

    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(report.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

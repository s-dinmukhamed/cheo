"""Offline AFT corpus checks before a manual upload; no network, no submissions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .validate import validate_file


def _parser():
    parser = argparse.ArgumentParser(description="cheo: offline AFT corpus checks; no uploads")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Validate format, limits and token budget of a JSONL corpus")
    check.add_argument("corpus", type=Path)
    check.add_argument("--epochs", type=int, default=1)
    check.add_argument("--tokenizer", type=Path, help="local tokenizer.json for exact counts (needs `tokenizers`)")
    check.add_argument("--max-findings", type=int, default=50, help="findings to print; 0 prints all")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        report = validate_file(args.corpus, epochs=args.epochs, tokenizer=args.tokenizer)
    except (OSError, ValueError, RuntimeError) as error:
        print(json.dumps({"ok": False, "error": str(error)}), file=sys.stderr)
        return 2
    output = report.as_dict()
    if args.max_findings and len(output["findings"]) > args.max_findings:
        output["findings_truncated"] = len(output["findings"]) - args.max_findings
        output["findings"] = output["findings"][:args.max_findings]
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if report.ok else 1

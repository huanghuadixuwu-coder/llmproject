from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llmbench.reporting import build_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate experiment artifacts into a benchmark summary."
    )
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts",
        help="Directory containing experiment subdirectories.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    artifacts_dir = Path(args.artifacts_dir)
    summary = build_summary(artifacts_dir)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    summary_json = artifacts_dir / "summary.json"
    summary_md = artifacts_dir / "summary.md"

    summary_json.write_text(
        json.dumps(summary["raw"], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    summary_md.write_text(summary["markdown"], encoding="utf-8")

    print(f"Summary written to: {summary_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


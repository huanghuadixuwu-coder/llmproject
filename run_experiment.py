from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llmbench.pipeline import ExperimentRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a configurable fine-tune/quantize/prune benchmark experiment."
    )
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    parser.add_argument(
        "--simulate",
        action="store_true",
        help="Skip external commands and generate placeholder metrics/artifacts.",
    )
    parser.add_argument(
        "--artifact-root",
        default="artifacts",
        help="Root directory for generated experiment outputs.",
    )
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Resume from a previous artifact directory by reusing its experiment id.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    runner = ExperimentRunner(
        config_path=Path(args.config),
        artifact_root=Path(args.artifact_root),
        simulate=args.simulate,
        resume_from=Path(args.resume_from) if args.resume_from else None,
    )
    runner.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


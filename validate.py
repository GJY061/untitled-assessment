"""Independently validate saved artifacts against the current input files."""

import argparse
from pathlib import Path

from rag.io import write_json
from rag.validation import validate_artifacts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    parser.add_argument("--questions", type=Path, default=Path("questions.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    report = validate_artifacts(args.artifacts, args.questions, args.docs)
    write_json(args.artifacts / "validation_report.json", report)
    if report["passed"]:
        print("Validation passed: all artifacts and citations are consistent.")
        return 0
    for issue in report["issues"]:
        print(f"FAIL: {issue}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

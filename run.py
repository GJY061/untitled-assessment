"""Run the full RAG pipeline from local files."""

import argparse
from pathlib import Path

from rag.pipeline import run_pipeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    parser.add_argument("--questions", type=Path, default=Path("questions.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--chunk-size", type=int, default=600, help="Maximum characters per chunk")
    parser.add_argument("--overlap", type=int, default=100, help="Overlapping characters between windows")
    parser.add_argument("--generator", choices=("auto", "extractive", "openai"), default="auto")
    args = parser.parse_args()
    try:
        summary = run_pipeline(args.docs, args.questions, args.artifacts, args.chunk_size, args.overlap, args.generator)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Pipeline error: {error}\n")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

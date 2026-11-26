"""Run the full RAG pipeline from local files."""

import argparse
from pathlib import Path

from rag.pipeline import run_pipeline


def main() -> int:
    # description=__doc__ reuses the module’s opening description in --help
    parser = argparse.ArgumentParser(description=__doc__)
    # adds arguments to the program
    parser.add_argument("--docs", type=Path, default=Path("docs"))
    parser.add_argument("--questions", type=Path, default=Path("questions.json"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--chunk-size", type=int, default=600, help="Maximum characters per chunk")
    parser.add_argument("--overlap", type=int, default=100, help="Overlapping characters between windows")
    # choices=("auto", "extractive", "openai") restricted accepted values
    parser.add_argument("--generator", choices=("auto", "extractive", "openai"), default="extractive")
    # reads the arguments supplied to the process and produces an argparse.Namespace
    # With no options, its values are effectively:
    # args.docs        # Path("docs")
    # args.questions   # Path("questions.json")
    # args.artifacts   # Path("artifacts")
    # args.chunk_size  # 600
    # args.overlap     # 100
    # args.generator   # "extractive"
    args = parser.parse_args()
    try:
        # argparse is sufficient here because this project has a small number of options
        summary = run_pipeline(args.docs, args.questions, args.artifacts, args.chunk_size, args.overlap, args.generator)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Pipeline error: {error}\n")
    return 0 if summary["passed"] else 1

if __name__ == "__main__":
    # Calls main(), then uses its return value as the process exit code.
    raise SystemExit(main())

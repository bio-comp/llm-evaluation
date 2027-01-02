"""Print exact finite-sample shared-error results without network or model calls."""

import argparse
import sys
from pathlib import Path

from llm_evaluation.shared_error_finite import development_bytes, evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path, nargs="?")
    args = parser.parse_args()
    try:
        report = evaluate(
            args.design.read_bytes() if args.design else development_bytes()
        )
        output = report.model_dump_json(indent=2) + "\n"
    except (OSError, ValueError, ArithmeticError) as exc:
        parser.exit(2, f"shared_error_finite_rejected error={type(exc).__name__}\n")
    sys.stdout.write(output)


if __name__ == "__main__":
    main()

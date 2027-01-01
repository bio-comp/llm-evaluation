"""Print exact population covariances for the synthetic shared-error design."""

import argparse
import sys
from pathlib import Path

from llm_evaluation.shared_error_population import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    args = parser.parse_args()
    try:
        report = evaluate(args.design.read_bytes())
    except (OSError, ValueError) as exc:
        parser.exit(
            2,
            f"shared_error_design_rejected error={type(exc).__name__} "
            "expected a readable v1 JSON design with all 16 cells in w,g,s,c order\n",
        )
    sys.stdout.write(report.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()

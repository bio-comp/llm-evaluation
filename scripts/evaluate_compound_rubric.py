"""Preview a synthetic compound-rubric bank offline."""

import argparse
import sys
from pathlib import Path

from llm_evaluation.compound_rubric import load_keys, load_panel, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--keys", type=Path, required=True)
    args = parser.parse_args()
    try:
        panel = load_panel(args.panel.read_bytes())
        result = report(panel, load_keys(args.keys.read_bytes()))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"compound_preview_rejected error={type(exc).__name__}\n")
    sys.stdout.write(result.model_dump_json(indent=2) + "\n")


if __name__ == "__main__":
    main()

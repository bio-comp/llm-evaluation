"""Offline, deterministic preview of a response-sensitivity panel."""

import argparse
from pathlib import Path

from llm_evaluation.response_sensitivity import load_keys, load_panel, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument(
        "--keys", type=Path, help="Optional separately verified objective keys"
    )
    args = parser.parse_args()
    panel = load_panel(args.panel.read_bytes())
    keys = None if args.keys is None else load_keys(args.keys.read_bytes())
    print(report(panel, keys).model_dump_json(indent=2))


if __name__ == "__main__":
    main()

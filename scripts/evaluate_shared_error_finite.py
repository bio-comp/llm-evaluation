"""Print exact finite-sample shared-error results without network or model calls."""

import argparse
import sys
from pathlib import Path

from llm_evaluation.shared_error_finite import (
    MAX_DESIGN_BYTES,
    development_bytes,
    evaluate,
)


def read_design(path: Path) -> bytes:
    # Unbuffered reads avoid prefetching beyond the input bound. Continue
    # after a short read until EOF or the single excess byte is observed.
    raw = bytearray()
    with path.open("rb", buffering=0) as source:
        while len(raw) <= MAX_DESIGN_BYTES:
            chunk = source.read(MAX_DESIGN_BYTES + 1 - len(raw))
            if not chunk:
                break
            raw.extend(chunk)
    return bytes(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path, nargs="?")
    args = parser.parse_args()
    try:
        report = evaluate(
            read_design(args.design) if args.design else development_bytes()
        )
        output = report.model_dump_json(indent=2) + "\n"
    except (OSError, ValueError, ArithmeticError) as exc:
        parser.exit(2, f"shared_error_finite_rejected error={type(exc).__name__}\n")
    sys.stdout.write(output)


if __name__ == "__main__":
    main()

"""Command line evaluation runner: cache hit rate and cost saving."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.seed_data import run_evaluation  # noqa: E402


def main() -> None:
    result = run_evaluation()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Command line corpus seeder."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.seed_data import seed_corpus  # noqa: E402


def main() -> None:
    ingested = seed_corpus()
    print(f"Seeded {len(ingested)} new document(s).")
    for doc in ingested:
        print(f"  {doc['title']}")


if __name__ == "__main__":
    main()

"""Rebuild the policy search index from data/policies.

Run after adding or editing policy files:  python -m scripts.ingest
"""

from app import db
from app.rag.service import ingest


def main() -> None:
    db.init_db()
    store = ingest()
    files = sorted({c.file for c in store.chunks})
    print(f"Indexed {len(store.chunks)} sections from {len(files)} files with {store.embedder.name}:")
    for f in files:
        print(f"  - {f}")


if __name__ == "__main__":
    main()

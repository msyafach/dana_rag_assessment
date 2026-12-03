"""Ingest one or more documents from the command line.

    uv run python scripts/ingest.py "docs/Perpres 76 2013.pdf"
    uv run python scripts/ingest.py some_folder/     # every supported file in a folder
    uv run python scripts/ingest.py "docs/Perpres 76 2013.pdf" --force
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag.ingest import SUPPORTED_SUFFIXES, ingest_file  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("--force", action="store_true",
                    help="re-index even if already indexed (reuses the cached Docling parse)")
    ap.add_argument("--reparse", action="store_true",
                    help="re-run Docling parsing as well (implies --force)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    files: list[Path] = []
    for p in args.paths:
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in SUPPORTED_SUFFIXES)
        else:
            files.append(p)

    for f in files:
        r = ingest_file(f, force=args.force, reparse=args.reparse)
        if r.skipped:
            print(f"= {f.name}: already ingested (doc_id={r.doc_id}); use --force to redo")
        else:
            print(
                f"+ {f.name}: doc_id={r.doc_id} pages={r.num_pages} chunks={r.num_chunks} "
                f"{r.by_modality} in {r.seconds}s"
            )


if __name__ == "__main__":
    main()

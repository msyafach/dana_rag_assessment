"""Ask a question against the indexed documents from the command line.

    uv run python scripts/ask.py "Apa yang dimaksud dengan pengaduan?"
    uv run python scripts/ask.py "..." --provider gemini --model gemini-2.5-flash
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag.service import RAGService  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--provider", choices=["ollama", "gemini", "deepseek"])
    ap.add_argument("--model")
    ap.add_argument("--show-context", action="store_true")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    ans = RAGService().ask(args.question, provider=args.provider, model=args.model)
    print(f"\n[{ans.provider}:{ans.model} | {ans.latency_ms} ms | {' -> '.join(ans.steps)}]\n")
    print(ans.answer)
    print("\nSources:")
    for i, s in enumerate(ans.sources, 1):
        print(f"  [{i}] {s['filename']} p.{s['page_start']} ({s['modality']}, score={s['score']})")
        if args.show_context:
            print("      " + s["text"][:300].replace("\n", " ") + "...")


if __name__ == "__main__":
    main()

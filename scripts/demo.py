"""Run the app in demo mode: the rule-based fake LLM, no API key needed.

    python -m scripts.demo            (or: python scripts/demo.py)

Answers are crude in this mode. It's for clicking through the UI, the approval flow and the
agent trace. Use the real app (uvicorn app.api:app) with ANTHROPIC_API_KEY for real answers.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    os.environ["LLM_PROVIDER"] = "fake"
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import uvicorn

    uvicorn.run("app.api:app", host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()

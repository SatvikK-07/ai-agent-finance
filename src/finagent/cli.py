"""Command-line interface for FinSight."""

from __future__ import annotations

import argparse

from finagent.agent import FinancialAgent
from finagent.config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the FinSight financial agent")
    parser.add_argument("--user", default="cli-user", help="User ID for scoped memory")
    args = parser.parse_args()

    settings = Settings()
    if not settings.llm_enabled:
        raise SystemExit("Set OPENAI_API_KEY before starting the conversational agent.")

    agent = FinancialAgent(settings, args.user)
    print("FinSight ready. Type 'exit' to quit.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            print(f"\nFinSight: {agent.chat(question)}")


if __name__ == "__main__":
    main()


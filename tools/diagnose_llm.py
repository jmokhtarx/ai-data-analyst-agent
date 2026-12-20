"""Run one focused completion through the application client."""

from tools.llm_client import LLMError, _configuration, ask_llm


def main():
    try:
        _, _, key = _configuration()
        print("API key available:", bool(key))
        ask_llm("Reply with OK.", temperature=0.2)
    except LLMError as exc:
        print("Completion failed:", exc)
        return 1
    print("Completion succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

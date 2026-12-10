"""Chat with SolarMind AI in the terminal.

    python -m solarmind.assistant                      # interactive
    python -m solarmind.assistant "How much did Arbuckle produce in July 2024?"

Credentials: `ant auth login` (browser sign-in), or ANTHROPIC_API_KEY in the
environment or in a `.env` file at the project root (gitignored).
"""

import sys

import anthropic

from solarmind.assistant.agent import Assistant, tool_call_summary
from solarmind.assistant.env import load_env

DIM, RESET = "\033[2m", "\033[0m"

SIGN_IN_HELP = """No Claude API credentials found. Either:
  ant auth login                      # browser sign-in, no key needed
or put ANTHROPIC_API_KEY=... in a .env file at the project root."""


def _ask(bot: Assistant, question: str) -> None:
    ans = bot.ask(
        question,
        on_text=lambda t: print(t, end="", flush=True),
        on_tool=lambda c: print(f"\n{DIM}· {tool_call_summary(c)}{RESET}", flush=True),
    )
    if ans.refused:
        print(ans.text)
    print()
    if ans.sources:
        print(f"{DIM}Sources: {'; '.join(ans.sources)}{RESET}")
    if ans.fallback_used:
        print(f"{DIM}(answered by fallback model {ans.served_by}){RESET}")
    u = ans.usage
    print(f"{DIM}[{len(ans.tool_calls)} tool calls · {u.get('input_tokens', 0):,} in "
          f"(+{u.get('cache_read_input_tokens', 0):,} cached) · {u.get('output_tokens', 0):,} out]{RESET}\n")


def main(argv: list[str]) -> int:
    load_env()
    try:
        bot = Assistant()
    except anthropic.AnthropicError as e:   # no credential at all
        print(f"{SIGN_IN_HELP}\n({e})")
        return 1

    try:
        if argv:
            _ask(bot, " ".join(argv))
            return 0
        print("SolarMind AI: ask about production, forecasts, equipment health. "
              "Commands: /reset, /quit\n")
        while True:
            try:
                q = input("you › ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if q in ("/quit", "/exit"):
                return 0
            if q == "/reset":
                bot.reset()
                print("(conversation cleared)\n")
                continue
            if q:
                print("solarmind › ", end="")
                _ask(bot, q)
    except anthropic.AuthenticationError:
        print(SIGN_IN_HELP)
        return 1
    except TypeError as e:                  # the SDK found no credential at all
        if "authentication" not in str(e).lower():
            raise
        print(SIGN_IN_HELP)
        return 1
    except anthropic.APIStatusError as e:
        print(f"\nClaude API error: {e.status_code} {e.message}")
        return 1
    except anthropic.APIConnectionError:
        print("\nCould not reach the Claude API. Check the network connection.")
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

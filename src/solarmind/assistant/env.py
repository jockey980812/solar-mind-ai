"""Load settings from a `.env` file at the project root, if there is one.

Variables already set in the environment win, so a key exported in the shell or a
deployment secret is never overridden by a local file.
"""

from solarmind.config import PROJECT_ROOT


def load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:   # optional dependency
        return
    load_dotenv(PROJECT_ROOT / ".env", override=False)

"""Run limits for one research. Defaults can be overridden in .env; the values are fixed per research
when it starts, and the counters in ResearchState.usage are never reset."""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv(override=True)


def _env_int(name: str, default: int, minimum: int) -> int:
    value = os.getenv(name)
    if not value or not value.strip():
        return default
    try:
        number = int(value)
    except ValueError:
        raise ValueError(f"{name} in .env must be a whole number, got {value!r}.") from None
    if number < minimum:
        raise ValueError(f"{name} in .env must be at least {minimum}, got {number}.")
    return number


@dataclass(frozen=True)
class RunLimits:
    max_searches: int = 15  # individual web searches (each query in a batch counts)
    max_clarification_rounds: int = 5  # every question that waits for the user, plan approval included
    max_retries: int = 3  # re-running a query that failed or came back empty, or a failed planner/writer/email call
    max_manager_runs: int = 10  # the first run plus every resume after an answer
    manager_max_turns: int = 15  # model turns of the manager in one run
    inner_max_turns: int = 4  # model turns of the planner, search, writer or email agent in one run

    @classmethod
    def from_env(cls) -> "RunLimits":
        return cls(
            max_searches=_env_int("MAX_SEARCHES", cls.max_searches, 1),
            max_clarification_rounds=_env_int("MAX_CLARIFICATION_ROUNDS", cls.max_clarification_rounds, 0),
            max_retries=_env_int("MAX_RETRIES", cls.max_retries, 0),
            max_manager_runs=_env_int("MAX_MANAGER_RUNS", cls.max_manager_runs, 1),
            manager_max_turns=_env_int("MANAGER_MAX_TURNS", cls.manager_max_turns, 2),
            inner_max_turns=_env_int("INNER_MAX_TURNS", cls.inner_max_turns, 2),
        )


# Read once when the app starts, so a bad value stops the server with a clear message instead of
# failing every new research.
DEFAULT_LIMITS = RunLimits.from_env()

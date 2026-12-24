"""Says how long a call takes, and which parts of it take the longest."""

import cProfile
import pstats
import time
from collections.abc import Callable, Mapping
from types import FunctionType


def timed[T](
    parts: Mapping[str, FunctionType], call: Callable[[], T]
) -> tuple[T, dict[str, float]]:
    """The answer of the call and the seconds of each part, with all calls inside it."""
    profile = cProfile.Profile()
    started = time.monotonic()
    answer = profile.runcall(call)
    seconds = {"all": time.monotonic() - started}
    found = pstats.Stats(profile).get_stats_profile().func_profiles
    for name, part in parts.items():
        if part.__name__ in found:
            seconds[name] = found[part.__name__].cumtime
    return answer, {name: round(value, 1) for name, value in seconds.items()}

"""Says how long a call takes, and which parts of it take the longest."""

import time
from collections.abc import Callable, Mapping
from types import ModuleType

import torch


def timed[T](
    parts: Mapping[str, tuple[ModuleType, str]], call: Callable[[], T]
) -> tuple[T, dict[str, float]]:
    """The answer of the call and the seconds of each part, with all calls inside it.

    A part is a function, given as the module that uses it and its name there. While
    the call runs, a watched copy stands in its place.
    """
    seconds = dict.fromkeys(("all", *parts), 0.0)

    def watched[**P, A](name: str, part: Callable[P, A]) -> Callable[P, A]:
        def run(*args: P.args, **kwargs: P.kwargs) -> A:
            torch.cuda.synchronize()
            started = time.monotonic()
            answer = part(*args, **kwargs)
            torch.cuda.synchronize()
            seconds[name] += time.monotonic() - started
            return answer

        return run

    real = {place: getattr(*place) for place in parts.values()}
    for name, place in parts.items():
        setattr(*place, watched(name, real[place]))
    try:
        answer = watched("all", call)()
    finally:
        for place, part in real.items():
            setattr(*place, part)
    return answer, {name: round(taken, 1) for name, taken in seconds.items()}

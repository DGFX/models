import sys


class Checks:
    def __init__(self) -> None:
        self.total = 0
        self.failed = 0

    def expect(self, holds: bool, statement: str) -> None:
        self.total += 1
        self.failed += not holds
        print(f"{'ok    ' if holds else 'FAILED'} {statement}", flush=True)

    def finish(self) -> None:
        print(f"{self.total - self.failed} of {self.total} checks hold")
        if self.failed:
            sys.exit(1)

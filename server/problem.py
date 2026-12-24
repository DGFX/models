from datetime import datetime


class Problem(Exception):
    """Its text is the one sentence that the person reads."""

    def __init__(
        self, sentence: str, status: int = 400, opens_at: datetime | None = None
    ) -> None:
        super().__init__(sentence)
        self.sentence = sentence
        self.status = status
        self.opens_at = opens_at

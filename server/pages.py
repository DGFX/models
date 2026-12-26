import json
import sys
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    PrivateAttr,
    field_validator,
    model_validator,
)

from server.problem import Problem

MODELS = Path(__file__).parents[1] / "models"


class Described(BaseModel):
    model_config = ConfigDict(extra="forbid")


SettingValue = bool | int | float | str
Point = tuple[float, float, float]


class NumberSetting(Described):
    id: str
    label: str
    type: Literal["number"]
    default: int | float
    min: int | float
    max: int | float
    step: int | float
    share_of_splats: Annotated[float, Field(gt=0, le=1)] | None = None

    def accepts(self, value: SettingValue) -> bool:
        if isinstance(value, (bool, str)) or not self.min <= value <= self.max:
            return False
        steps = (value - self.min) / self.step
        return abs(steps - round(steps)) < 1e-6

    @property
    def rule(self) -> str:
        return f"{self.label} goes from {self.min:,} to {self.max:,} in steps of {self.step:,}."


class Choice(Described):
    value: str
    label: str


class ChoiceSetting(Described):
    id: str
    label: str
    type: Literal["choice"]
    default: str
    choices: list[Choice]

    def accepts(self, value: SettingValue) -> bool:
        return any(value == choice.value for choice in self.choices)

    @property
    def rule(self) -> str:
        return f"{self.label} has no such choice."


class SwitchSetting(Described):
    id: str
    label: str
    type: Literal["switch"]
    default: bool

    def accepts(self, value: SettingValue) -> bool:
        return isinstance(value, bool)

    @property
    def rule(self) -> str:
        return f"{self.label} is on or off."


Setting = Annotated[
    NumberSetting | ChoiceSetting | SwitchSetting, Field(discriminator="type")
]


class Camera(Described):
    position: Point
    target: Point


class Download(Described):
    url: Annotated[str, Field(pattern=r"^https://\S+$")]
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Sample(Described):
    id: str
    name: str
    credit: str
    credit_url: str
    script: str | None = None
    download: Download | None = None
    camera: Camera | None = None
    settings: dict[str, SettingValue] = {}

    @model_validator(mode="after")
    def comes_from_one_place(self) -> Self:
        if (self.script is None) == (self.download is None):
            raise ValueError("a sample needs a script or a download")
        return self


class Input(Described):
    types: list[Annotated[str, Field(pattern=r"^\.[a-z0-9]+$")]]
    max_bytes: PositiveInt
    max_splats: PositiveInt


class Seconds(Described):
    start: PositiveFloat
    per_million_splats: float = 0
    per_million_of: dict[str, float] = {}


class JobStart(Described):
    app: str
    function: str
    cores: PositiveFloat
    memory_gib: PositiveFloat
    seconds: Seconds


class Baseline(Described):
    name: str
    url: str
    text: str


class MeasuredNumber(Described):
    label: str
    value: str


class Page(Described):
    name: str
    summary: str
    state: Literal["planned", "training", "ready"]
    order: int
    baseline: Baseline | None = None
    input: Input | None = None
    settings: list[Setting] = []
    samples: list[Sample] = []
    numbers: list[MeasuredNumber] = []
    job: JobStart | None = None
    _id: str = PrivateAttr()
    _as_written: dict = PrivateAttr()

    @property
    def id(self) -> str:
        return self._id

    @property
    def as_written(self) -> dict:
        return self._as_written

    @model_validator(mode="after")
    def job_has_what_it_needs(self) -> Self:
        if self.job is None:
            return self
        if self.input is None:
            raise ValueError("a page with a job needs an input")
        numbers = {it.id for it in self.settings if it.type == "number"}
        if not numbers.issuperset(self.job.seconds.per_million_of):
            raise ValueError("per_million_of names a setting that is not a number")
        for sample in self.samples:
            try:
                self.checked_settings(sample.settings)
            except Problem as problem:
                raise ValueError(f"sample {sample.id}: {problem.sentence}") from problem
        return self

    @field_validator("settings")
    @classmethod
    def defaults_are_allowed(cls, settings: list[Setting]) -> list[Setting]:
        for setting in settings:
            if not setting.accepts(setting.default):
                raise ValueError(f"the default of {setting.id} is not allowed")
        return settings

    def checked_settings(
        self, wanted: dict[str, SettingValue]
    ) -> dict[str, SettingValue]:
        known = {setting.id: setting for setting in self.settings}
        for name in wanted:
            if name not in known:
                raise Problem("This model has no such setting.")
        settings = {
            name: wanted.get(name, setting.default) for name, setting in known.items()
        }
        for name, value in settings.items():
            if not known[name].accepts(value):
                raise Problem(known[name].rule)
        return settings


def read_page(file: Path) -> Page:
    written = json.loads(file.read_text())
    page = Page.model_validate(written)
    page._id = file.parent.name
    page._as_written = written
    return page


def read_pages() -> dict[str, Page]:
    pages = [read_page(file) for file in MODELS.glob("*/page.json")]
    return {page.id: page for page in sorted(pages, key=lambda page: page.order)}


def runnable(pages: dict[str, Page], model: str) -> tuple[Page, Input, JobStart]:
    page = pages.get(model)
    if page is None:
        raise Problem("There is no such model.", 404)
    if page.job is None or page.input is None:
        raise Problem("This model does not exist yet, so nothing can run.")
    return page, page.input, page.job


def main() -> None:
    problems = []
    files = sorted(MODELS.glob("*/page.json"))
    for file in files:
        try:
            for sample in read_page(file).samples:
                if sample.script and not (MODELS.parent / sample.script).is_file():
                    raise ValueError(f"there is no file {sample.script}")
        except ValueError as error:
            problems.append(f"{file.relative_to(MODELS.parent)}: {error}")
    if problems:
        sys.exit("\n".join(problems))
    print(f"{len(files)} model pages are fine")


if __name__ == "__main__":
    main()

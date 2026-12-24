from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    text: str
    slots: tuple[str, ...]


JOBS = {
    "repair": Job(
        "Repair the damage inside the mask. Use the clean views. Keep everything else.",
        ("broken render", "clean view A", "mask", "warped photo", "clean view B"),
    ),
    "inpainting": Job(
        "Fill the green area with plain background that matches the second picture. "
        "Keep everything else.",
        ("view with a hole", "finished picture"),
    ),
    "hidden_areas": Job(
        "Fill the green areas so that they fit the photo. Keep everything else.",
        ("render with holes", "photo"),
    ),
}


@dataclass(frozen=True)
class Klein:
    repo: str
    revision: str
    steps: int
    guidance: float


KLEIN = {
    "base": Klein(
        "black-forest-labs/FLUX.2-klein-base-4B",
        "a3b4f4849157f664bdbc776fd7453c2783562f4d",
        steps=50,
        guidance=4.0,
    ),
    "4-step": Klein(
        "black-forest-labs/FLUX.2-klein-4B",
        "e7b7dc27f91deacad38e78976d1f2b499d76a294",
        steps=4,
        guidance=1.0,
    ),
}

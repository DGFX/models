import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import MISSING, asdict, dataclass, field, fields
from statistics import fmean
from typing import Any

import numpy as np

from shared.cameras import Camera

METRICS = {
    "psnr": ("PSNR", ".2f"),
    "ssim": ("SSIM", ".4f"),
    "lpips_alex": ("LPIPS alex", ".4f"),
    "lpips_vgg": ("LPIPS vgg", ".4f"),
    "dreamsim": ("DreamSim", ".4f"),
    "psnr_in_mask": ("PSNR in mask", ".2f"),
    "ssim_in_mask": ("SSIM in mask", ".4f"),
    "lpips_alex_in_mask": ("LPIPS alex in mask", ".4f"),
    "lpips_vgg_in_mask": ("LPIPS vgg in mask", ".4f"),
    "dreamsim_in_mask": ("DreamSim in mask", ".4f"),
    "agreement_psnr": ("Agreement (dB)", ".2f"),
    "agreement_share": ("Seen twice", ".1%"),
    "agreement_conflicts": ("Conflicts", ".1%"),
}
DEFINITIONS = {
    "psnr": "colours from 0 to 1, at most 100 dB so that equal pictures have a number",
    "ssim": "torchmetrics, Gaussian window of 11 pixels with sigma 1.5, data range 1",
    "lpips_alex": "lpips 0.1, AlexNet, colours scaled to -1..1, as gsplat does",
    "lpips_vgg": "lpips 0.1, VGG16, colours left at 0..1, as the published tables of "
    "Gaussian splatting do. Values with colours at -1..1 differ",
    "dreamsim": "dreamsim 0.2.1, the ensemble, the whole picture squeezed to 224 x 224 "
    "pixels, as its authors do",
    "in_mask": "the truth is put in place of every pixel outside the mask, then the "
    "maps of the metric are averaged over the pixels inside",
    "dreamsim_in_mask": "DreamSim has no map, so with the truth outside the mask it "
    "compares the smallest square around the mask, at least 224 pixels wide",
    "agreement_psnr": "each pixel is moved into the neighbouring view with depth and "
    "cameras, and the colours are compared where both views see the same surface",
    "agreement_share": "part of the picture that the neighbouring view sees too, with "
    "depths that differ by less than 1 %",
    "agreement_conflicts": "of the pixels that can be judged, the part where the "
    "neighbouring view looks through the surface",
    "means": "first over the views of a scene, then over the scenes, and only over "
    "views where every method that has this number for some view has it",
}


class EvaluationError(Exception):
    pass


@dataclass(frozen=True)
class Method:
    name: str
    drawing: str | None
    usd_per_run: float | None = None


@dataclass(frozen=True)
class View:
    scene: str
    name: str
    distance: str
    truth: str | None
    pictures: Mapping[str, str | None]
    depths: Mapping[str, str | None] = field(default_factory=dict)
    input: str | None = None
    mask: str | None = None
    camera: Camera | None = None
    splat: str | None = None

    @property
    def label(self) -> str:
        return f"{self.scene} / {self.name}"

    @property
    def camera_size(self) -> tuple[int, int] | None:
        return None if self.camera is None else (self.camera.width, self.camera.height)

    @property
    def files(self) -> tuple[str | None, ...]:
        return (self.truth, self.input, self.mask)


@dataclass(frozen=True)
class Evaluation:
    work: str
    held_out: str
    credit: str
    methods: Mapping[str, Method]
    views: tuple[View, ...]


@dataclass
class Result:
    view: View
    neighbour: str | None = None
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    failures: dict[str, str] = field(default_factory=dict)


def build[T](kind: type[T], values: object, place: str) -> T:
    if not isinstance(values, dict):
        raise EvaluationError(f"evaluation.json: {place} is not an object.")
    known = {
        entry.name: entry.default is MISSING and entry.default_factory is MISSING
        for entry in fields(kind)  # ty: ignore[invalid-argument-type]
    }
    for name, required in known.items():
        if required and name not in values:
            raise EvaluationError(
                f"evaluation.json: {place} has no `{name}`. "
                "Write null if there is none on purpose."
            )
    for name in values:
        if name not in known:
            raise EvaluationError(
                f"evaluation.json: {place} has `{name}`, which is not a known name."
            )
    return kind(**values)


def build_camera(values: object, place: str) -> Camera:
    camera = build(Camera, values, f"the camera of {place}")
    try:
        numbers = np.array(
            [camera.width, camera.height, *camera.focal, *camera.centre], np.float64
        )
        world_to_camera = np.array(camera.world_to_camera, np.float64)
        usable = (
            numbers.shape == (6,)
            and world_to_camera.shape == (4, 4)
            and bool(np.isfinite(numbers).all() and np.isfinite(world_to_camera).all())
            and bool((numbers[:4] > 0).all())
        )
    except (TypeError, ValueError):
        usable = False
    if not usable:
        raise EvaluationError(
            f"evaluation.json: the camera of {place} needs a width, a height, two "
            "focal lengths, two centres and a `world_to_camera` of 4 x 4 numbers."
        )
    return Camera(
        camera.name,
        int(numbers[0]),
        int(numbers[1]),
        (float(numbers[2]), float(numbers[3])),
        (float(numbers[4]), float(numbers[5])),
        world_to_camera,
    )


def build_view(values: object, place: str, methods: Iterable[str]) -> View:
    if isinstance(values, dict) and values.get("camera") is not None:
        values = {**values, "camera": build_camera(values["camera"], place)}
    view = build(View, values, place)
    if view.distance not in ("near", "far"):
        raise EvaluationError(
            f"evaluation.json: {place} has the distance {view.distance!r}. "
            "It must be `near` or `far`, seen from the input."
        )
    for name in ("pictures", "depths"):
        by_method = getattr(view, name)
        if not isinstance(by_method, dict) or not set(by_method) <= set(methods):
            raise EvaluationError(
                f"evaluation.json: `{name}` of {place} must give a file for the "
                f"methods {', '.join(methods)}, and for no others."
            )
    paths = [*view.files, *view.pictures.values(), *view.depths.values()]
    if not all(path is None or (isinstance(path, str) and path) for path in paths):
        raise EvaluationError(
            f"evaluation.json: every file of {place} must be a path or null."
        )
    return view


def read_evaluation(data: bytes) -> Evaluation:
    try:
        content = json.loads(data)
    except ValueError as error:
        raise EvaluationError(f"evaluation.json is not valid JSON: {error}.") from error
    evaluation = build(Evaluation, content, "the file")
    if not isinstance(evaluation.methods, dict) or "ours" not in evaluation.methods:
        raise EvaluationError("evaluation.json: `methods` has no `ours`.")
    if not isinstance(evaluation.views, list) or not evaluation.views:
        raise EvaluationError("evaluation.json: `views` is empty.")
    methods = {
        key: build(Method, values, f"the method `{key}`")
        for key, values in evaluation.methods.items()
    }
    views = tuple(
        build_view(values, f"view {number}", list(methods))
        for number, values in enumerate(evaluation.views, 1)
    )
    labels = [view.label for view in views]
    for label in labels:
        if labels.count(label) > 1:
            raise EvaluationError(f"evaluation.json: {label} is there twice.")
    return Evaluation(
        evaluation.work, evaluation.held_out, evaluation.credit, methods, views
    )


def write_evaluation(evaluation: Evaluation) -> bytes:
    return json.dumps(asdict(evaluation), default=np.ndarray.tolist).encode()


def neighbour_of(view: View, views: Iterable[View]) -> View | None:
    camera = view.camera
    if camera is None:
        return None
    distances = {
        other.label: (float(np.linalg.norm(other.camera.position - camera.position)))
        for other in views
        if other.camera is not None
        and other.label != view.label
        and (other.scene, other.splat) == (view.scene, view.splat)
        and other.camera.world_to_camera[2, :3] @ camera.world_to_camera[2, :3] > 0.7
    }
    if not distances:
        return None
    nearest = min(distances, key=distances.__getitem__)
    return next(other for other in views if other.label == nearest)


def worst_first(results: Iterable[Result]) -> list[Result]:
    def rank(result: Result) -> tuple[int, float]:
        scores = result.scores.get("ours", {})
        if "ours" in result.failures:
            return 0, 0
        for place, metric in ((1, "psnr_in_mask"), (1, "psnr"), (2, "agreement_psnr")):
            if metric in scores:
                return place, scores[metric]
        return 3, 0

    return sorted(results, key=rank)


def results_to_show(results: Iterable[Result]) -> list[Result]:
    ordered = worst_first(results)
    shown = {result.view.label: result for result in ordered[:3]}
    scenes = {result.view.scene for result in shown.values()}
    for result in ordered[3:]:
        if result.view.scene not in scenes:
            scenes.add(result.view.scene)
            shown[result.view.label] = result
    rest = [result for result in ordered if result.view.label not in shown]
    return [*shown.values(), *rest[: max(0, 6 - len(shown))]]


def counted_views(results: Iterable[Result], metric: str) -> list[Result]:
    results = list(results)
    reporting = {
        method
        for result in results
        for method, scores in result.scores.items()
        if metric in scores
    }
    return [
        result
        for result in results
        if reporting
        and all(metric in result.scores.get(method, {}) for method in reporting)
    ]


def scene_means(counted: Iterable[Result], metric: str) -> dict[str, dict[str, float]]:
    values: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for result in counted:
        for method, scores in result.scores.items():
            if metric in scores:
                values[method][result.view.scene].append(scores[metric])
    return {
        method: {scene: fmean(numbers) for scene, numbers in by_scene.items()}
        for method, by_scene in values.items()
    }


def summarise(results: list[Result], methods: Iterable[str]) -> dict[str, Any]:
    means: dict[str, dict[str, float]] = {method: {} for method in methods}
    by_scene: dict[str, dict[str, dict[str, float]]] = {
        method: defaultdict(dict) for method in methods
    }
    ours_minus: dict[str, dict[str, dict[str, float]]] = {
        method: {} for method in methods if method != "ours"
    }
    counted = {}
    for metric in METRICS:
        kept = counted_views(results, metric)
        if not kept:
            continue
        by_method = scene_means(kept, metric)
        counted[metric] = {
            "views": len(kept),
            "scenes": len({result.view.scene for result in kept}),
        }
        for method, scenes in by_method.items():
            means[method][metric] = fmean(scenes.values())
            for scene, mean in scenes.items():
                by_scene[method][scene][metric] = mean
        for method, differences_of in ours_minus.items():
            if method in by_method and "ours" in by_method:
                differences = [
                    by_method["ours"][scene] - mean
                    for scene, mean in by_method[method].items()
                ]
                differences_of[metric] = {
                    "mean": fmean(differences),
                    "lowest_scene": min(differences),
                    "highest_scene": max(differences),
                }
    return {
        "views": len(results),
        "scenes": len({result.view.scene for result in results}),
        "views_without_truth": sum(result.view.truth is None for result in results),
        "failures": {
            method: sum(method in result.failures for result in results)
            for method in methods
        },
        "counted": counted,
        "means": means,
        "ours_minus": ours_minus,
        "by_scene": by_scene,
    }


def report(
    evaluation: Evaluation, results: list[Result], versions: Mapping[str, str]
) -> dict[str, Any]:
    groups = {
        distance: [result for result in results if result.view.distance == distance]
        for distance in ("near", "far")
    }
    return {
        "work": evaluation.work,
        "held_out": evaluation.held_out,
        "credit": evaluation.credit,
        "methods": {
            key: asdict(method)
            | {
                "failures": [
                    {"view": result.view.label, "reason": result.failures[key]}
                    for result in results
                    if key in result.failures
                ]
            }
            for key, method in evaluation.methods.items()
        },
        "groups": {
            distance: summarise(group, evaluation.methods)
            for distance, group in groups.items()
            if group
        },
        "worst_first": [result.view.label for result in worst_first(results)],
        "views": [
            {
                "scene": result.view.scene,
                "name": result.view.name,
                "distance": result.view.distance,
                "neighbour": result.neighbour,
                "scores": result.scores,
                "failures": result.failures,
            }
            for result in results
        ],
        "definitions": DEFINITIONS,
        "versions": versions,
    }


def method_row(method: Mapping[str, Any], cells: Iterable[str]) -> str:
    return f"| {' | '.join([method['name'], method['drawing'] or 'none', *cells])} |"


def group_table(methods: Mapping[str, Any], group: Mapping[str, Any]) -> list[str]:
    metrics = list(group["counted"])
    has_price = any(method["usd_per_run"] is not None for method in methods.values())
    head = [
        "Method",
        "Drawing setting",
        *(METRICS[metric][0] for metric in metrics),
        "Failures",
        *(["USD per run"] if has_price else []),
    ]
    lines = [f"| {' | '.join(head)} |", "|---" * len(head) + "|"]
    for key, method in methods.items():
        means = group["means"][key]
        cells = [
            format(means[metric], METRICS[metric][1]) if metric in means else "none"
            for metric in metrics
        ]
        cells.append(f"{group['failures'][key]} of {group['views']}")
        if has_price:
            price = method["usd_per_run"]
            cells.append("not measured" if price is None else f"{price:.4f}")
        lines.append(method_row(method, cells))
    return lines


def signed(value: float, metric: str) -> str:
    return format(value, f"+{METRICS[metric][1]}")


def difference_line(name: str, differences: Mapping[str, Any]) -> str:
    parts = [
        f"{METRICS[metric][0]} {signed(numbers['mean'], metric)} "
        f"({signed(numbers['lowest_scene'], metric)} to "
        f"{signed(numbers['highest_scene'], metric)})"
        for metric, numbers in differences.items()
    ]
    return f"Ours minus {name}, mean and range over scenes: {', '.join(parts)}."


def amount(count: int, thing: str) -> str:
    return f"{count} {thing}" if count == 1 else f"{count} {thing}s"


def counted_line(counted: Mapping[str, Any]) -> str:
    metrics_by_sample: dict[str, list[str]] = defaultdict(list)
    for metric, numbers in counted.items():
        sample = f"{amount(numbers['views'], 'view')} of {amount(numbers['scenes'], 'scene')}"
        metrics_by_sample[sample].append(METRICS[metric][0])
    parts = [
        f"{', '.join(names)}: {sample}" for sample, names in metrics_by_sample.items()
    ]
    return f"Counted views, the same for every method: {'; '.join(parts)}."


def model_card_table(result: Mapping[str, Any]) -> str:
    methods = result["methods"]
    lines = []
    for distance, group in result["groups"].items():
        lines += [
            f"### Views {'near' if distance == 'near' else 'far from'} the input",
            "",
            *group_table(methods, group),
            "",
            (
                f"Test set: {amount(group['scenes'], 'scene')}, "
                f"{amount(group['views'], 'view')}, "
                f"{group['views_without_truth']} of them without a truth. "
                f"Held out: {result['held_out']}."
            ),
            "",
        ]
        if group["counted"]:
            lines += [counted_line(group["counted"]), ""]
        for key, differences in group["ours_minus"].items():
            if differences:
                lines += [difference_line(methods[key]["name"], differences), ""]
    lines += [
        (
            "Higher is better for PSNR, SSIM and agreement. Lower is better for LPIPS, "
            "DreamSim and conflicts. A blurred picture agrees with its neighbour easily, "
            "so read the agreement together with the other numbers."
        ),
        "",
    ]
    failures = [
        f"- {method['name']}, {failure['view']}: {failure['reason']}"
        for method in methods.values()
        for failure in method["failures"]
    ]
    if failures:
        lines += ["Failures:", "", *failures[:10]]
        if len(failures) > 10:
            lines.append(f"- and {len(failures) - 10} more in `result.json`")
        lines.append("")
    lines += ["Worst views of ours, worst first:", ""]
    lines += [
        f"{number}. {label}: (write here what went wrong)"
        for number, label in enumerate(result["worst_first"][:3], 1)
    ]
    return "\n".join([*lines, ""])

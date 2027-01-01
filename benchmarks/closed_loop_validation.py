"""Closed-loop validation of surrogate-driven inverse design against CST.

Inverse design in the Studio searches a trained surrogate. Nothing in the Studio
solves Maxwell's equations, so a design it proposes is only a prediction until a
solver has simulated it. This harness closes that loop on the bundled
four-element patch-array sample:

1. ``prepare`` trains the surrogate through the same code the GUI calls, runs
   inverse design for a fixed set of steering targets, and freezes the designed
   phases and predicted patterns in a case file.
2. The designed phases are simulated in CST with the model that produced the
   sample, and exported in the same format as the sample.
3. ``compare`` scores the simulated patterns against the predictions, using
   metrics that the case file fixes before any simulation exists.

The protocol below is deliberately not configurable from the command line. The
targets, the surrogate, the optimizer settings and the metrics are decided
here, written into the case file, and committed before CST is run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence


CASE_SCHEMA_VERSION = 1
RESULT_SCHEMA_VERSION = 1
CASE_ID = "closed-loop-four-element-array-v1"
REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RELATIVE_PATH = "sample_data/four_element_patch_array_phase_sweep/data"
DEFAULT_CASE_PATH = Path(__file__).with_name("closed_loop_four_element_array_v1.json")
DEFAULT_PHASES_PATH = Path(__file__).with_name(
    "closed_loop_four_element_array_v1_phases.txt"
)
DEFAULT_WORK_DIR = REPO_ROOT / ".test_runs" / "closed_loop"

MODEL_INPUTS = ("P2", "P3", "P4")
MODEL_OUTPUT = "Gain,Phi=0.0 []"
TARGET_THETAS_DEG = (-40.0, -20.0, 0.0, 20.0, 40.0)
PHASE_BOUNDS_DEG = (-180.0, 180.0)
# CST writes the swept phases with three decimals, so the designed phases are
# rounded to three decimals and the surrogate is evaluated at the rounded
# values. The prediction then describes exactly the point CST will simulate.
PHASE_DECIMALS = 3
PHASE_MATCH_TOLERANCE_DEG = 0.002
FRONT_HEMISPHERE_LIMIT_DEG = 90.0
SETTING_TOLERANCE = 1e-9
SURROGATE = {
    "model_name": "neural_network",
    "training_mode": "auto",
    "search_level": "medium",
}
METRIC_DEFINITIONS = {
    "error_at_target_db": (
        "Simulated minus predicted gain at the target angle."
    ),
    "rmse_full_pattern_db": (
        "Root-mean-square difference between the simulated and predicted "
        "patterns over every angle in the cut."
    ),
    "rmse_front_hemisphere_db": (
        "The same, over angles within the front-hemisphere limit only."
    ),
    "max_abs_error_front_hemisphere_db": (
        "Largest absolute difference within the front-hemisphere limit."
    ),
    "simulated_pointing_error_deg": (
        "Angle of the simulated peak within the front hemisphere, minus the "
        "target angle."
    ),
    "gain_over_best_training_sample_db": (
        "Simulated gain at the target angle, minus the highest gain at that "
        "angle among the simulated samples the surrogate was built from. "
        "Positive means inverse design found something better than the best "
        "design already in the dataset."
    ),
    "heldout_rmse_at_target_db": (
        "The surrogate's root-mean-square error at the target angle on the "
        "held-out test split, recorded when the case was prepared. It is the "
        "scale the error at the target should be read against."
    ),
}
REPORTING_RULE = (
    "Every target in this case is simulated once and reported, whatever the "
    "outcome. No target is dropped, re-optimised or re-simulated with "
    "different settings, and no metric is added or redefined after the "
    "simulation. If the protocol has to change, it becomes a new case with a "
    "new identifier."
)


class ClosedLoopError(ValueError):
    """Raised when a case or a simulated export cannot be compared honestly."""


# ---------------------------------------------------------------------------
# Pure comparison logic
# ---------------------------------------------------------------------------


def _finite_list(values: Sequence[Any], label: str) -> list[float]:
    numbers = [float(value) for value in values]
    if not numbers:
        raise ClosedLoopError(f"{label} is empty.")
    if not all(math.isfinite(number) for number in numbers):
        raise ClosedLoopError(f"{label} contains a value that is not finite.")
    return numbers


def _index_of(theta: Sequence[float], angle: float) -> int:
    for index, value in enumerate(theta):
        if abs(value - angle) <= 1e-9:
            return index
    raise ClosedLoopError(f"The pattern has no point at {angle:g} deg.")


def _rmse(values: Sequence[float]) -> float:
    return math.sqrt(math.fsum(value * value for value in values) / len(values))


def pattern_metrics(
    theta: Sequence[float],
    predicted: Sequence[float],
    simulated: Sequence[float],
    target_theta: float,
    front_limit: float = FRONT_HEMISPHERE_LIMIT_DEG,
) -> dict[str, float]:
    """Score one simulated pattern against the pattern predicted for it."""

    angles = _finite_list(theta, "The angle axis")
    predicted_values = _finite_list(predicted, "The predicted pattern")
    simulated_values = _finite_list(simulated, "The simulated pattern")
    if not len(angles) == len(predicted_values) == len(simulated_values):
        raise ClosedLoopError(
            "The predicted and simulated patterns do not share one angle axis."
        )
    target_index = _index_of(angles, float(target_theta))
    front = [index for index, angle in enumerate(angles) if abs(angle) <= front_limit]
    if not front:
        raise ClosedLoopError("No pattern point lies in the front hemisphere.")
    errors = [
        simulated_value - predicted_value
        for predicted_value, simulated_value in zip(
            predicted_values, simulated_values, strict=True
        )
    ]
    front_errors = [errors[index] for index in front]
    predicted_peak = max(front, key=lambda index: predicted_values[index])
    simulated_peak = max(front, key=lambda index: simulated_values[index])
    return {
        "predicted_gain_at_target_db": predicted_values[target_index],
        "simulated_gain_at_target_db": simulated_values[target_index],
        "error_at_target_db": errors[target_index],
        "rmse_full_pattern_db": _rmse(errors),
        "rmse_front_hemisphere_db": _rmse(front_errors),
        "max_abs_error_front_hemisphere_db": max(abs(value) for value in front_errors),
        "predicted_peak_theta_deg": angles[predicted_peak],
        "predicted_peak_gain_db": predicted_values[predicted_peak],
        "simulated_peak_theta_deg": angles[simulated_peak],
        "simulated_peak_gain_db": simulated_values[simulated_peak],
        "simulated_pointing_error_deg": angles[simulated_peak] - float(target_theta),
    }


def setting_mismatches(
    reference: Mapping[str, float],
    observed: Mapping[str, float],
    *,
    ignore: Sequence[str] = MODEL_INPUTS,
    tolerance: float = SETTING_TOLERANCE,
) -> list[dict[str, Any]]:
    """List every fixed model setting that differs from the training data."""

    ignored = set(ignore)
    mismatches: list[dict[str, Any]] = []
    for name in sorted(set(reference) | set(observed)):
        if name in ignored:
            continue
        expected = reference.get(name)
        actual = observed.get(name)
        if expected is None or actual is None:
            mismatches.append({"parameter": name, "expected": expected, "simulated": actual})
            continue
        scale = max(1.0, abs(float(expected)))
        if abs(float(actual) - float(expected)) > tolerance * scale:
            mismatches.append(
                {"parameter": name, "expected": float(expected), "simulated": float(actual)}
            )
    return mismatches


def match_design_rows(
    designs: Sequence[Mapping[str, Any]],
    simulated_inputs: Sequence[Mapping[str, float]],
    *,
    input_names: Sequence[str] = MODEL_INPUTS,
    tolerance: float = PHASE_MATCH_TOLERANCE_DEG,
) -> list[int]:
    """Return, for each design, the index of the one simulated row at its phases."""

    matches: list[int] = []
    for design in designs:
        phases = design["phases_deg"]
        distances = [
            max(abs(float(row[name]) - float(phases[name])) for name in input_names)
            for row in simulated_inputs
        ]
        found = [index for index, distance in enumerate(distances) if distance <= tolerance]
        label = f"target {float(design['target_theta_deg']):g} deg"
        if not found:
            nearest = min(distances) if distances else math.inf
            raise ClosedLoopError(
                f"The export has no simulation at the designed phases for {label}. "
                f"The nearest simulated row is {nearest:.3f} deg away in at least "
                "one phase."
            )
        if len(found) > 1:
            raise ClosedLoopError(
                f"The export has {len(found)} simulations at the designed phases "
                f"for {label}. Keep exactly one."
            )
        matches.append(found[0])
    if len(set(matches)) != len(matches):
        raise ClosedLoopError(
            "Two targets matched the same simulated row, so the case cannot be scored."
        )
    return matches


def evaluate_case(
    case: Mapping[str, Any],
    simulated_theta: Sequence[float],
    simulated_inputs: Sequence[Mapping[str, float]],
    simulated_patterns: Sequence[Sequence[float]],
    simulated_settings: Sequence[Mapping[str, float]],
) -> dict[str, Any]:
    """Score every design in a prepared case against its CST simulation."""

    validate_case(case)
    protocol = case["protocol"]
    theta = [float(value) for value in case["theta_deg"]]
    observed_theta = _finite_list(simulated_theta, "The simulated angle axis")
    if len(observed_theta) != len(theta) or any(
        abs(expected - actual) > 1e-9
        for expected, actual in zip(theta, observed_theta)
    ):
        raise ClosedLoopError(
            "The simulated export does not use the angle axis of the training "
            f"data ({len(theta)} points from {theta[0]:g} to {theta[-1]:g} deg)."
        )
    if len(simulated_inputs) != len(simulated_patterns):
        raise ClosedLoopError("The simulated inputs and patterns do not line up.")

    mismatches: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for settings in simulated_settings:
        for item in setting_mismatches(
            protocol["model_settings"],
            settings,
            ignore=protocol["model_inputs"],
        ):
            key = (item["parameter"], item["expected"], item["simulated"])
            if key not in seen:
                seen.add(key)
                mismatches.append(item)
    if mismatches:
        details = "; ".join(
            f"{item['parameter']}: expected {item['expected']}, simulated {item['simulated']}"
            for item in mismatches
        )
        raise ClosedLoopError(
            "The simulated model does not match the model behind the training "
            f"data, so the comparison would not be meaningful. {details}"
        )

    rows = match_design_rows(
        case["designs"],
        simulated_inputs,
        input_names=protocol["model_inputs"],
        tolerance=float(protocol["phase_match_tolerance_deg"]),
    )
    front_limit = float(protocol["front_hemisphere_limit_deg"])
    design_results: list[dict[str, Any]] = []
    for design, row_index in zip(case["designs"], rows, strict=True):
        simulated = _finite_list(simulated_patterns[row_index], "A simulated pattern")
        metrics = pattern_metrics(
            theta,
            design["predicted_pattern_db"],
            simulated,
            float(design["target_theta_deg"]),
            front_limit,
        )
        best_sample_gain = float(design["best_training_sample"]["gain_at_target_db"])
        metrics["best_training_sample_gain_at_target_db"] = best_sample_gain
        metrics["gain_over_best_training_sample_db"] = (
            metrics["simulated_gain_at_target_db"] - best_sample_gain
        )
        metrics["heldout_rmse_at_target_db"] = float(design["heldout_rmse_at_target_db"])
        design_results.append(
            {
                "target_theta_deg": float(design["target_theta_deg"]),
                "phases_deg": dict(design["phases_deg"]),
                "metrics": metrics,
                "simulated_pattern_db": simulated,
            }
        )

    count = len(design_results)

    def mean(name: str, *, absolute: bool = False) -> float:
        values = [float(item["metrics"][name]) for item in design_results]
        if absolute:
            values = [abs(value) for value in values]
        return math.fsum(values) / count

    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "case_id": case["case_id"],
        "case_sha256": case_fingerprint(case),
        "summary": {
            "designs": count,
            "mean_abs_error_at_target_db": mean("error_at_target_db", absolute=True),
            "max_abs_error_at_target_db": max(
                abs(float(item["metrics"]["error_at_target_db"]))
                for item in design_results
            ),
            "mean_rmse_front_hemisphere_db": mean("rmse_front_hemisphere_db"),
            "mean_rmse_full_pattern_db": mean("rmse_full_pattern_db"),
            "mean_heldout_rmse_at_target_db": mean("heldout_rmse_at_target_db"),
            "mean_abs_simulated_pointing_error_deg": mean(
                "simulated_pointing_error_deg", absolute=True
            ),
            "designs_beating_best_training_sample": sum(
                1
                for item in design_results
                if item["metrics"]["gain_over_best_training_sample_db"] > 0.0
            ),
            "mean_gain_over_best_training_sample_db": mean(
                "gain_over_best_training_sample_db"
            ),
        },
        "unmatched_simulated_rows": len(simulated_inputs) - count,
        "theta_deg": theta,
        "designs": design_results,
        "metric_definitions": dict(protocol["metrics"]),
        "reporting_rule": protocol["reporting_rule"],
    }


def validate_case(case: Mapping[str, Any]) -> None:
    """Reject a case file that is not a complete version-1 closed-loop case."""

    if not isinstance(case, Mapping):
        raise ClosedLoopError("The case file is not a JSON object.")
    if case.get("schema_version") != CASE_SCHEMA_VERSION:
        raise ClosedLoopError(
            f"Unsupported case schema version: {case.get('schema_version')!r}."
        )
    for key in ("case_id", "protocol", "theta_deg", "designs"):
        if key not in case:
            raise ClosedLoopError(f"The case file has no '{key}' entry.")
    protocol = case["protocol"]
    for key in (
        "model_inputs",
        "model_settings",
        "phase_match_tolerance_deg",
        "front_hemisphere_limit_deg",
        "metrics",
        "reporting_rule",
    ):
        if key not in protocol:
            raise ClosedLoopError(f"The case protocol has no '{key}' entry.")
    theta = _finite_list(case["theta_deg"], "The case angle axis")
    if not case["designs"]:
        raise ClosedLoopError("The case file contains no designs.")
    for design in case["designs"]:
        for key in (
            "target_theta_deg",
            "phases_deg",
            "predicted_pattern_db",
            "best_training_sample",
            "heldout_rmse_at_target_db",
        ):
            if key not in design:
                raise ClosedLoopError(f"A design in the case file has no '{key}' entry.")
        if len(design["predicted_pattern_db"]) != len(theta):
            raise ClosedLoopError(
                "A predicted pattern does not match the case angle axis."
            )
        missing = [name for name in protocol["model_inputs"] if name not in design["phases_deg"]]
        if missing:
            raise ClosedLoopError(
                "A design in the case file has no phase for: " + ", ".join(missing) + "."
            )


def case_fingerprint(case: Mapping[str, Any]) -> str:
    """Hash the case content, so a result names the exact case it scored."""

    canonical = json.dumps(case, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def render_markdown(result: Mapping[str, Any]) -> str:
    """Render one comparison result as a compact Markdown report."""

    summary = result["summary"]
    lines = [
        f"# Closed-loop result: {result['case_id']}",
        "",
        "Gain values are in dB as exported by CST. Errors are simulated minus predicted.",
        "",
        "| Target (deg) | Predicted gain | Simulated gain | Error | Held-out RMSE at target "
        "| Front-hemisphere RMSE | Simulated peak (deg) | Best sample gain | Gain over best sample |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for design in result["designs"]:
        metrics = design["metrics"]
        lines.append(
            "| {target:g} | {predicted:.2f} | {simulated:.2f} | {error:+.2f} | {heldout:.2f} "
            "| {front:.2f} | {peak:g} | {best:.2f} | {over:+.2f} |".format(
                target=design["target_theta_deg"],
                predicted=metrics["predicted_gain_at_target_db"],
                simulated=metrics["simulated_gain_at_target_db"],
                error=metrics["error_at_target_db"],
                heldout=metrics["heldout_rmse_at_target_db"],
                front=metrics["rmse_front_hemisphere_db"],
                peak=metrics["simulated_peak_theta_deg"],
                best=metrics["best_training_sample_gain_at_target_db"],
                over=metrics["gain_over_best_training_sample_db"],
            )
        )
    lines += [
        "",
        f"- Designs scored: {summary['designs']}",
        f"- Mean absolute error at target: {summary['mean_abs_error_at_target_db']:.2f} dB "
        f"(largest {summary['max_abs_error_at_target_db']:.2f} dB)",
        f"- Mean held-out RMSE at the same angles: "
        f"{summary['mean_heldout_rmse_at_target_db']:.2f} dB",
        f"- Mean front-hemisphere pattern RMSE: {summary['mean_rmse_front_hemisphere_db']:.2f} dB",
        f"- Mean full-pattern RMSE: {summary['mean_rmse_full_pattern_db']:.2f} dB",
        f"- Mean absolute pointing error of the simulated peak: "
        f"{summary['mean_abs_simulated_pointing_error_deg']:.1f} deg",
        f"- Designs that beat the best training sample at their target: "
        f"{summary['designs_beating_best_training_sample']} of {summary['designs']} "
        f"(mean {summary['mean_gain_over_best_training_sample_db']:+.2f} dB)",
        f"- Simulated rows in the export that belong to no target: "
        f"{result['unmatched_simulated_rows']}",
        "",
        result["reporting_rule"],
        "",
    ]
    return "\n".join(lines)


def dump_json(value: Any, indent: int = 0) -> str:
    """Serialise JSON with nested structure indented and number lists on one line."""

    pad = "  " * indent
    if isinstance(value, Mapping):
        if not value:
            return "{}"
        items = [
            f"{pad}  {json.dumps(str(key))}: {dump_json(item, indent + 1)}"
            for key, item in value.items()
        ]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if isinstance(value, (list, tuple)):
        if not value:
            return "[]"
        if all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in value
        ):
            return "[" + ", ".join(json.dumps(item) for item in value) + "]"
        items = [f"{pad}  {dump_json(item, indent + 1)}" for item in value]
        return "[\n" + ",\n".join(items) + f"\n{pad}]"
    return json.dumps(value)


# ---------------------------------------------------------------------------
# Reading CST exports through the Studio's own parser
# ---------------------------------------------------------------------------


def _read_csv(path: Path) -> tuple[list[str], list[list[float]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    if len(rows) < 2:
        raise ClosedLoopError(f"{path.name} contains no data rows.")
    return rows[0], [[float(value) for value in row] for row in rows[1:]]


def read_parameter_settings(path: str | Path) -> list[dict[str, float]]:
    """Return the ``#Parameters`` settings of every simulation in an export."""

    from studio import parser_engine

    settings: list[dict[str, float]] = []
    for file_path in parser_engine.find_text_files(path):
        with Path(file_path).open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.startswith("#"):
                    continue
                parsed = parser_engine.parse_parameter_line(line)
                if parsed is not None:
                    settings.append(parsed)
    if not settings:
        raise ClosedLoopError(
            "No '#Parameters' line was found. Export the parameter sweep from CST "
            "in the same format as the sample data."
        )
    return settings


def read_parameter_export(
    path: str | Path,
    input_names: Sequence[str],
    output_name: str,
    scratch_dir: str | Path,
) -> tuple[list[float], list[dict[str, float]], list[list[float]]]:
    """Read a CST parameter-sweep export as (angles, input rows, pattern rows)."""

    from studio import parser_engine
    from studio.output_axis import infer_output_axis

    scratch = Path(scratch_dir)
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        discovered = parser_engine.discover("parameters", path)
        if output_name not in discovered.output_variables:
            raise ClosedLoopError(
                f"The export does not contain the output '{output_name}'. "
                "It contains: " + ", ".join(discovered.output_variables) + "."
            )
        prepared = parser_engine.prepare(
            "parameters",
            path,
            list(input_names),
            output_name,
            scratch / "inputs.csv",
            scratch / "outputs.csv",
        )
    except parser_engine.ParseError as exc:
        raise ClosedLoopError(str(exc)) from exc
    input_header, input_rows = _read_csv(Path(prepared.input_csv))
    output_header, output_rows = _read_csv(Path(prepared.output_csv))
    if prepared.sample_id_column is not None:
        raise ClosedLoopError("The export unexpectedly carries a sample ID column.")
    if input_header != list(input_names):
        raise ClosedLoopError("The export does not contain the expected model inputs.")
    theta = [float(value) for value in infer_output_axis(output_header).values]
    inputs = [dict(zip(input_header, row, strict=True)) for row in input_rows]
    return theta, inputs, output_rows


# ---------------------------------------------------------------------------
# Preparing the case with the Studio's own training and inverse design
# ---------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _shared_settings(settings: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Return the settings every simulation in the training data shares."""

    first = dict(settings[0])
    shared = {
        name: float(value)
        for name, value in first.items()
        if name not in MODEL_INPUTS
    }
    for item in settings[1:]:
        differing = setting_mismatches(shared, item)
        if differing:
            names = ", ".join(entry["parameter"] for entry in differing)
            raise ClosedLoopError(
                "The training data does not use one fixed model: " + names + " varies."
            )
    return shared


def prepare_case(
    work_dir: str | Path = DEFAULT_WORK_DIR,
    sample_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train the surrogate, run inverse design for every target, return the case."""

    from studio import __version__, parser_engine
    from studio.dataset_registry import register_dataset
    from studio.dataset_validation import validate_dataset
    from studio.inference import ModelBookPredictor
    from studio.inverse_design import (
        DEFAULT_MAX_ITERATIONS,
        DEFAULT_POPULATION_MULTIPLIER,
        DEFAULT_RANDOM_SEED,
        InverseDesignObjective,
        InverseDesignRequest,
        submit_inverse_design_request,
    )
    from studio.model_book import save_model_book, set_active_model_book
    from studio.model_training import ModelTrainingRequest, submit_model_training_request
    from studio.output_axis import infer_output_axis
    from studio.project_store import ProjectStore

    source = Path(sample_path) if sample_path is not None else REPO_ROOT / SAMPLE_RELATIVE_PATH
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    session = Path(tempfile.mkdtemp(prefix="prepare_", dir=root))
    project = ProjectStore(session / "library").create_project("Closed Loop Validation")
    prepared_root = project.path / "data" / "prepared"
    prepared_root.mkdir(parents=True, exist_ok=True)

    prepared = parser_engine.prepare(
        "parameters",
        source,
        list(MODEL_INPUTS),
        MODEL_OUTPUT,
        prepared_root / "inputs.csv",
        prepared_root / "outputs.csv",
    )
    validation = validate_dataset(
        parser_engine.TrainingRequest(
            input_csv_path=Path(prepared.input_csv),
            output_csv_path=Path(prepared.output_csv),
            feature_columns=list(MODEL_INPUTS),
            target_columns=list(prepared.target_columns),
            sample_id_column=prepared.sample_id_column,
        )
    )
    register_dataset(project.path, validation)
    run = submit_model_training_request(
        ModelTrainingRequest(**SURROGATE),
        project_path=project.path,
    )
    if not run.success:
        raise ClosedLoopError(f"Surrogate training failed: {run.error_message}")
    book = save_model_book(project.path, run.run_id, "Closed loop surrogate")
    set_active_model_book(project.path, book.book_id)
    predictor = ModelBookPredictor.load_active(project.path, book.book_id)

    target_columns = list(prepared.target_columns)
    theta = [float(value) for value in infer_output_axis(target_columns).values]
    _, input_rows = _read_csv(Path(prepared.input_csv))
    _, output_rows = _read_csv(Path(prepared.output_csv))
    model_settings = _shared_settings(read_parameter_settings(source))

    squared_residuals: dict[str, list[float]] = {}
    for record in run.predictions:
        squared_residuals.setdefault(str(record["target_name"]), []).append(
            float(record["residual"]) ** 2
        )

    designs: list[dict[str, Any]] = []
    for target in TARGET_THETAS_DEG:
        column_index = _index_of(theta, target)
        column = target_columns[column_index]
        result = submit_inverse_design_request(
            InverseDesignRequest(
                model_book_id=book.book_id,
                variable_bounds={name: PHASE_BOUNDS_DEG for name in MODEL_INPUTS},
                fixed_inputs={},
                objective=InverseDesignObjective(column, "maximize"),
                max_iterations=DEFAULT_MAX_ITERATIONS,
                population_multiplier=DEFAULT_POPULATION_MULTIPLIER,
                random_seed=DEFAULT_RANDOM_SEED,
            ),
            project_path=project.path,
        )
        if not result.success:
            raise ClosedLoopError(
                f"Inverse design failed for target {target:g} deg: {result.error_message}"
            )
        phases = {
            name: round(float(result.best_inputs[name]), PHASE_DECIMALS)
            for name in MODEL_INPUTS
        }
        predicted = predictor.predict(phases)
        pattern = [float(predicted[name]) for name in target_columns]
        best_row = max(
            range(len(output_rows)),
            key=lambda index: output_rows[index][column_index],
        )
        residuals = squared_residuals.get(column)
        if not residuals:
            raise ClosedLoopError(f"The training run has no held-out predictions for {column}.")
        designs.append(
            {
                "target_theta_deg": target,
                "output_column": column,
                "phases_deg": phases,
                "optimizer_phases_deg": {
                    name: float(result.best_inputs[name]) for name in MODEL_INPUTS
                },
                "predicted_gain_at_target_db": pattern[column_index],
                "optimizer_predicted_gain_at_target_db": float(result.objective_value),
                "optimizer_evaluations": int(result.evaluations),
                "optimizer_iterations": int(result.iterations),
                "heldout_rmse_at_target_db": math.sqrt(
                    math.fsum(residuals) / len(residuals)
                ),
                "best_training_sample": {
                    "sample_number": best_row + 1,
                    "gain_at_target_db": float(output_rows[best_row][column_index]),
                    "phases_deg": {
                        name: float(value)
                        for name, value in zip(MODEL_INPUTS, input_rows[best_row], strict=True)
                    },
                },
                "predicted_pattern_db": pattern,
            }
        )

    return {
        "schema_version": CASE_SCHEMA_VERSION,
        "case_id": CASE_ID,
        "studio_version": __version__,
        "protocol": {
            "dataset": SAMPLE_RELATIVE_PATH,
            "dataset_files_sha256": {
                Path(file_path).name: _sha256(Path(file_path))
                for file_path in parser_engine.find_text_files(source)
            },
            "samples": len(input_rows),
            "model_inputs": list(MODEL_INPUTS),
            "model_output": MODEL_OUTPUT,
            "model_settings": model_settings,
            "surrogate": dict(SURROGATE),
            "inverse_design": {
                "goal": "maximize",
                "objective": "The single model output at the target angle.",
                "variable_bounds_deg": list(PHASE_BOUNDS_DEG),
                "optimizer": "differential_evolution",
                "max_iterations": DEFAULT_MAX_ITERATIONS,
                "population_multiplier": DEFAULT_POPULATION_MULTIPLIER,
                "random_seed": DEFAULT_RANDOM_SEED,
            },
            "target_thetas_deg": list(TARGET_THETAS_DEG),
            "phase_decimals": PHASE_DECIMALS,
            "phase_match_tolerance_deg": PHASE_MATCH_TOLERANCE_DEG,
            "front_hemisphere_limit_deg": FRONT_HEMISPHERE_LIMIT_DEG,
            "metrics": dict(METRIC_DEFINITIONS),
            "reporting_rule": REPORTING_RULE,
        },
        "surrogate_run": {
            "training_rows": int(run.training_rows),
            "test_rows": int(run.test_rows),
            "parameters_used": dict(run.parameters_used),
            "best_validation_rmse": run.best_validation_rmse,
            "test_metrics": dict(run.test_metrics),
        },
        "theta_deg": theta,
        "designs": designs,
    }


def write_phases_file(case: Mapping[str, Any], destination: str | Path) -> Path:
    """Write the designed phases in the format the Studio exports for CST."""

    from studio.sample_generator import LHSSampleSet, write_lhs_inputs_cst_txt

    names = list(case["protocol"]["model_inputs"])
    rows = [
        [float(design["phases_deg"][name]) for name in names]
        for design in case["designs"]
    ]
    return write_lhs_inputs_cst_txt(
        destination,
        LHSSampleSet(variable_names=names, rows=rows, random_seed=None),
    )


def compare_export(
    case: Mapping[str, Any],
    export_path: str | Path,
    scratch_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Score a prepared case against a CST export of the designed phases."""

    validate_case(case)
    protocol = case["protocol"]
    with tempfile.TemporaryDirectory(dir=scratch_dir) as scratch:
        theta, inputs, patterns = read_parameter_export(
            export_path,
            protocol["model_inputs"],
            protocol["model_output"],
            scratch,
        )
    settings = read_parameter_settings(export_path)
    return evaluate_case(case, theta, inputs, patterns, settings)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser(
        "prepare",
        help="Train the surrogate, run inverse design, and freeze the case.",
    )
    prepare.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    prepare.add_argument("--case-out", default=str(DEFAULT_CASE_PATH))
    prepare.add_argument("--phases-out", default=str(DEFAULT_PHASES_PATH))
    prepare.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing case file. Only before any CST result exists.",
    )

    compare = commands.add_parser(
        "compare",
        help="Score a CST export of the designed phases against the case.",
    )
    compare.add_argument(
        "--cst-export",
        required=True,
        help="The exported .txt file, or the folder that holds it.",
    )
    compare.add_argument("--case", default=str(DEFAULT_CASE_PATH))
    compare.add_argument("--json-out")
    compare.add_argument("--markdown-out")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "prepare":
            case_path = Path(args.case_out)
            if case_path.exists() and not args.force:
                raise ClosedLoopError(
                    f"{case_path} already exists. The case is meant to be frozen "
                    "before CST is run; pass --force only to replace it on purpose."
                )
            case = prepare_case(args.work_dir)
            case_path.parent.mkdir(parents=True, exist_ok=True)
            case_path.write_text(dump_json(case) + "\n", encoding="utf-8", newline="\n")
            phases_path = write_phases_file(case, args.phases_out)
            print(f"Case:   {case_path}")
            print(f"Phases: {phases_path}")
            for design in case["designs"]:
                phases = ", ".join(
                    f"{name}={design['phases_deg'][name]:.3f}"
                    for name in case["protocol"]["model_inputs"]
                )
                print(
                    f"  target {design['target_theta_deg']:+5.0f} deg: {phases} | "
                    f"predicted {design['predicted_gain_at_target_db']:.2f} dB"
                )
            return 0

        case = json.loads(Path(args.case).read_text(encoding="utf-8"))
        result = compare_export(case, args.cst_export)
        report = render_markdown(result)
        if args.json_out:
            destination = Path(args.json_out)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(dump_json(result) + "\n", encoding="utf-8", newline="\n")
        if args.markdown_out:
            destination = Path(args.markdown_out)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(report, encoding="utf-8", newline="\n")
        print(report)
        return 0
    except (ClosedLoopError, OSError, json.JSONDecodeError) as exc:
        print(f"Error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Reproduce all five registered rounds from the public artifact."""

import argparse
from dataclasses import dataclass
from hashlib import file_digest
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np

from experiments import run_signal_feedback_exploit_prediction as prediction
from experiments import run_signal_feedback_policy_boundary as boundary
from experiments import run_signal_feedback_response_flip as flip
from experiments import run_signal_feedback_round_one as round_one
from experiments import run_signal_feedback_score_quality as quality
from signal_feedback.correctness_checks import REPRODUCTION_RELATIVE_TOLERANCE, value_reproduction_mismatches


RESULTS = Path(__file__).resolve().parents[1] / "docs" / "signal_feedback" / "results"
FIXTURES = RESULTS / "reproduction"
SUMMARY_ABSOLUTE_TOLERANCE = 1e-10
SUMMARY_RELATIVE_TOLERANCE = REPRODUCTION_RELATIVE_TOLERANCE
EXACT_POLICY_FIELDS = {"anticipating_policy", "frozen_input_policy", "retraining_path", "retraining_fixed_point"}
EXPANDABLE_CHECK_COUNTS = {"unit_tests_run", "reference_rows_compared"}


@dataclass(frozen=True)
class Reference:
    filename: str
    sha256: str
    extract: Callable
    check: Callable


@dataclass(frozen=True)
class Stage:
    name: str
    run: Callable
    reference: Reference | None = None


STAGES = (
    Stage("round_one", round_one.run_experiment),
    Stage("score_quality", quality.run_experiment, Reference(
        "response_losses.npz", quality.ROUND_ONE_SEALED_SHA256,
        quality.round_one_reference, quality.check_round_one_reference,
    )),
    Stage("policy_boundary", boundary.run_experiment, Reference(
        "score_quality_matrices.npz", boundary.SCORE_QUALITY_SEALED_SHA256,
        boundary.score_quality_reference, boundary.check_score_quality_reference,
    )),
    Stage("response_flip", flip.run_experiment, Reference(
        "policy_boundary_losses.npz", flip.POLICY_BOUNDARY_SEALED_SHA256,
        flip.policy_boundary_reference, lambda arrays, _workers: flip.check_policy_boundary_reference(arrays),
    )),
    Stage("exploit_prediction", prediction.run_experiment, Reference(
        "response_flip_outcomes.npz", prediction.RESPONSE_FLIP_SEALED_SHA256,
        prediction.response_flip_reference, lambda arrays, _workers: prediction.check_response_flip_reference(arrays),
    )),
)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def export_fixtures(archives, destination):
    """Write the slices used by check 4, after verifying the full original archives."""
    ordered_stages = STAGES[1:]
    for stage, archive_path in zip(ordered_stages, archives, strict=True):
        if sha256(archive_path) != stage.reference.sha256:
            raise ValueError(f"{stage.name}: source is not the frozen {stage.reference.filename}")
    destination.mkdir(parents=True, exist_ok=False)
    entries = {}
    for stage, archive_path in zip(ordered_stages, archives, strict=True):
        with np.load(archive_path, allow_pickle=False) as archive:
            arrays = stage.reference.extract(archive)
        fixture = destination / f"{stage.name}.npz"
        np.savez_compressed(fixture, **arrays)
        entries[stage.name] = {
            "source_file": stage.reference.filename,
            "source_sha256": stage.reference.sha256,
            "fixture_sha256": sha256(fixture),
            "shapes": {key: list(values.shape) for key, values in arrays.items()},
            "value_count": sum(values.size for values in arrays.values()),
        }
    write_json(destination / "manifest.json", entries)


def read_fixtures(directory):
    entries = json.loads((directory / "manifest.json").read_text())
    if set(entries) != {stage.name for stage in STAGES[1:]}:
        raise ValueError("Wrong set of fixtures in the manifest")
    fixtures = {}
    for stage in STAGES[1:]:
        entry = entries[stage.name]
        path = directory / f"{stage.name}.npz"
        if (entry["source_file"], entry["source_sha256"]) != (stage.reference.filename, stage.reference.sha256):
            raise ValueError(f"{stage.name}: wrong archived source in fixture manifest")
        if sha256(path) != entry["fixture_sha256"]:
            raise ValueError(f"{stage.name}: fixture SHA-256 mismatch")
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        if {name: list(array.shape) for name, array in arrays.items()} != entry["shapes"]:
            raise ValueError(f"{stage.name}: wrong array shapes in fixture manifest")
        if sum(array.size for array in arrays.values()) != entry["value_count"]:
            raise ValueError(f"{stage.name}: wrong value count in fixture manifest")
        fixtures[stage.name] = arrays
    return fixtures


def check_regenerated_reference(reference, actual):
    if reference.keys() != actual.keys():
        raise AssertionError("Wrong regenerated reference arrays")
    for name, expected in reference.items():
        mismatches = value_reproduction_mismatches(expected, actual[name])
        if mismatches:
            raise AssertionError(f"{name}: " + "; ".join(mismatches))
    return sum(array.size for array in reference.values())


def check_summary(expected, actual):
    """Compare the whole summary, with exact policy choices and decision fields."""
    checks = {"numeric_values": 0, "exact_values": 0, "max_absolute_difference": 0.0}
    expanded_checks = {}

    def compare(reference, observed, path=(), exact=False):
        def mismatch():
            label = "/" + "/".join(map(str, path))
            raise AssertionError(f"{label}: archived {reference!r}, reproduced {observed!r}")

        if type(reference) is not type(observed):
            mismatch()
        if isinstance(reference, dict):
            if reference.keys() != observed.keys():
                label = "/" + "/".join(map(str, path))
                raise AssertionError(f"{label}: differing keys {reference.keys() ^ observed.keys()}")
            for key, value in reference.items():
                compare(value, observed[key], (*path, key), exact or key in EXACT_POLICY_FIELDS)
        elif isinstance(reference, list):
            if len(reference) != len(observed):
                mismatch()
            for index, (value, result) in enumerate(zip(reference, observed, strict=True)):
                compare(value, result, (*path, index), exact)
        elif isinstance(reference, float) and not exact:
            if not (math.isfinite(reference) and math.isfinite(observed) and math.isclose(
                reference, observed, rel_tol=SUMMARY_RELATIVE_TOLERANCE, abs_tol=SUMMARY_ABSOLUTE_TOLERANCE,
            )):
                mismatch()
            checks["numeric_values"] += 1
            checks["max_absolute_difference"] = max(checks["max_absolute_difference"], abs(reference - observed))
        elif len(path) == 2 and path[0] == "correctness_checks" and path[1] in EXPANDABLE_CHECK_COUNTS:
            if type(observed) is not int or observed < reference:
                mismatch()
            expanded_checks[path[1]] = {"archived": reference, "reproduced": observed}
        else:
            if reference != observed:
                mismatch()
            checks["exact_values"] += 1

    compare(expected, actual)
    return {**checks, "expanded_check_counts": expanded_checks}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def reproduce(output, workers):
    fixtures = read_fixtures(FIXTURES)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "summary_absolute_tolerance": SUMMARY_ABSOLUTE_TOLERANCE,
        "summary_relative_tolerance": SUMMARY_RELATIVE_TOLERANCE,
        "fixture_relative_tolerance": REPRODUCTION_RELATIVE_TOLERANCE,
        "stages": [],
        "complete": False,
    }
    report = output / "verification.json"
    write_json(report, manifest)
    for index, stage in enumerate(STAGES):
        print(f"[{index + 1}/{len(STAGES)}] {stage.name}", flush=True)
        started = perf_counter()
        directory = output / stage.name
        regenerated_value_count = 0
        if stage.reference is None:
            stage.run(directory, workers)
        else:
            fixture = fixtures[stage.name]
            predecessor = output / STAGES[index - 1].name / stage.reference.filename
            with np.load(predecessor, allow_pickle=False) as arrays:
                regenerated = stage.reference.extract(arrays)
            regenerated_value_count = check_regenerated_reference(fixture, regenerated)
            stage.run(directory, workers, lambda: stage.reference.check(fixture, workers))
        filename = f"{stage.name}_summary.json"
        expected = json.loads((RESULTS / filename).read_text())
        actual = json.loads((directory / filename).read_text())
        manifest["stages"].append({
            "stage": stage.name,
            "regenerated_predecessor_values": regenerated_value_count,
            **check_summary(expected, actual),
            "seconds": round(perf_counter() - started, 3),
        })
        write_json(report, manifest)
        print(f"{stage.name}: archived summary verified", flush=True)
    manifest["complete"] = True
    write_json(report, manifest)
    print(f"All {len(STAGES)} registered rounds verified: {report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--export-fixtures", type=Path, nargs=4,
        metavar=("ROUND_ONE_ARCHIVE", "SCORE_QUALITY_ARCHIVE", "POLICY_BOUNDARY_ARCHIVE", "RESPONSE_FLIP_ARCHIVE"),
        help="extract reference slices from the four original archives instead of running the experiment chain",
    )
    arguments = parser.parse_args()
    if arguments.export_fixtures:
        export_fixtures(arguments.export_fixtures, arguments.output_directory)
    else:
        if arguments.workers < 1:
            parser.error("--workers must be positive")
        reproduce(arguments.output_directory, arguments.workers)


if __name__ == "__main__":
    main()

"""Audit every saved result before the Analysis stage.

Part "checks" reads the final runs, the results CSVs, the caches and the data, and recomputes
what can be recomputed without training. Part "retrain" refits LR, RF and the small CNN at 28 px,
reloads saved CNN weights and trains on shuffled labels (validation split only); models stay in
memory and nothing is saved. Each check prints one PASS or FAIL line; INFO lines are reported
but not counted. The report ends with the PASS and FAIL counts and the list of FAILs, and is
also written to results/audit_report.txt, the only file this script writes.

Run with: python src/audit.py [--part checks|retrain|all]
"""

import argparse
import csv
import gc
import hashlib
import json
import math
import re
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import sklearn
import torch
from torch import nn

import run_classical
import run_cnn
import tune_classical
import tune_cnn
from classical import MODELS as CLASSICAL_MODELS
from classical import build_pipeline, load_features
from cnn import MODELS as CNN_MODELS
from cnn import DeviceBatches, FitResult, build_model, fit, normalization_stats, set_seed
from data import CLASS_SHORT_NAMES, REPO_ROOT, RESOLUTIONS, SPLITS, Split, load_all
from evaluate import CLASS_KEYS, N_CLASSES, compute_metrics
from preprocess import STATS_PATH, channel_stats, load_stats
from run_classical import SEEDS, results_csvs
from tune_classical import (
    METRIC,
    RESULTS_DIR,
    RUNS_DIR,
    TIMESTAMP_FORMAT,
    Config,
    format_settings,
    read_rows,
)

REPORT_PATH = RESULTS_DIR / "audit_report.txt"
PARTS = ("checks", "retrain", "all")
PASS, FAIL, INFO = "PASS", "FAIL", "INFO"
ALL_MODELS = (*CLASSICAL_MODELS, *CNN_MODELS)
DEVICES = {**dict.fromkeys(CLASSICAL_MODELS, "CPU"), **dict.fromkeys(CNN_MODELS, "GPU")}
FINAL_RUN_PATTERN = re.compile(
    r"BloodCellClassification_(?P<model>[A-Za-z0-9]+)_bloodmnist(?P<resolution>\d+)"
    r"(?P<test>_test)?_\d{8}_\d{6}"
)
TUNING_PREFIX = "BloodCellClassification_Tuning_"
EXPECTED_TRIES = 20
SPLIT_PAIRS = (("train", "val"), ("train", "test"), ("val", "test"))

FLOAT_TOLERANCE = 1e-9
METRIC_DIGITS = 4  # metrics in the results CSVs, summaries and test logs
OTHER_DIGITS = 3  # times, sizes and epochs in the results CSVs and summaries
ROUNDING_TOLERANCE = 1e-6  # predictions.csv probabilities are written with 6 decimals
SUM_TOLERANCE = 1e-5
PROBABILITY_TOLERANCE = 1e-5
# Not documented in the configs, so defined here: a value in the outer 10% of a range (log
# scale for log_uniform_values), or the smallest or largest number of a values list, is at the
# edge of the search space.
EDGE_FRACTION = 0.1

RETRAIN_RESOLUTION = 28
RETRAIN_SEED = 0
RETRAIN_CNN = "SmallCNN"
WEIGHT_RUNS = (("SmallCNN", 28), ("ResNet18", 128))
SHUFFLE_SEED = 0
SHUFFLE_MAX_MACRO_F1 = 0.2

Expected = dict[str, tuple[Any, float]]  # key -> (value, tolerance); None means an empty cell


@dataclass
class Report:
    """Check lines, printed as they are added, with the PASS count and the FAILs."""

    lines: list[str] = field(default_factory=list)
    passed: int = 0
    failures: list[str] = field(default_factory=list)

    def write_line(self, line: str) -> None:
        print(line, flush=True)
        self.lines.append(line)

    def add(self, status: str, name: str, detail: str) -> None:
        self.write_line(f"{status} | {name} | {detail}")
        if status == PASS:
            self.passed += 1
        elif status == FAIL:
            self.failures.append(f"{name} | {detail}")

    def check(self, name: str, ok: bool, detail: str) -> None:
        self.add(PASS if ok else FAIL, name, detail)

    def section(self, title: str) -> None:
        self.write_line("")
        self.write_line(f"== {title}")

    @contextmanager
    def guarded(self, name: str) -> Iterator[None]:
        """Report an error in the block as a FAIL of name, so the audit goes on."""
        try:
            yield
        except Exception as exc:
            self.add(FAIL, name, f"{type(exc).__name__}: {exc}")

    def summary(self) -> None:
        self.section("Summary")
        self.write_line(f"PASS {self.passed}, FAIL {len(self.failures)}")
        for failure in self.failures:
            self.write_line(f"FAIL | {failure}")

    def save(self, path: Path) -> None:
        path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


class Run(NamedTuple):
    """One final run folder and its config.json."""

    model: str
    resolution: int
    seed: int
    path: Path
    config: dict[str, Any]

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def label(self) -> str:
        return f"{self.model} {self.resolution} px seed {self.seed}"


class Folders(NamedTuple):
    runs: list[Run]
    excluded: dict[str, list[str]]


class Predictions(NamedTuple):
    indices: np.ndarray
    labels: np.ndarray
    predicted: np.ndarray
    probabilities: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=PARTS, default="all", help="(default: all)")
    return parser.parse_args()


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "unknown (git rev-parse failed)"


def write_header(report: Report, part: str) -> None:
    versions = {**tune_cnn.library_versions(), "scikit-learn": sklearn.__version__}
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    report.write_line("Audit report: saved results before the Analysis stage")
    report.write_line(f"date: {datetime.now():{TIMESTAMP_FORMAT}}")
    report.write_line(f"git commit: {git_commit()}")
    report.write_line(f"part: {part}")
    report.write_line("versions: " + ", ".join(f"{name} {v}" for name, v in versions.items()))
    report.write_line(f"gpu: {gpu}")


def rounding(digits: int) -> float:
    """Largest difference a value rounded to digits decimals can have from the raw value."""
    return 0.5 * 10**-digits + FLOAT_TOLERANCE


def compare(expected: Expected, saved: dict[str, Any]) -> tuple[float, list[str]]:
    """Return the largest numeric difference and the keys that do not match."""
    largest = 0.0
    mismatched = []
    for key, (value, tolerance) in expected.items():
        found = saved.get(key)
        if value is None:
            ok = found in ("", None)
        elif isinstance(value, str):
            ok = found == value
        else:
            try:
                difference = abs(float(found) - float(value))
            except (TypeError, ValueError):
                difference = math.inf
            largest = max(largest, difference)
            ok = difference <= tolerance
        if not ok:
            mismatched.append(key)
    return largest, mismatched


def describe(largest: float, mismatched: list[str]) -> str:
    return f"max diff {largest:.1e}" + (f", mismatched {mismatched}" if mismatched else "")


@cache
def dataset(resolution: int) -> dict[str, Split]:
    """Return the deduplicated splits of one resolution, read once."""
    return load_all(resolution)


@cache
def tuning_configs() -> dict[str, Config]:
    """Return each model's tuning config, loaded and checked by its tuning script."""
    paths = run_classical.CONFIG_PATHS
    classical = {model: tune_classical.load_config(paths[model]) for model in CLASSICAL_MODELS}
    cnn = {model: tune_cnn.load_config(tune_cnn.CONFIG_PATHS[model], model) for model in CNN_MODELS}
    return classical | cnn


def expected_pairs() -> list[tuple[str, int]]:
    return [
        (model, resolution)
        for model, config in tuning_configs().items()
        for resolution in sorted(set(config["resolutions"]))
    ]


@cache
def run_folders() -> Folders:
    """Sort the folders in runs/ into final runs and excluded folders."""
    runs: list[Run] = []
    excluded: dict[str, list[str]] = {"tuning": [], "test run": [], "other": []}
    for path in sorted(p for p in RUNS_DIR.iterdir() if p.is_dir()):
        match = FINAL_RUN_PATTERN.fullmatch(path.name)
        if path.name.startswith(TUNING_PREFIX):
            excluded["tuning"].append(path.name)
        elif match is None or match["model"] not in ALL_MODELS:
            excluded["other"].append(path.name)
        elif match["test"]:
            excluded["test run"].append(path.name)
        else:
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
            runs.append(Run(match["model"], int(match["resolution"]), config["seed"], path, config))
    runs.sort(key=lambda run: (ALL_MODELS.index(run.model), run.resolution, run.seed))
    return Folders(runs, excluded)


def find_run(model: str, resolution: int, seed: int) -> Run:
    matches = [run for run in run_folders().runs if run[:3] == (model, resolution, seed)]
    if len(matches) != 1:
        raise LookupError(
            f"Expected one final run of {model} {resolution} px seed {seed}, found {len(matches)}."
        )
    return matches[0]


@cache
def runs_csv_rows() -> dict[str, tuple[str, dict[str, str]]]:
    """Return {run_name: (CSV file name, row)} from classical_runs.csv and cnn_runs.csv."""
    rows: dict[str, tuple[str, dict[str, str]]] = {}
    for prefix in ("classical", "cnn"):
        path, _ = results_csvs(test_run=False, prefix=prefix)
        for row in read_rows(path):
            if row["run_name"] in rows:
                raise ValueError(f"{row['run_name']} is listed twice in the runs CSVs.")
            rows[row["run_name"]] = (path.name, row)
    return rows


def row_identity(row: dict[str, str]) -> tuple[str, int, int]:
    """Return (model, resolution, seed) of a runs CSV row."""
    return row["model"], int(row["resolution"]), int(row["seed"])


def grouped_runs_csv_rows() -> dict[tuple[str, int], list[dict[str, str]]]:
    groups: dict[tuple[str, int], list[dict[str, str]]] = {}
    for _, row in runs_csv_rows().values():
        groups.setdefault((row["model"], int(row["resolution"])), []).append(row)
    return groups


@cache
def read_predictions(path: Path) -> Predictions:
    """Read a predictions.csv written by run_classical.write_predictions."""
    with path.open(newline="") as file:
        reader = csv.reader(file)
        header = next(reader)
        rows = list(reader)
    if header != run_classical.PREDICTION_COLUMNS:
        raise ValueError(f"{path} has unexpected columns {header}.")
    class_index = {name: i for i, name in enumerate(CLASS_SHORT_NAMES)}
    return Predictions(
        indices=np.array([int(row[0]) for row in rows], dtype=np.int64),
        labels=np.array([class_index[row[1]] for row in rows], dtype=np.int64),
        predicted=np.array([class_index[row[2]] for row in rows], dtype=np.int64),
        probabilities=np.array([[float(value) for value in row[3:]] for row in rows]),
    )


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def prefixed_test_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    """Return compute_metrics under the test_ keys of metrics.json and the runs CSVs."""
    return {f"test_{name}": value for name, value in compute_metrics(labels, predictions).items()}


def read_test_log(path: Path) -> dict[str, str]:
    """Return the logged test accuracy, macro F1 and recalls under their metrics.json keys."""
    keys = dict(zip(CLASS_SHORT_NAMES, CLASS_KEYS))
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        message = line.rsplit(" | ", 1)[-1]
        if message.startswith("accuracy "):
            values["test_accuracy"] = message.split()[1]
        elif message.startswith("macro F1 "):
            values["test_macro_f1"] = message.split()[2]
        elif message.startswith("recall: "):
            for item in message.removeprefix("recall: ").split(", "):
                name, value = item.rsplit(" ", 1)
                values[f"test_recall_{keys[name]}"] = value
    return values


def copied_columns(model: str) -> tuple[list[str], list[str]]:
    """Return (time columns, exact columns) that a runs CSV row copies from metrics.json."""
    if model in CLASSICAL_MODELS:
        return run_classical.TIME_COLUMNS, ["model_bytes"]
    return run_cnn.TIME_COLUMNS, [*run_cnn.SIZE_COLUMNS, "best_epoch"]


def check_final_runs(report: Report) -> None:
    """1. Five runs with seeds 0 to 4 per model and resolution; other folders left out."""
    folders = run_folders()
    pairs = expected_pairs()
    for model, resolution in pairs:
        seeds = sorted(
            run.seed for run in folders.runs if (run.model, run.resolution) == (model, resolution)
        )
        report.check(
            f"1 final runs {model} {resolution} px",
            seeds == sorted(SEEDS),
            f"{len(seeds)} runs, seeds {seeds} (expected {sorted(SEEDS)})",
        )
    unexpected = sorted({(run.model, run.resolution) for run in folders.runs} - set(pairs))
    report.check("1 final runs of other pairs", not unexpected, f"{unexpected or 'none'}")
    wrong_config = [
        run.name
        for run in folders.runs
        if (run.config.get("model"), run.config.get("resolution")) != (run.model, run.resolution)
    ]
    report.check(
        "1 config.json model and resolution",
        not wrong_config,
        f"differ from the folder name: {wrong_config or 'none'}",
    )
    for kind, names in folders.excluded.items():
        listing = ", ".join(names) or "none"
        report.add(INFO, f"1 excluded {kind} folders", f"{len(names)}: {listing}")

    rows = runs_csv_rows()
    found = {run.name for run in folders.runs}
    listed = set(rows)
    wrong_rows = [
        run.name
        for run in folders.runs
        if run.name in rows and row_identity(rows[run.name][1]) != run[:3]
    ]
    report.check(
        "1 runs CSVs list exactly the final runs",
        found == listed and not wrong_rows,
        f"{len(found)} folders, {len(listed)} CSV rows; only in runs/: "
        f"{sorted(found - listed) or 'none'}; only in CSVs: {sorted(listed - found) or 'none'}; "
        f"rows with other model, resolution or seed: {wrong_rows or 'none'}",
    )


def check_predictions(report: Report, run: Run) -> None:
    """2. predictions.csv holds the deduplicated test split with valid probabilities."""
    _, test_labels, test_indices = dataset(run.resolution)["test"]
    saved = read_predictions(run.path / "predictions.csv")
    same_length = len(saved.indices) == len(test_indices)
    indices_equal = same_length and np.array_equal(saved.indices, test_indices)
    labels_equal = same_length and np.array_equal(saved.labels, test_labels)
    sum_error = float(np.abs(saved.probabilities.sum(axis=1) - 1).max())
    chosen = saved.probabilities[np.arange(len(saved.predicted)), saved.predicted]
    # Rounded probabilities of near-ties can swap order, so only a clear gap counts.
    not_max = int((saved.probabilities.max(axis=1) - chosen > ROUNDING_TOLERANCE).sum())
    argmax_differs = int((saved.probabilities.argmax(axis=1) != saved.predicted).sum())
    report.check(
        f"2 predictions {run.label}",
        indices_equal and labels_equal and sum_error <= SUM_TOLERANCE and not_max == 0,
        f"rows {len(saved.indices)}/{len(test_indices)}, indices equal {indices_equal}, "
        f"labels equal {labels_equal}, max |sum - 1| {sum_error:.1e}, "
        f"predicted class below the max probability {not_max} "
        f"(exact argmax differs on {argmax_differs} rounded near-ties)",
    )


def check_metrics(report: Report, run: Run) -> None:
    """3. Metrics recomputed from predictions.csv against metrics.json, test log and runs CSV."""
    saved = read_predictions(run.path / "predictions.csv")
    recomputed = prefixed_test_metrics(saved.labels, saved.predicted)
    metrics = read_json(run.path / "metrics.json")
    csv_name, row = runs_csv_rows()[run.name]
    exact = {key: (value, FLOAT_TOLERANCE) for key, value in recomputed.items()}
    rounded = {key: (value, rounding(METRIC_DIGITS)) for key, value in recomputed.items()}
    time_columns, exact_columns = copied_columns(run.model)
    copied: Expected = {
        **{key: (metrics[key], rounding(OTHER_DIGITS)) for key in time_columns},
        **{key: (metrics[key], 0.0) for key in exact_columns},
    }
    results = {
        "metrics.json": compare(exact, metrics),
        "test_log.txt": compare(rounded, read_test_log(run.path / "test_log.txt")),
        csv_name: compare(rounded, row),
        f"{csv_name} times and sizes vs metrics.json": compare(copied, row),
    }
    report.check(
        f"3 metrics {run.label}",
        not any(mismatched for _, mismatched in results.values()),
        "; ".join(f"{source} {describe(*result)}" for source, result in results.items()),
    )


def mean_std(rows: list[dict[str, str]], column: str) -> tuple[float, float]:
    values = np.array([float(row[column]) for row in rows])
    return float(values.mean()), float(values.std(ddof=1))


def summary_expected(rows: list[dict[str, str]], columns: list[str]) -> Expected:
    """Expected summary row, rounded as run_classical.write_summary rounds it."""
    expected: Expected = {"n_seeds": (len(rows), 0.0)}
    for column in columns:
        digits = METRIC_DIGITS if column in run_classical.METRIC_COLUMNS else OTHER_DIGITS
        mean, std = mean_std(rows, column)
        expected[f"{column}_mean"] = (mean, rounding(digits))
        expected[f"{column}_std"] = (std, rounding(digits))
    return expected


def check_summary(report: Report, prefix: str, models: tuple[str, ...], columns: list[str]) -> None:
    """4. One summary CSV against means and sample stds recomputed from its runs CSV."""
    _, path = results_csvs(test_run=False, prefix=prefix)
    saved = {(row["model"], int(row["resolution"])): row for row in read_rows(path)}
    groups = {pair: rows for pair, rows in grouped_runs_csv_rows().items() if pair[0] in models}
    report.check(
        f"4 {path.name} pairs",
        set(saved) == set(groups),
        f"{len(saved)} rows, {len(groups)} model and resolution pairs in the runs CSV",
    )
    for (model, resolution), rows in groups.items():
        with report.guarded(f"4 {path.name} {model} {resolution} px"):
            largest, mismatched = compare(summary_expected(rows, columns), saved[model, resolution])
            report.check(
                f"4 {path.name} {model} {resolution} px",
                not mismatched,
                f"{len(rows)} seeds, {describe(largest, mismatched)}",
            )


def comparison_expected(
    model: str,
    resolution: int,
    rows: list[dict[str, str]],
    extraction: dict[tuple[str, int], dict[str, str]],
) -> Expected:
    """Expected comparison_summary.csv row, built as in notebooks/A4_comparison.ipynb."""
    metric_tolerance, other_tolerance = rounding(METRIC_DIGITS), rounding(OTHER_DIGITS)
    expected: Expected = {"device": (DEVICES[model], 0.0)}
    for column in ("test_accuracy", "test_macro_f1"):
        mean, std = mean_std(rows, column)
        expected[f"{column}_mean"] = (mean, metric_tolerance)
        expected[f"{column}_std"] = (std, metric_tolerance)
    for key in CLASS_KEYS:
        expected[f"recall_{key}_mean"] = (mean_std(rows, f"test_recall_{key}")[0], metric_tolerance)
    predict_us = mean_std(rows, "predict_us_per_image")[0]
    expected["predict_us_per_image_mean"] = (predict_us, other_tolerance)
    expected["model_bytes_mean"] = (mean_std(rows, "model_bytes")[0], other_tolerance)
    if model in CLASSICAL_MODELS:
        train_extraction = float(extraction["train", resolution]["seconds"])
        extraction_us = float(extraction["test", resolution]["ms_per_image"]) * 1000
        fit_seconds = mean_std(rows, "fit_seconds")[0]
        expected |= {
            "train_extraction_seconds": (train_extraction, FLOAT_TOLERANCE),
            "fit_seconds_mean": (fit_seconds, other_tolerance),
            "train_seconds_mean": (None, 0.0),
            "extraction_us_per_image": (extraction_us, FLOAT_TOLERANCE),
            "n_parameters": (None, 0.0),
            "total_train_seconds": (train_extraction + fit_seconds, other_tolerance),
            "total_us_per_image": (predict_us + extraction_us, other_tolerance),
        }
    else:
        train_seconds = mean_std(rows, "train_seconds")[0]
        expected |= {
            "train_extraction_seconds": (None, 0.0),
            "fit_seconds_mean": (None, 0.0),
            "train_seconds_mean": (train_seconds, other_tolerance),
            "extraction_us_per_image": (None, 0.0),
            "n_parameters": (mean_std(rows, "n_parameters")[0], 0.0),
            "total_train_seconds": (train_seconds, other_tolerance),
            "total_us_per_image": (predict_us, other_tolerance),
        }
    return expected


def check_comparison(report: Report) -> None:
    """4. comparison_summary.csv, including training and prediction cost, from the runs CSVs."""
    path = RESULTS_DIR / "comparison_summary.csv"
    saved_rows = read_rows(path)
    saved = {(row["model"], int(row["resolution"])): row for row in saved_rows}
    extraction = {
        (row["split"], int(row["resolution"])): row
        for row in read_rows(RESULTS_DIR / "extraction_time.csv")
    }
    groups = grouped_runs_csv_rows()
    report.check(
        f"4 {path.name} pairs",
        set(saved) == set(groups),
        f"{len(saved)} rows, {len(groups)} model and resolution pairs in the runs CSVs",
    )
    for (model, resolution), rows in groups.items():
        with report.guarded(f"4 {path.name} {model} {resolution} px"):
            expected = comparison_expected(model, resolution, rows, extraction)
            row = saved[model, resolution]
            extra = sorted(set(row) - set(expected) - {"model", "resolution"})
            largest, mismatched = compare(expected, row)
            report.check(
                f"4 {path.name} {model} {resolution} px",
                not mismatched and not extra,
                f"{len(expected)} columns, {describe(largest, mismatched)}"
                + (f", unchecked columns {extra}" if extra else ""),
            )


def check_tuning_csv(report: Report, path: Path) -> None:
    """5. One tuning CSV: exactly 20 complete tries with scores in [0, 1]."""
    rows = read_rows(path)
    columns = list(rows[0]) if rows else []
    incomplete = [
        i for i, row in enumerate(rows, 1) if any(value in ("", None) for value in row.values())
    ]
    out_of_range = [
        i
        for i, row in enumerate(rows, 1)
        if i not in incomplete
        and not all(0 <= float(row[column]) <= 1 for column in (METRIC, "val_accuracy"))
    ]
    numbers = [int(row["try"]) for row in rows] if "try" in columns else []
    numbered = "try" not in columns or numbers == list(range(1, len(rows) + 1))
    detail = (
        f"{len(rows)} rows (expected {EXPECTED_TRIES}), incomplete rows {incomplete or 'none'}, "
        f"scores outside [0, 1] {out_of_range or 'none'}"
    )
    if "try" in columns:
        detail += f", try numbers 1 to {len(rows)}: {numbered}"
    if "converged" in columns:
        not_converged = sum(row["converged"] != "True" for row in rows)
        detail += f", not converged (reported, not a failure): {not_converged}"
    report.check(
        f"5 tuning CSV {path.name}",
        len(rows) == EXPECTED_TRIES and not incomplete and not out_of_range and numbered,
        detail,
    )


def check_tuning_log(report: Report, run_dir: Path) -> None:
    """5. One tuning sweep folder: no failed tries in its log.txt."""
    lines = (run_dir / "log.txt").read_text(encoding="utf-8").splitlines()
    failed = [line.rsplit(" | ", 1)[-1] for line in lines if "failed:" in line]
    report.check(
        f"5 tuning log {run_dir.name}",
        not failed,
        f"{len(failed)} failed tries logged" + (f", first: {failed[0]}" if failed else ""),
    )


def load_selected(model: str, resolution: int) -> run_classical.Tuned | run_cnn.Tuned:
    """Return the try picked by best_row, through the final-run script's load_tuned."""
    if model in CLASSICAL_MODELS:
        return run_classical.load_tuned(model, resolution)
    return run_cnn.load_tuned(model, resolution, tuning_configs()[model])


def edge_position(value: Any, spec: dict[str, Any]) -> str:
    """Describe where a selected value lies in its search space, by the EDGE_FRACTION rule."""
    if "values" in spec:
        numbers = sorted(
            v for v in spec["values"] if isinstance(v, (int, float)) and not isinstance(v, bool)
        )
        if value not in numbers or len(numbers) < 2:
            return f"{value} (categorical in {spec['values']})"
        at_edge = value in (numbers[0], numbers[-1])
        return f"{value} in {numbers}" + (" AT EDGE" if at_edge else "")
    low, high = spec["min"], spec["max"]
    if spec["distribution"] == "log_uniform_values":
        position = math.log(value / low) / math.log(high / low)
        scale = "log "
    else:
        position = (value - low) / (high - low)
        scale = ""
    at_edge = position < EDGE_FRACTION or position > 1 - EDGE_FRACTION
    return (
        f"{value:.4g} at {position:.2f} of the {scale}range [{low:g}, {high:g}]"
        + (" AT EDGE" if at_edge else "")
    )


def check_selected_settings(report: Report, model: str, resolution: int) -> None:
    """5. The best_row try equals the settings in the final runs' config.json."""
    tuned = load_selected(model, resolution)
    runs = [run for run in run_folders().runs if (run.model, run.resolution) == (model, resolution)]
    matching = [
        run
        for run in runs
        if run.config["tuned_settings"] == tuned.settings
        and run.config["tuning_run_id"] == tuned.run_id
    ]
    report.check(
        f"5 selected settings {model} {resolution} px",
        bool(runs) and len(matching) == len(runs),
        f"best try run {tuned.run_id} (val macro F1 {tuned.val_macro_f1}): "
        f"{format_settings(tuned.settings)}; "
        f"equal in config.json of {len(matching)}/{len(runs)} runs",
    )
    parameters = tuning_configs()[model]["sweep"]["parameters"]
    positions = [
        f"{name}={edge_position(tuned.settings[name], spec)}" for name, spec in parameters.items()
    ]
    report.add(INFO, f"5 search edges {model} {resolution} px", "; ".join(positions))


def image_hashes(images: np.ndarray) -> set[str]:
    return {hashlib.sha256(image.tobytes()).hexdigest() for image in images}


def check_leakage(report: Report, resolution: int) -> None:
    """6. No val or test image appears in train, and no test image in val."""
    splits = dataset(resolution)
    hashes = {split: image_hashes(splits[split][0]) for split in SPLITS}
    shared = {f"{a}-{b}": len(hashes[a] & hashes[b]) for a, b in SPLIT_PAIRS}
    sizes = {split: len(splits[split][0]) for split in SPLITS}
    report.check(
        f"6 leakage {resolution} px",
        not any(shared.values()),
        f"shared SHA-256 hashes {shared}; images {sizes}",
    )


def check_feature_cache(report: Report, resolution: int) -> None:
    """6. The feature cache holds the deduplicated splits' indices and labels."""
    cached, _ = load_features(resolution)
    splits = dataset(resolution)
    equal = {
        split: np.array_equal(cached[split][1], splits[split][1])
        and np.array_equal(cached[split][2], splits[split][2])
        for split in SPLITS
    }
    report.check(
        f"6 feature cache {resolution} px",
        all(equal.values()),
        f"indices and labels equal to the deduplicated splits: {equal}",
    )


def check_normalization(report: Report, resolution: int) -> None:
    """7. Saved normalization stats equal preprocess.channel_stats of the train split."""
    entry = read_json(STATS_PATH)[str(resolution)]
    train_images = dataset(resolution)["train"][0]
    mean, std = channel_stats(train_images)
    saved_mean, saved_std = load_stats(resolution)
    difference = float(max(np.abs(mean - saved_mean).max(), np.abs(std - saved_std).max()))
    report.check(
        f"7 normalization {resolution} px",
        difference <= FLOAT_TOLERANCE
        and entry["n_images"] == len(train_images)
        and entry["split"] == "train",
        f"max diff {difference:.1e}, n_images {entry['n_images']}/{len(train_images)}, "
        f"split {entry['split']}",
    )


def run_checks(report: Report) -> None:
    report.section("1. Final run folders")
    with report.guarded("1 final runs"):
        check_final_runs(report)

    report.section("2. predictions.csv")
    with report.guarded("2 predictions"):
        for run in run_folders().runs:
            with report.guarded(f"2 predictions {run.label}"):
                check_predictions(report, run)

    report.section("3. Recomputed test metrics")
    with report.guarded("3 metrics"):
        for run in run_folders().runs:
            with report.guarded(f"3 metrics {run.label}"):
                check_metrics(report, run)

    report.section("4. Summaries")
    for prefix, models, columns in (
        ("classical", CLASSICAL_MODELS, run_classical.SUMMARY_VALUES),
        ("cnn", CNN_MODELS, run_cnn.SUMMARY_VALUES),
    ):
        with report.guarded(f"4 {prefix}_summary.csv"):
            check_summary(report, prefix, models, columns)
    with report.guarded("4 comparison_summary.csv"):
        check_comparison(report)

    report.section("5. Tuning")
    for path in sorted(RESULTS_DIR.glob("tuning_*.csv")):
        with report.guarded(f"5 tuning CSV {path.name}"):
            check_tuning_csv(report, path)
    with report.guarded("5 tuning logs"):
        tuning_dirs = sorted(p for p in RUNS_DIR.iterdir() if p.name.startswith(TUNING_PREFIX))
        for run_dir in tuning_dirs:
            with report.guarded(f"5 tuning log {run_dir.name}"):
                check_tuning_log(report, run_dir)
    with report.guarded("5 selected settings"):
        for model, resolution in expected_pairs():
            with report.guarded(f"5 selected settings {model} {resolution} px"):
                check_selected_settings(report, model, resolution)

    report.section("6. Leakage and feature cache")
    for resolution in RESOLUTIONS:
        with report.guarded(f"6 leakage {resolution} px"):
            check_leakage(report, resolution)
        with report.guarded(f"6 feature cache {resolution} px"):
            check_feature_cache(report, resolution)

    report.section("7. Normalization statistics")
    for resolution in RESOLUTIONS:
        with report.guarded(f"7 normalization {resolution} px"):
            check_normalization(report, resolution)


def cuda_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; the CNN checks need a CUDA build of PyTorch.")
    return torch.device("cuda")


def free_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def model_params(settings: dict[str, Any]) -> dict[str, Any]:
    """Return the settings that go to build_model, as run_cnn.run_one splits them."""
    return {k: v for k, v in settings.items() if k not in tune_cnn.TRAINING_SETTINGS}


def train_cnn(
    run: Run,
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray],
    device: torch.device,
) -> tuple[nn.Module, FitResult, torch.Tensor, torch.Tensor]:
    """Train like run_cnn.run_one with the run's saved settings, epochs and seed, in memory.

    Returns the model with its best epoch's weights, the fit result and the normalization.
    """
    settings = run.config["tuned_settings"]
    set_seed(run.seed)
    network = build_model(run.model, **model_params(settings)).to(device)
    mean, std = normalization_stats(run.model, run.resolution)
    generator = torch.Generator().manual_seed(run.seed)
    train_batches = DeviceBatches(*train, settings["batch_size"], device, generator)
    val_batches = DeviceBatches(*val, settings["batch_size"], device)
    result = fit(
        network,
        train_batches,
        val_batches,
        nn.CrossEntropyLoss(),
        device,
        mean,
        std,
        epochs=run.config["epochs"],
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
    )
    network.load_state_dict(result.best_state)
    return network, result, mean, std


def predict_test_split(
    network: nn.Module,
    resolution: int,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> np.ndarray:
    """Return softmax probabilities on the test split at the final runs' prediction batch size."""
    images, labels, _ = dataset(resolution)["test"]
    batches = DeviceBatches(images, labels, run_cnn.PREDICT_BATCH_SIZE, device)
    return run_cnn.predict_probabilities(network, batches, device, mean, std).cpu().numpy()


def saved_run_predictions(run: Run, indices: np.ndarray) -> Predictions:
    """Return the run's saved predictions, checked to be in the order of indices."""
    saved = read_predictions(run.path / "predictions.csv")
    if not np.array_equal(saved.indices, indices):
        raise ValueError(f"{run.name}/predictions.csv is not in the order of the test split.")
    return saved


def compare_with_run(
    report: Report,
    name: str,
    run: Run,
    test: Split,
    predictions: np.ndarray,
    extra_ok: bool = True,
    extra_detail: str = "",
) -> None:
    """Report new test predictions against the run's predictions.csv and metrics.json.

    test is the (features or images, labels, indices) split the predictions were made on.
    """
    _, labels, indices = test
    saved = saved_run_predictions(run, indices)
    differences = int((predictions != saved.predicted).sum())
    metrics = prefixed_test_metrics(labels, predictions)
    expected = {key: (value, FLOAT_TOLERANCE) for key, value in metrics.items()}
    largest, mismatched = compare(expected, read_json(run.path / "metrics.json"))
    report.check(
        name,
        differences == 0 and not mismatched and extra_ok,
        f"predicted classes differ on {differences}/{len(predictions)} test images; "
        f"metrics vs metrics.json {describe(largest, mismatched)}{extra_detail}",
    )


def retrain_classical(report: Report, model: str) -> None:
    """8. Refit a classical model with its seed-0 settings and compare with the saved run."""
    run = find_run(model, RETRAIN_RESOLUTION, RETRAIN_SEED)
    data, _ = load_features(RETRAIN_RESOLUTION, ("train", "test"))
    pipeline = build_pipeline(model, run.config["tuned_settings"], run.seed)
    params = json.loads(json.dumps(pipeline.named_steps["model"].get_params()))
    params_equal = params == run.config["model_params"]
    train_features, train_labels, _ = data["train"]
    pipeline.fit(train_features, train_labels)
    compare_with_run(
        report,
        f"8 retrain {run.label}",
        run,
        data["test"],
        pipeline.predict(data["test"][0]),
        params_equal,
        f"; model params equal config.json: {params_equal}",
    )


def retrain_cnn(report: Report) -> None:
    """8. Retrain the small CNN with its seed-0 settings and compare with the saved run."""
    device = cuda_device()
    run = find_run(RETRAIN_CNN, RETRAIN_RESOLUTION, RETRAIN_SEED)
    splits = dataset(run.resolution)
    network, result, mean, std = train_cnn(run, splits["train"][:2], splits["val"][:2], device)
    probabilities = predict_test_split(network, run.resolution, device, mean, std)
    saved_epoch = read_json(run.path / "metrics.json")["best_epoch"]
    compare_with_run(
        report,
        f"8 retrain {run.label}",
        run,
        splits["test"],
        probabilities.argmax(axis=1),
        result.best_epoch == saved_epoch,
        f"; best epoch {result.best_epoch} (saved {saved_epoch})",
    )
    del network
    free_gpu()


def check_saved_weights(report: Report, model: str, resolution: int) -> None:
    """9. Saved best weights reproduce the run's test predictions."""
    device = cuda_device()
    run = find_run(model, resolution, RETRAIN_SEED)
    network = build_model(model, **model_params(run.config["tuned_settings"]))
    weights = run.path / "weights" / f"{run.name}_best.pt"
    network.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    network.to(device)
    mean, std = normalization_stats(model, resolution)
    normalization = {"mean": mean.tolist(), "std": std.tolist()}
    normalization_equal = normalization == run.config["normalization"]
    probabilities = predict_test_split(network, resolution, device, mean, std)
    saved = saved_run_predictions(run, dataset(resolution)["test"][2])
    differences = int((probabilities.argmax(axis=1) != saved.predicted).sum())
    largest = float(np.abs(probabilities - saved.probabilities).max())
    report.check(
        f"9 saved weights {run.label}",
        differences == 0 and largest <= PROBABILITY_TOLERANCE and normalization_equal,
        f"predicted classes differ on {differences}/{len(probabilities)} test images; "
        f"max probability difference {largest:.1e} (tolerance {PROBABILITY_TOLERANCE:g}); "
        f"normalization equal to config.json: {normalization_equal}",
    )
    del network
    free_gpu()


def shuffled(labels: np.ndarray) -> np.ndarray:
    return np.random.default_rng(SHUFFLE_SEED).permutation(labels)


def report_shuffled(
    report: Report, run: Run, accuracy: float, macro_f1: float, val_labels: np.ndarray, extra: str
) -> None:
    majority = np.bincount(val_labels, minlength=N_CLASSES).max() / len(val_labels)
    report.check(
        f"10 shuffled labels {run.model} {run.resolution} px",
        macro_f1 < SHUFFLE_MAX_MACRO_F1,
        f"val accuracy {accuracy:.4f}, val macro F1 {macro_f1:.4f} "
        f"(PASS below {SHUFFLE_MAX_MACRO_F1}); chance: majority-class share of val "
        f"{majority:.4f}, 1/{N_CLASSES} = {1 / N_CLASSES:.4f}{extra}",
    )


def check_shuffled_logreg(report: Report) -> None:
    """10. LR fitted on shuffled train labels, scored on val."""
    run = find_run("LogisticRegression", RETRAIN_RESOLUTION, RETRAIN_SEED)
    data, _ = load_features(RETRAIN_RESOLUTION, ("train", "val"))
    train_features, train_labels, _ = data["train"]
    val_features, val_labels, _ = data["val"]
    pipeline = build_pipeline(run.model, run.config["tuned_settings"], run.seed)
    pipeline.fit(train_features, shuffled(train_labels))
    metrics = compute_metrics(val_labels, pipeline.predict(val_features))
    report_shuffled(report, run, metrics["accuracy"], metrics["macro_f1"], val_labels, "")


def check_shuffled_cnn(report: Report) -> None:
    """10. Small CNN trained on shuffled train labels; val scores of its best epoch."""
    device = cuda_device()
    run = find_run(RETRAIN_CNN, RETRAIN_RESOLUTION, RETRAIN_SEED)
    splits = dataset(run.resolution)
    train_images, train_labels, _ = splits["train"]
    val_images, val_labels, _ = splits["val"]
    network, result, _, _ = train_cnn(
        run, (train_images, shuffled(train_labels)), (val_images, val_labels), device
    )
    best = result.history[result.best_epoch - 1]
    last = result.history[-1]
    report_shuffled(
        report,
        run,
        best.val_accuracy,
        best.val_macro_f1,
        val_labels,
        f"; best epoch {best.epoch}/{last.epoch}, last epoch val macro F1 {last.val_macro_f1:.4f}",
    )
    del network
    free_gpu()


def run_retrain(report: Report) -> None:
    report.section(f"8. Retrain at {RETRAIN_RESOLUTION} px, seed {RETRAIN_SEED}")
    for model in CLASSICAL_MODELS:
        with report.guarded(f"8 retrain {model} {RETRAIN_RESOLUTION} px"):
            retrain_classical(report, model)
    with report.guarded(f"8 retrain {RETRAIN_CNN} {RETRAIN_RESOLUTION} px"):
        retrain_cnn(report)

    report.section("9. Saved CNN weights")
    for model, resolution in WEIGHT_RUNS:
        with report.guarded(f"9 saved weights {model} {resolution} px"):
            check_saved_weights(report, model, resolution)

    report.section(f"10. Shuffled training labels at {RETRAIN_RESOLUTION} px (validation only)")
    with report.guarded("10 shuffled labels LogisticRegression"):
        check_shuffled_logreg(report)
    with report.guarded(f"10 shuffled labels {RETRAIN_CNN}"):
        check_shuffled_cnn(report)


def main() -> None:
    args = parse_args()
    report = Report()
    write_header(report, args.part)
    if args.part in ("checks", "all"):
        run_checks(report)
    if args.part in ("retrain", "all"):
        run_retrain(report)
    report.summary()
    report.save(REPORT_PATH)
    print(f"Saved {REPORT_PATH}")
    raise SystemExit(1 if report.failures else 0)


if __name__ == "__main__":
    main()

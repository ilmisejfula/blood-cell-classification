"""Feature groups and top-k feature selection for the classical models (RQ3).

Every fit uses the training split and the tuned settings of its model and resolution. Features are
ranked by random forest importance, k is chosen on val, and the feature sets all, color, texture,
shape and top-k are each evaluated once per seed on test. The "all" runs must reproduce
results/classical_runs.csv. Rows are appended to results/feature_importance.csv,
results/feature_selection_val.csv and results/feature_selection_runs.csv as each step finishes;
results/feature_selection_summary.csv is written at the end. config.json and log.txt go to
runs/BloodCellClassification_FeatureSelection_<YYYYMMDD>_<HHMMSS>/.
With --test, "_test" is added to the run folder and results CSV names.

Run with: python src/feature_selection.py [--test]
"""

import argparse
import csv
import logging
import platform
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import sklearn

from classical import MODELS, build_pipeline, load_features
from data import REPO_ROOT, RESOLUTIONS, Split
from evaluate import compute_metrics
from features import FEATURE_GROUPS
from run_classical import (
    DATASET,
    METRIC_COLUMNS,
    SEEDS,
    Tuned,
    load_tuned,
    results_csvs,
    write_json,
)
from tune_classical import (
    METRIC,
    RESULTS_DIR,
    RUNS_DIR,
    TEST_SUFFIX,
    append_row,
    best_row,
    close_logger,
    format_settings,
    make_logger,
    read_rows,
)

K_VALUES = (5, 10, 20, 50, 100, 200)
SELECTION_SEED = 0
IMPORTANCE_MODEL = "RandomForest"
ALL_FEATURES = "all"
TOP_K = "top-k"
TEST_RESOLUTIONS = (28,)
TEST_SEEDS = (0,)
TEST_K_VALUES = (5, 10)

IMPORTANCE_DIGITS = 6
IMPORTANCE_COLUMNS = ["resolution", "feature", "group", "importance", "rank"]
VAL_COLUMNS = ["model", "resolution", "k", METRIC, "val_accuracy"]
SET_COLUMNS = ["model", "resolution", "feature_set", "n_features", "k"]
RUN_COLUMNS = [*SET_COLUMNS, "seed", *METRIC_COLUMNS]

RunKey = tuple[str, int, int]  # (model, resolution, seed)


@dataclass(frozen=True)
class Outputs:
    """Result files and logger shared by all steps."""

    importance_csv: Path
    val_csv: Path
    runs_csv: Path
    summary_csv: Path
    logger: logging.Logger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--test",
        action="store_true",
        help=f'short test run (28 px, seed 0, k 5 and 10): add "{TEST_SUFFIX}" to output names',
    )
    return parser.parse_args()


def load_reference_runs(
    resolutions: Sequence[int], seeds: Sequence[int]
) -> dict[RunKey, dict[str, str]]:
    """Return the classical_runs.csv row of every model, resolution and seed to reproduce."""
    path, _ = results_csvs(test_run=False)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run python src/run_classical.py first.")
    rows = {
        (row["model"], int(row["resolution"]), int(row["seed"])): row for row in read_rows(path)
    }
    keys = [(model, res, seed) for model in MODELS for res in resolutions for seed in seeds]
    missing = [key for key in keys if key not in rows]
    if missing:
        raise ValueError(f"{path} has no row for (model, resolution, seed) {missing}.")
    return {key: rows[key] for key in keys}


def group_columns(names: Sequence[str]) -> dict[str, np.ndarray]:
    """Return the column indices of each feature group, checking each feature is in exactly one."""
    groups = {
        group: np.flatnonzero([name.startswith(f"{group}_") for name in names])
        for group in FEATURE_GROUPS
    }
    memberships = np.bincount(np.concatenate(list(groups.values())), minlength=len(names))
    invalid = [name for name, count in zip(names, memberships) if count != 1]
    if invalid:
        raise ValueError(f"Features not in exactly one group of {FEATURE_GROUPS}: {invalid}.")
    return groups


def run_config(
    tuned: dict[tuple[str, int], Tuned],
    resolutions: Sequence[int],
    seeds: Sequence[int],
    k_values: Sequence[int],
) -> dict[str, Any]:
    return {
        "dataset": DATASET,
        "models": list(MODELS),
        "resolutions": list(resolutions),
        "protocol": {
            "fit_split": "train",
            "selection_split": "val",
            "evaluation_split": "test",
            "importance": f"{IMPORTANCE_MODEL} feature_importances_ on all features",
            "selection_metric": METRIC,
            "selection_tie_breaker": "val_accuracy",
            "selection_seed": SELECTION_SEED,
            "feature_sets": [ALL_FEATURES, *FEATURE_GROUPS, TOP_K],
        },
        "k_values": list(k_values),
        "seeds": list(seeds),
        "settings": {
            model: {
                str(resolution): {
                    "tuned_settings": tuned[model, resolution].settings,
                    "tuning_csv": tuned[model, resolution]
                    .csv_path.relative_to(REPO_ROOT)
                    .as_posix(),
                    "tuning_run_id": tuned[model, resolution].run_id,
                }
                for resolution in resolutions
            }
            for model in MODELS
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
        },
    }


def rank_features(
    resolution: int,
    settings: dict[str, Any],
    train: Split,
    names: Sequence[str],
    groups: dict[str, np.ndarray],
    outputs: Outputs,
) -> np.ndarray:
    """Save the random forest importances; return the column indices, most important first."""
    features, labels, _ = train
    pipeline = build_pipeline(IMPORTANCE_MODEL, settings, SELECTION_SEED)
    pipeline.fit(features, labels)
    importances = pipeline.named_steps["model"].feature_importances_
    ranking = np.argsort(-importances, kind="stable")

    group_of = {column: group for group, columns in groups.items() for column in columns}
    for rank, column in enumerate(ranking, start=1):
        row = {
            "resolution": resolution,
            "feature": names[column],
            "group": group_of[column],
            "importance": round(float(importances[column]), IMPORTANCE_DIGITS),
            "rank": rank,
        }
        append_row(outputs.importance_csv, IMPORTANCE_COLUMNS, row)
    sums = ", ".join(
        f"{group} {importances[columns].sum():.4f}" for group, columns in groups.items()
    )
    outputs.logger.info(f"{DATASET}{resolution} | importance sum per group: {sums}")
    return ranking


def fit_and_score(
    model: str,
    settings: dict[str, Any],
    seed: int,
    columns: np.ndarray,
    train: Split,
    held_out: Split,
) -> dict[str, float]:
    """Fit on the given train columns; return the metrics on the held-out split."""
    train_features, train_labels, _ = train
    held_out_features, held_out_labels, _ = held_out
    pipeline = build_pipeline(model, settings, seed)
    # take keeps the C order of the cached arrays, so "all" gets the same input as run_classical.
    pipeline.fit(train_features.take(columns, axis=1), train_labels)
    predictions = pipeline.predict(held_out_features.take(columns, axis=1))
    return compute_metrics(held_out_labels, predictions)


def select_k(
    model: str,
    resolution: int,
    settings: dict[str, Any],
    ranking: np.ndarray,
    k_values: Sequence[int],
    data: dict[str, Split],
    outputs: Outputs,
) -> int:
    """Score every k on val, save each try and return the best k."""
    prefix = f"{model} | {DATASET}{resolution}"
    for k in k_values:
        metrics = fit_and_score(
            model, settings, SELECTION_SEED, ranking[:k], data["train"], data["val"]
        )
        row = {
            "model": model,
            "resolution": resolution,
            "k": k,
            METRIC: round(metrics["macro_f1"], 4),
            "val_accuracy": round(metrics["accuracy"], 4),
        }
        append_row(outputs.val_csv, VAL_COLUMNS, row)
        outputs.logger.info(
            f"{prefix} | k {k}: val accuracy {metrics['accuracy']:.4f}, "
            f"val macro F1 {metrics['macro_f1']:.4f}"
        )
    tries = [
        row
        for row in read_rows(outputs.val_csv)
        if (row["model"], row["resolution"]) == (model, str(resolution))
    ]
    best = best_row(tries)
    outputs.logger.info(
        f"{prefix} | selected k {best['k']}, val macro F1 {best[METRIC]}, "
        f"val accuracy {best['val_accuracy']}"
    )
    return int(best["k"])


def check_reference(row: dict[str, Any], reference: dict[str, str]) -> None:
    """Raise if the rounded test metrics differ from the matching classical_runs.csv row."""
    differences = [
        f"{column} {row[column]} (expected {reference[column]})"
        for column in METRIC_COLUMNS
        if row[column] != float(reference[column])
    ]
    if differences:
        raise RuntimeError(
            f"{row['model']} at {row['resolution']} px, seed {row['seed']}, on all features does "
            f"not reproduce run {reference['run_name']}: {', '.join(differences)}."
        )


def evaluate_feature_sets(
    model: str,
    resolution: int,
    settings: dict[str, Any],
    feature_sets: dict[str, np.ndarray],
    seeds: Sequence[int],
    data: dict[str, Split],
    reference: dict[RunKey, dict[str, str]],
    outputs: Outputs,
) -> None:
    """Evaluate each feature set once per seed on test, checking "all" against the final runs."""
    for name, columns in feature_sets.items():
        for seed in seeds:
            metrics = fit_and_score(model, settings, seed, columns, data["train"], data["test"])
            row = {
                "model": model,
                "resolution": resolution,
                "feature_set": name,
                "n_features": len(columns),
                "k": len(columns) if name == TOP_K else "",
                "seed": seed,
                **{f"test_{metric}": round(value, 4) for metric, value in metrics.items()},
            }
            append_row(outputs.runs_csv, RUN_COLUMNS, row)
            outputs.logger.info(
                f"{model} | {DATASET}{resolution} | seed {seed} | {name} ({len(columns)} "
                f"features): test accuracy {metrics['accuracy']:.4f}, "
                f"test macro F1 {metrics['macro_f1']:.4f}"
            )
            if name == ALL_FEATURES:
                check_reference(row, reference[model, resolution, seed])
    outputs.logger.info(
        f'{model} | {DATASET}{resolution} | "{ALL_FEATURES}" runs match classical_runs.csv'
    )


def run_resolution(
    resolution: int,
    tuned: dict[tuple[str, int], Tuned],
    seeds: Sequence[int],
    k_values: Sequence[int],
    reference: dict[RunKey, dict[str, str]],
    outputs: Outputs,
) -> None:
    """Rank the features, then select k and evaluate every feature set for each model."""
    data, names = load_features(resolution)
    groups = group_columns(names)
    counts = ", ".join(f"{group} {len(columns)}" for group, columns in groups.items())
    outputs.logger.info(f"{DATASET}{resolution} | features: {counts}, {ALL_FEATURES} {len(names)}")

    importance_settings = tuned[IMPORTANCE_MODEL, resolution].settings
    ranking = rank_features(resolution, importance_settings, data["train"], names, groups, outputs)
    for model in MODELS:
        settings = tuned[model, resolution].settings
        outputs.logger.info(
            f"{model} | {DATASET}{resolution} | settings: {format_settings(settings)}"
        )
        k = select_k(model, resolution, settings, ranking, k_values, data, outputs)
        feature_sets = {ALL_FEATURES: np.arange(len(names)), **groups, TOP_K: ranking[:k]}
        evaluate_feature_sets(
            model, resolution, settings, feature_sets, seeds, data, reference, outputs
        )


def write_summary(runs_path: Path, summary_path: Path) -> None:
    """Write mean and sample std (ddof=1) of every metric per model, resolution and feature set."""
    groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in read_rows(runs_path):
        groups.setdefault(tuple(row[column] for column in SET_COLUMNS), []).append(row)
    columns = [*SET_COLUMNS, "n_seeds"]
    columns += [f"{metric}_{stat}" for metric in METRIC_COLUMNS for stat in ("mean", "std")]
    with summary_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for key, rows in groups.items():
            summary: dict[str, Any] = {**dict(zip(SET_COLUMNS, key)), "n_seeds": len(rows)}
            for metric in METRIC_COLUMNS:
                values = np.array([float(row[metric]) for row in rows])
                std = values.std(ddof=1) if len(values) > 1 else np.nan
                summary[f"{metric}_mean"] = round(float(values.mean()), 4)
                summary[f"{metric}_std"] = round(float(std), 4)
            writer.writerow(summary)


def main() -> None:
    args = parse_args()
    resolutions = TEST_RESOLUTIONS if args.test else RESOLUTIONS
    seeds = TEST_SEEDS if args.test else SEEDS
    k_values = TEST_K_VALUES if args.test else K_VALUES
    suffix = TEST_SUFFIX if args.test else ""

    importance_csv = RESULTS_DIR / f"feature_importance{suffix}.csv"
    val_csv = RESULTS_DIR / f"feature_selection_val{suffix}.csv"
    runs_csv, summary_csv = results_csvs(args.test, "feature_selection")
    headers = {importance_csv: IMPORTANCE_COLUMNS, val_csv: VAL_COLUMNS, runs_csv: RUN_COLUMNS}
    for path in headers:
        if path.exists():
            raise FileExistsError(f"{path} already exists; move or delete it before rerunning.")
    tuned = {
        (model, resolution): load_tuned(model, resolution)
        for resolution in resolutions
        for model in MODELS
    }
    reference = load_reference_runs(resolutions, seeds)

    run_name = f"BloodCellClassification_FeatureSelection{suffix}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True)
    write_json(run_dir / "config.json", run_config(tuned, resolutions, seeds, k_values))
    for path, columns in headers.items():
        with path.open("x", newline="") as file:
            csv.DictWriter(file, fieldnames=columns).writeheader()

    logger = make_logger("feature_selection", "FeatureSelection", run_dir / "log.txt")
    outputs = Outputs(importance_csv, val_csv, runs_csv, summary_csv, logger)
    try:
        logger.info(f"run {run_name} started")
        for resolution in resolutions:
            run_resolution(resolution, tuned, seeds, k_values, reference, outputs)
        write_summary(runs_csv, summary_csv)
        logger.info(f"run {run_name} finished")
    except Exception as exc:
        logger.error(f"run failed: {type(exc).__name__}: {exc}")
        raise
    finally:
        close_logger(logger)

    print("Saved:")
    for path in (*headers, summary_csv, run_dir):
        print(f"  {path}")


if __name__ == "__main__":
    main()

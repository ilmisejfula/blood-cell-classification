"""Final runs of the CNNs: best tuned settings, several seeds, one test evaluation.

Settings come from the best try in results/tuning_<Model>_bloodmnist<res>.csv. Each run trains on
train for the config's epochs, validating after every epoch, then evaluates the best epoch's
weights once on test and writes its files to
runs/BloodCellClassification_<Model>_bloodmnist<res>_<YYYYMMDD>_<HHMMSS>/, weights in its weights/.
Every run is appended to results/cnn_runs.csv as it finishes, and runs already listed there are
skipped, so a stopped job can be restarted. results/cnn_summary.csv is written at the end.
With --test, one seed runs and "_test" is added to the run folder and results CSV names;
--epochs then overrides the config's epochs for a quick check. Test prediction is timed at a
fixed batch size for every model. With --wandb, every epoch and the final record are logged.

Run with: python src/run_cnn.py [--model MODEL] [--resolution RES] [--seeds 0 1 2 3 4]
                                [--wandb] [--test [--epochs N]]
"""

import argparse
import csv
import gc
import json
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import wandb
from matplotlib.figure import Figure
from torch import nn

from cnn import (
    MODELS,
    DeviceBatches,
    EpochRecord,
    build_model,
    fit,
    normalization_stats,
    prepare_batch,
    set_seed,
    write_history,
)
from data import CLASS_SHORT_NAMES, REPO_ROOT, RESOLUTIONS, Split, load_all
from evaluate import (
    CLASS_KEYS,
    DPI,
    compute_metrics,
    save_confusion_matrix,
    save_misclassified_grid,
)
from run_classical import (
    DATASET,
    METRIC_COLUMNS,
    SEEDS,
    WandbTarget,
    make_run_dir,
    results_csvs,
    write_json,
    write_predictions,
    write_summary,
)
from tune_classical import (
    METRIC,
    TEST_SUFFIX,
    TIMESTAMP_FORMAT,
    Config,
    append_row,
    best_row,
    close_logger,
    format_settings,
    load_wandb_env,
    make_logger,
    read_rows,
    tuning_csv,
    tuning_stem,
)
from tune_cnn import (
    CONFIG_PATHS,
    EPOCH_KEYS,
    TRAINING_SETTINGS,
    format_epoch,
    library_versions,
    load_config,
)

CHECKPOINT_EVERY = 10  # epochs; the last epoch is always saved too
PREDICT_BATCH_SIZE = 256  # same for every model, so prediction times are comparable
SETTING_TYPES: dict[str, Callable[[str], Any]] = {
    "lr": float,
    "weight_decay": float,
    "batch_size": int,
    "dropout": float,
}
TIME_COLUMNS = ["train_seconds", "val_seconds", "predict_seconds", "predict_us_per_image"]
SIZE_COLUMNS = ["n_parameters", "model_bytes"]
SUMMARY_VALUES = [*METRIC_COLUMNS, *TIME_COLUMNS, "best_epoch", *SIZE_COLUMNS]
RUN_COLUMNS = [
    "run_name",
    "timestamp",
    "model",
    "resolution",
    "seed",
    "settings",
    "tuning_try",
    "best_epoch",
    *METRIC_COLUMNS,
    *TIME_COLUMNS,
    *SIZE_COLUMNS,
]

RunKey = tuple[str, int, int]  # (model, resolution, seed)


@dataclass(frozen=True)
class Tuned:
    """The best tuning try of one model and resolution."""

    settings: dict[str, Any]
    csv_path: Path
    try_number: int
    run_id: str
    val_macro_f1: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=MODELS, help="model to run (default: all)")
    parser.add_argument(
        "--resolution",
        type=int,
        choices=RESOLUTIONS,
        help="resolution to run (default: every resolution in each model's config)",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=list(SEEDS), help="seeds (default: 0 1 2 3 4)"
    )
    parser.add_argument("--wandb", action="store_true", help="log each run to W&B")
    parser.add_argument(
        "--test",
        action="store_true",
        help=f'short test run: first seed only, add "{TEST_SUFFIX}" to output names',
    )
    parser.add_argument(
        "--epochs",
        type=int,
        metavar="N",
        help="with --test only: epochs instead of the config's (for a quick check)",
    )
    args = parser.parse_args()
    if args.epochs is not None and not args.test:
        parser.error("--epochs can only be used together with --test.")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be a positive integer.")
    return args


def load_tuned(model: str, resolution: int, config: Config) -> Tuned:
    """Return the best try of the full tuning CSV, with settings converted to their types."""
    path = tuning_csv(tuning_stem(model, resolution, test=False))
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing tuning results {path}. "
            f"Run python src/tune_cnn.py --model {model} --resolution {resolution} first."
        )
    rows = read_rows(path)
    if len(rows) != config["budget"]:
        raise ValueError(f"{path} has {len(rows)} tries; expected {config['budget']}.")
    best = best_row(rows)
    parameters = config["sweep"]["parameters"]
    unknown = [name for name in parameters if name not in SETTING_TYPES]
    if unknown:
        raise ValueError(f"No type conversion defined for tuned settings {unknown}.")
    settings = {name: SETTING_TYPES[name](best[name]) for name in parameters}
    return Tuned(settings, path, int(best["try"]), best["run_id"], best[METRIC])


def open_runs_csv(path: Path) -> dict[RunKey, str]:
    """Create the per-run CSV if needed; return {(model, resolution, seed): run_name} in it."""
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        with path.open("x", newline="") as file:
            csv.DictWriter(file, fieldnames=RUN_COLUMNS).writeheader()
        return {}
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != RUN_COLUMNS:
            raise ValueError(f"{path} has columns {reader.fieldnames}; expected {RUN_COLUMNS}.")
        return {
            (row["model"], int(row["resolution"]), int(row["seed"])): row["run_name"]
            for row in reader
        }


def run_config(
    model: str,
    resolution: int,
    seed: int,
    tuned: Tuned,
    epochs: int,
    n_parameters: int,
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    return {
        "model": model,
        "dataset": DATASET,
        "resolution": resolution,
        "seed": seed,
        "tuned_settings": tuned.settings,
        "epochs": epochs,
        "predict_batch_size": PREDICT_BATCH_SIZE,
        "n_parameters": n_parameters,
        "normalization": {"mean": mean.tolist(), "std": std.tolist()},
        "tuning_csv": tuned.csv_path.relative_to(REPO_ROOT).as_posix(),
        "tuning_try": tuned.try_number,
        "tuning_run_id": tuned.run_id,
        "versions": library_versions(),
        "gpu": torch.cuda.get_device_name(device),
    }


def save_weights(state: dict[str, torch.Tensor], path: Path) -> None:
    torch.save({name: tensor.detach().cpu() for name, tensor in state.items()}, path)


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    batches: DeviceBatches,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Return softmax probabilities on the device for every image, in batch order."""
    model.eval()
    return torch.cat([
        model(prepare_batch(images, device, mean, std)).softmax(dim=1) for images, _ in batches
    ])


def timed_test_prediction(
    model: nn.Module,
    test_batches: DeviceBatches,
    warmup_batches: DeviceBatches,
    device: torch.device,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> tuple[np.ndarray, float]:
    """Return test probabilities and the seconds taken, after an untimed warm-up pass.

    The warm-up runs on warmup_batches, so the test split goes through the model once.
    """
    predict_probabilities(model, warmup_batches, device, mean, std)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    probabilities = predict_probabilities(model, test_batches, device, mean, std)
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    return probabilities.cpu().numpy(), seconds


def save_training_curves(history: list[EpochRecord], best_epoch: int, path: Path) -> None:
    """Save train and val loss and accuracy per epoch, with the best epoch marked."""
    epochs = [record.epoch for record in history]
    figure = Figure(figsize=(11, 4), layout="constrained")
    for ax, name in zip(figure.subplots(1, 2), ("loss", "accuracy")):
        for split in ("train", "val"):
            ax.plot(epochs, [getattr(record, f"{split}_{name}") for record in history], label=split)
        ax.axvline(best_epoch, color="grey", linestyle="--", label=f"best epoch ({best_epoch})")
        ax.set_xlabel("epoch")
        ax.set_ylabel(name)
        ax.legend()
    figure.savefig(path, dpi=DPI)


def run_one(
    model: str,
    resolution: int,
    seed: int,
    tuned: Tuned,
    epochs: int,
    data: dict[str, Split],
    test_run: bool,
    wandb_target: WandbTarget | None,
    device: torch.device,
) -> dict[str, Any]:
    """Train one seed, evaluate its best epoch once on test, write its files; return its CSV row."""
    stem = tuning_stem(model, resolution, test_run)
    run_dir = make_run_dir(stem)
    run_name = run_dir.name
    prefix = f"{model} | {DATASET}{resolution} | seed {seed}"
    with ExitStack() as stack:
        log = make_logger(f"run_cnn.{run_name}", prefix, run_dir / "log.txt")
        stack.callback(close_logger, log)
        test_log = make_logger(f"run_cnn.{run_name}.test", prefix, run_dir / "test_log.txt")
        stack.callback(close_logger, test_log)
        log.info(f"run {run_name} started")
        log.info(
            f"settings: {format_settings(tuned.settings)} (best tuning try "
            f"{tuned.try_number:02d}, run {tuned.run_id}, val macro F1 {tuned.val_macro_f1})"
        )
        set_seed(seed)
        model_params = {k: v for k, v in tuned.settings.items() if k not in TRAINING_SETTINGS}
        network = build_model(model, **model_params).to(device)
        n_parameters = sum(p.numel() for p in network.parameters())
        mean, std = normalization_stats(model, resolution)
        config = run_config(
            model, resolution, seed, tuned, epochs, n_parameters, mean, std, device
        )
        write_json(run_dir / "config.json", config)
        log.info(f"parameters: {n_parameters:,}, epochs: {epochs}")
        run = None
        if wandb_target is not None:
            entity, project = wandb_target
            # Entered last, so the W&B run is finished before the loggers close.
            run = stack.enter_context(wandb.init(
                entity=entity,
                project=project,
                name=run_name,
                group=f"final_{stem}",
                job_type="final",
                config=config,
            ))

        batch_size = tuned.settings["batch_size"]
        generator = torch.Generator().manual_seed(seed)
        train_images, train_labels, _ = data["train"]
        val_images, val_labels, _ = data["val"]
        train_batches = DeviceBatches(train_images, train_labels, batch_size, device, generator)
        val_batches = DeviceBatches(val_images, val_labels, batch_size, device)

        weights_dir = run_dir / "weights"
        weights_dir.mkdir()

        def on_epoch(record: EpochRecord) -> None:
            log.info(format_epoch(record))
            if run is not None:
                run.log({key: getattr(record, key) for key in EPOCH_KEYS})
            if record.epoch % CHECKPOINT_EVERY == 0 or record.epoch == epochs:
                save_weights(
                    network.state_dict(), weights_dir / f"{run_name}_epoch{record.epoch:03d}.pt"
                )

        result = fit(
            network,
            train_batches,
            val_batches,
            nn.CrossEntropyLoss(),
            device,
            mean,
            std,
            epochs=epochs,
            lr=tuned.settings["lr"],
            weight_decay=tuned.settings["weight_decay"],
            on_epoch=on_epoch,
        )
        del train_batches  # frees the train split on the GPU before the test split is moved there
        best = result.history[result.best_epoch - 1]
        train_seconds = sum(record.train_time_s for record in result.history)
        val_seconds = sum(record.val_time_s for record in result.history)
        log.info(
            f"training done: best epoch {best.epoch:03d}, val macro F1 {best.val_macro_f1:.4f}, "
            f"val accuracy {best.val_accuracy:.4f}, train {train_seconds:.1f} s, "
            f"val {val_seconds:.1f} s"
        )
        write_history(result.history, run_dir / "history.csv")
        save_training_curves(
            result.history, result.best_epoch, run_dir / "plots" / "training_curves.png"
        )
        best_path = weights_dir / f"{run_name}_best.pt"
        save_weights(result.best_state, best_path)

        network.load_state_dict(result.best_state)
        test_images, test_labels, test_indices = data["test"]
        del val_batches
        test_batches = DeviceBatches(test_images, test_labels, PREDICT_BATCH_SIZE, device)
        warmup_batches = DeviceBatches(val_images, val_labels, PREDICT_BATCH_SIZE, device)
        probabilities, predict_seconds = timed_test_prediction(
            network, test_batches, warmup_batches, device, mean, std
        )
        predictions = probabilities.argmax(axis=1)
        metrics = compute_metrics(test_labels, predictions)
        record = {
            **{f"test_{name}": value for name, value in metrics.items()},
            "best_epoch": best.epoch,
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "predict_seconds": predict_seconds,
            "predict_us_per_image": predict_seconds / len(test_labels) * 1_000_000,
            "n_parameters": n_parameters,
            "model_bytes": best_path.stat().st_size,
        }
        write_json(run_dir / "metrics.json", record)
        write_predictions(
            run_dir / "predictions.csv", test_indices, test_labels, predictions, probabilities
        )
        save_confusion_matrix(test_labels, predictions, run_dir / "plots" / "confusion_matrix.png")
        save_misclassified_grid(
            test_images,
            test_labels,
            predictions,
            test_indices,
            run_dir / "plots" / "misclassified.png",
        )

        test_log.info(f"run {run_name}")
        test_log.info(f"best epoch {best.epoch:03d} (val macro F1 {best.val_macro_f1:.4f})")
        test_log.info(f"test images: {len(test_labels)}")
        test_log.info(f"accuracy {metrics['accuracy']:.4f}")
        test_log.info(f"macro F1 {metrics['macro_f1']:.4f}")
        recalls = ", ".join(
            f"{name} {metrics[f'recall_{key}']:.4f}"
            for name, key in zip(CLASS_SHORT_NAMES, CLASS_KEYS)
        )
        test_log.info(f"recall: {recalls}")
        test_log.info(
            f"prediction time {predict_seconds:.3f} s at batch size {PREDICT_BATCH_SIZE}, "
            f"{record['predict_us_per_image']:.3f} us per image"
        )
        test_log.info(f"parameters {n_parameters}, model size {record['model_bytes']} bytes")

        if run is not None:
            run.log({
                **record,
                "test_confusion_matrix": wandb.plot.confusion_matrix(
                    y_true=test_labels.tolist(),
                    preds=predictions.tolist(),
                    class_names=list(CLASS_SHORT_NAMES),
                ),
            })

    return {
        "run_name": run_name,
        "timestamp": datetime.now().strftime(TIMESTAMP_FORMAT),
        "model": model,
        "resolution": resolution,
        "seed": seed,
        "settings": json.dumps(tuned.settings),
        "tuning_try": tuned.try_number,
        "best_epoch": best.epoch,
        **{column: round(record[column], 4) for column in METRIC_COLUMNS},
        **{column: round(record[column], 3) for column in TIME_COLUMNS},
        **{column: record[column] for column in SIZE_COLUMNS},
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; the CNN runs need a CUDA build of PyTorch.")
    device = torch.device("cuda")
    models = list(MODELS) if args.model is None else [args.model]
    configs = {model: load_config(CONFIG_PATHS[model], model) for model in models}
    pairs = [
        (model, resolution)
        for model in models
        for resolution in sorted(set(configs[model]["resolutions"]))
        if args.resolution in (None, resolution)
    ]
    if not pairs:
        raise ValueError(f"None of {models} is tuned at {args.resolution} px.")
    seeds = sorted(set(args.seeds))
    if args.test:
        seeds = seeds[:1]
    tuned = {pair: load_tuned(*pair, configs[pair[0]]) for pair in pairs}
    runs_path, summary_path = results_csvs(args.test, prefix="cnn")
    finished = open_runs_csv(runs_path)

    wandb_target = None
    if args.wandb:
        wandb_target = load_wandb_env()
        print(f"W&B entity: {wandb_target[0]}, project: {wandb_target[1]}")

    for resolution in sorted({resolution for _, resolution in pairs}):
        data = load_all(resolution)
        for model in [m for m, r in pairs if r == resolution]:
            for seed in seeds:
                done = finished.get((model, resolution, seed))
                if done is not None:
                    print(
                        f"{datetime.now():{TIMESTAMP_FORMAT}} | {model} | {DATASET}{resolution} | "
                        f"seed {seed} | skipped: already in {runs_path.name} as {done}"
                    )
                    continue
                row = run_one(
                    model,
                    resolution,
                    seed,
                    tuned[model, resolution],
                    args.epochs or configs[model]["epochs"],
                    data,
                    args.test,
                    wandb_target,
                    device,
                )
                append_row(runs_path, RUN_COLUMNS, row)
                gc.collect()
                torch.cuda.empty_cache()

    write_summary(runs_path, summary_path, SUMMARY_VALUES)
    print("Saved:")
    for path in (runs_path, summary_path):
        print(f"  {path}")


if __name__ == "__main__":
    main()

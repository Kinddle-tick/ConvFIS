"""Task: compare trajectory forecasters and generate the panels for Figures 1–4."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt

from release_tool.reproduction.checkpoints import TRAINING_MODULES, load_model, load_training_checkpoint
from release_tool.reproduction.data import FORECAST, GROUPS, difficulty_groups, load_eval_data
from release_tool.reproduction.figures import FigureReporter, positive_int
from release_tool.reproduction.metrics import trajectory_errors


METRICS = {
    "euclidean": "Euclidean distance", "mae": "MAE", "mape": "MAPE(%)",
    "mse": "MSE", "rmse": "RMSE",
}


@torch.inference_mode()
def predict(model, samples, batch_size, device):
    """Measure synchronized model time, excluding checkpoint and data transfers."""
    predictions = []
    seconds = 0.0
    for start in range(0, len(samples), batch_size):
        batch = torch.as_tensor(samples[start:start + batch_size], device=device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        before = perf_counter()
        result = model(batch, mode="test")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds += perf_counter() - before
        prediction = result["output"] if isinstance(result, dict) else result
        predictions.append(prediction.cpu().numpy())
    return np.concatenate(predictions), seconds * 1000 / len(samples)


def evaluate(data, names, batch_size, device, checkpoints=None):
    checkpoints = checkpoints or {}
    groups = difficulty_groups(data)
    print(f"MixTrack-{data.interval_s}s, {len(data)} windows",
          {group: len(ids) for group, ids in groups.items()}, flush=True)
    targets = data.inverse(data.targets)
    indicators = {}
    curves = {}
    for name in names:
        if name in checkpoints:
            model = load_training_checkpoint(name, checkpoints[name], data.interval_s, device)
        else:
            model = load_model(f"benchmark/{data.interval_s}s/{name}", device=device)
        predictions, ms = predict(model, data.samples, batch_size, device)
        predictions = data.inverse(predictions)
        if predictions.shape != targets.shape or not np.isfinite(predictions).all():
            raise ValueError(f"Invalid predictions for {name} on MixTrack-{data.interval_s}s")
        values = {
            ("total_params", "/"): sum(p.numel() for p in model.parameters()),
            ("trainable_params", "/"): sum(p.numel() for p in model.parameters() if p.requires_grad),
            ("eval_time_per_item_ms", "/"): ms,
            ("eval_items_per_ms", "/"): 1 / ms,
        }
        for group, ids in {"all": slice(None), **groups}.items():
            if group != "all" and not len(ids):
                continue
            errors = trajectory_errors(predictions[ids], targets[ids])
            for key, value in errors.items():
                values[METRICS[key], group] = value
        indicators[name] = values
        distances = np.linalg.norm(predictions[..., :2] - targets[..., :2], axis=-1)
        curves[name] = distances.mean(axis=0)
        print(f"{name}   ADE {distances.mean():.7g}", flush=True)

    table = pd.DataFrame(indicators)
    table.index.names = ["metric_name", "group_name"]
    times = pd.Index(np.arange(1, FORECAST + 1) * data.interval_s, name="time_s")
    return table, pd.DataFrame(curves, index=times)


def draw_panels(table, curves, interval, reporter):
    names = table.columns
    palette = dict(zip(TRAINING_MODULES, (
        "#567daf", "#d88c48", "#639878", "#9e75a6", "#64a8af", "#b19b51", "#8d9199", "#be4245"
    )))
    colors = [palette[name] for name in names]
    for group in ("all", *GROUPS):
        metrics = ("Euclidean distance", "MAPE(%)") if group == "all" else ("Euclidean distance",)
        for metric in metrics:
            fig, ax = plt.subplots(figsize=(5.1, 3.6), layout="constrained")
            if (metric, group) in table.index:
                values = table.loc[(metric, group)]
                bars = ax.bar(names, values, color=colors)
                ax.bar_label(bars, fmt="%.4g", fontsize=7, padding=2)
                ax.set_ylim(0, max(values.max() * 1.16, 1e-9))
                ax.tick_params(axis="x", labelrotation=45, labelsize=8)
            else:
                ax.text(0.5, 0.5, "No windows in this group", ha="center", transform=ax.transAxes)
            ax.set_ylabel("ADE (°)" if metric == "Euclidean distance" else "MAPE (%)")
            reporter.save(fig, f"compare_1d_{group}_{metric.replace(' ', '_')}")

    fig, ax = plt.subplots(figsize=(5.1, 3.6), layout="constrained")
    for name in names:
        ax.plot(curves.index, curves[name], label=name, color=palette[name])
    ax.set(xlabel="Forecast time (s)", ylabel="Mean Euclidean distance (°)")
    ax.legend(fontsize=8, ncols=2)
    reporter.save(fig, "compare_by_time_all_euclidean")

    if interval == 10:
        parameters = table.loc[("trainable_params", "/")]
        for row, suffix, ylabel in (
            (("eval_items_per_ms", "/"), "speed", "Throughput (samples/ms)"),
            (("MSE", "all"), "MSE", "MSE (°²)"),
        ):
            fig, ax = plt.subplots(figsize=(5.1, 3.6), layout="constrained")
            values = table.loc[row]
            ax.scatter(parameters, values, color=colors)
            ax.set(xscale="log", xlabel="Trainable parameters", ylabel=ylabel)
            ax.margins(x=0.18, y=0.18)
            for name in names:
                ax.annotate(name, (parameters[name], values[name]), xytext=(0, 5),
                            textcoords="offset points", ha="center", fontsize=8)
            reporter.save(fig, f"compare_2d_all_[trainable_params-{suffix}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, choices=(6, 10, 20), nargs="+", default=[6, 10, 20])
    parser.add_argument("--models", nargs="+", choices=list(TRAINING_MODULES), default=list(TRAINING_MODULES))
    parser.add_argument("--checkpoint", nargs=2, action="append", default=[], metavar=("MODEL", "DIR"),
                        help="Use a training run or checkpoint directory for one model. Repeat for more models.")
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--limit", type=positive_int, help="Evaluate only the first N windows per interval")
    parser.add_argument("--device", type=torch.device, default="cpu")
    parser.add_argument("--output-dir", type=Path, help="Root for per-interval tables and SVG panels")
    args = parser.parse_args()
    checkpoints = dict(args.checkpoint)
    if checkpoints and len(args.seconds) != 1:
        parser.error("Specify a single --seconds value when comparing local checkpoints")
    if len(checkpoints) != len(args.checkpoint) or not checkpoints.keys() <= set(args.models):
        parser.error("Each --checkpoint must name a different model selected by --models")
    partial = set(args.models) != set(TRAINING_MODULES)
    if args.limit or (partial and not checkpoints):
        default_dir = "output/preview"
    else:
        default_dir = "output/local" if checkpoints else "output/panels"
    root = args.output_dir or Path(default_dir)
    for interval in args.seconds:
        data = load_eval_data(interval, limit=args.limit)
        reporter = FigureReporter(root / f"{interval}s")
        metrics, curves = evaluate(data, args.models, args.batch_size, args.device, checkpoints)
        reporter.table(metrics, "indicator")
        reporter.table(curves, "euclidean_by_step")
        draw_panels(metrics, curves, interval, reporter)
        del data

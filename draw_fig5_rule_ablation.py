"""Task: evaluate ConvFIS checkpoints on MixTrack-20s and draw the rule-count ablation in Figure 5."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from model.training import ABLATION_BATCHES
from release_tool.reproduction.checkpoints import load_model, load_training_checkpoint
from release_tool.reproduction.data import load_eval_data
from release_tool.reproduction.figures import FigureReporter, analysis_parser, infer
from release_tool.reproduction.metrics import trajectory_errors


def evaluate_ablation(data, batch_size, device, checkpoints=None):
    if checkpoints:
        models = (load_training_checkpoint("ConvFIS", path, data.interval_s, device) for path in checkpoints)
    else:
        models = (load_model(f"ablation/{count}", device=device) for count in ABLATION_BATCHES)
    target = data.inverse(data.targets)
    results = {}
    for model in models:
        count = model.defuzzifier.rule_num
        if count in results:
            raise ValueError(f"Choose only one checkpoint for {count} rules")
        predicted = infer(model, data.samples, "output", batch_size, device)
        results[count] = {
            "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
            **trajectory_errors(data.inverse(predicted), target),
        }
    return pd.DataFrame(results).sort_index(axis=1)


def draw_ablation(metrics):
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, key, label, panel in zip(axes, ("mape", "trainable_params"),
                                     ("MAPE (%)", "Trainable parameters"), "ab"):
        values = metrics.loc[key].to_numpy()
        bars = ax.bar(np.arange(len(values)), values, color="#5289ac", width=0.72)
        if key == "trainable_params":
            ax.set_yscale("log")
            ax.set_ylim(1000, 1e6)
            labels = [str(int(x)) for x in values]
        else:
            ax.set_ylim(0, max(values) * 1.16)
            labels = [f"{x:.4f}" for x in values]
        ax.bar_label(bars, labels=labels, padding=3, fontsize=8)
        ax.set_xticks(np.arange(len(values)), metrics.columns)
        ax.set(xlabel="Rule number", ylabel=label)
        ax.set_title(panel, loc="left", fontweight="bold")
    return figure


if __name__ == "__main__":
    parser = analysis_parser(__doc__)
    parser.add_argument("--checkpoints", type=Path, nargs="+", metavar="DIR",
                        help="Use only these local runs or checkpoint directories, one per rule count.")
    args = parser.parse_args()
    data = load_eval_data(20, limit=args.limit)
    metrics = evaluate_ablation(data, args.batch_size, args.device, args.checkpoints)
    reporter = FigureReporter.from_args(args)
    reporter.table(metrics, "fig5_ablation")
    reporter.save(draw_ablation(metrics), "fig5")

"""Task: draw the firing levels and correlations of the 64 rules in Figure 6."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from frame.painter_format import PlotTemplate
from release_tool.reproduction.checkpoints import load_rule_model
from release_tool.reproduction.data import load_eval_data
from release_tool.reproduction.figures import FigureReporter, analysis_parser, infer
from release_tool.reproduction.rule_plots import plot_rule_correlations


def draw_firing_levels(levels, reporter):
    """Use the same model for the firing levels and both correlation panels."""
    style = PlotTemplate(mode="draft_mode", **{"fontsize.label": 10})
    figure, axes = plt.subplots(2, 2, figsize=(9, 7.3), layout="constrained",
                                gridspec_kw={"height_ratios": (0.75, 1)})
    means = levels.mean(axis=0)
    rule_ids = np.arange(1, len(means) + 1)
    palette = np.array(style.color_palette(len(means) + 20)[20:])
    for ax, order in zip(axes[0], (np.arange(len(means)), np.argsort(-means))):
        ax.bar(rule_ids, means[order], color=palette[order])
        ax.set_ylabel("Average firing level")
    axes[0, 0].set_xticks(rule_ids[::5])
    axes[0, 0].set_xlabel("Rule ID")
    axes[0, 1].set_xticks([])
    axes[0, 1].set_xlabel("Sorted rule")
    corr, _, _ = plot_rule_correlations(*axes[1], levels, style)
    for ax, panel in zip(axes.flat, "abcd"):
        ax.set_title(panel, loc="left", fontweight="bold")
    reporter.table(pd.DataFrame({"mean_firing_level": means}, index=rule_ids), "fig6_firing_levels")
    reporter.table(pd.DataFrame(corr, index=rule_ids, columns=rule_ids), "fig6_pearson")
    reporter.save(figure, "fig6")


if __name__ == "__main__":
    parser = analysis_parser(__doc__)
    parser.add_argument("--run", type=Path, help="Local 64-rule training run or checkpoint directory")
    args = parser.parse_args()
    model = load_rule_model("rules/37", args.device, args.run)
    data = load_eval_data(20, limit=args.limit)
    levels = infer(model, data.samples, "firing_level", args.batch_size, args.device)
    draw_firing_levels(levels, FigureReporter.from_args(args))

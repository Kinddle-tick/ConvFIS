"""Task: reproduce Figure 8 from the initial, epoch 64 and epoch 500 antecedents."""

from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from release_tool.reproduction.figures import FigureReporter, analysis_parser, infer
from release_tool.reproduction.rule_plots import plot_rule_assignments
from frame.painter_format import PlotTemplate
from release_tool.reproduction.checkpoints import load_rule_model
from release_tool.reproduction.data import load_eval_data

SNAPSHOTS = {0: "init_train", 64: "cp_train64", 500: "cp_train500"}
STRIDE = 10
MAX_PER_RULE = 1000


if __name__ == "__main__":
    parser = analysis_parser(__doc__)
    parser.add_argument("--run", type=Path, help="One 64-rule training run with snapshots at epochs 0, 64 and 500")
    args = parser.parse_args()
    if args.run:
        for name in SNAPSHOTS.values():
            folder = args.run / "models" / name
            if not (folder / "config.json").is_file():
                parser.error(f"Missing {folder}. Use a complete 500-epoch run trained with --experiment rules.")
    reporter = FigureReporter.from_args(args)
    data = load_eval_data(20, limit=args.limit)
    # Stride over the original validation order before running the independent windows.
    samples = data.samples[::STRIDE]
    locations = data.inverse(samples)
    palette = PlotTemplate(mode="draft_mode").color_palette(64 + 20)[20:]
    figure, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharex=True, sharey=True)
    assignments = []
    for ax, (epoch, name) in zip(axes, SNAPSHOTS.items()):
        checkpoint = args.run / "models" / name if args.run else None
        model = load_rule_model(f"antecedents/{epoch}", args.device, checkpoint)
        weights = infer(model, samples, "phi", args.batch_size, args.device)
        selected = plot_rule_assignments(ax, locations, weights, palette, cap=MAX_PER_RULE)
        for rule, indices in selected.items():
            assignments.append(pd.DataFrame({
                "epoch": epoch, "rule_id": rule + 1, "weight": weights[indices, rule],
                "window_index": indices * STRIDE,
            }))
        ax.set_title("Initialization (epoch 0)" if epoch == 0 else f"Epoch {epoch}")
    axes[0].set_ylabel("Latitude (°)")
    legend = [Line2D([], [], color=color, label=str(i)) for i, color in enumerate(palette, 1)]
    figure.legend(handles=legend, ncol=16, loc="lower center", fontsize=8, frameon=False)
    figure.tight_layout(rect=(0, 0.2, 1, 1))
    table = pd.concat(assignments, ignore_index=True).set_index(["epoch", "window_index"])
    reporter.table(table, "fig8_assignments")
    reporter.save(figure, "fig8")

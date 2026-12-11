"""Task: reproduce Figure 9. Raw routes, global standardization and example sliding windows."""

import argparse
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure

from release_tool.reproduction.data import FORECAST, OBSERVED, load_eval_data


def draw(window_start: int | None) -> Figure:
    # Only the full tracks and fitted scalers are needed, not all evaluation windows.
    routes = load_eval_data(6, limit=1).tracks
    data = load_eval_data(20, limit=1)
    scaled = [data.scaler.transform(track.copy()) for track in data.tracks]
    example = scaled[0]  # sample_id=0, highlighted in both panels of part b.
    last_start = len(example) - OBSERVED - FORECAST
    if window_start is None:
        window_start = last_start // 2
    if not 0 <= window_start <= last_start:
        raise ValueError(f"--window-start must be between 0 and {last_start}.")

    fig = Figure(figsize=(12.8, 6.3), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.38))
    ax = fig.add_subplot(grid[:, 0])
    for track in routes:
        ax.plot(track[:, 0], track[:, 1], linewidth=0.35, alpha=0.75)
    ax.set(title=f"a   {len(routes)} tracks (6 s)", xlabel="Longitude (°)", ylabel="Latitude (°)")
    ax.grid(alpha=0.35)

    pair = grid[0, 1].subgridspec(1, 2)
    for column, tracks in enumerate((data.tracks, scaled)):
        ax = fig.add_subplot(pair[0, column])
        for track in tracks:
            ax.plot(track[:, 0], track[:, 1], color="green", alpha=0.09, linewidth=0.7)
        ax.plot(tracks[0][:, 0], tracks[0][:, 1], color="#be2026", linewidth=1.6)
        if column == 0:
            ax.set(title="b   Raw coordinates (20 s)", xlabel="Longitude (°)", ylabel="Latitude (°)")
        else:
            ax.set(title="Standardized coordinates", xlabel="Standardized longitude",
                   ylabel="Standardized latitude")

    # The published schematic does not identify its exact windows. Show three
    # examples from the stride-one sequence, with zero-based start indices.
    starts = sorted({0, window_start, last_start})
    if len(starts) == 2:
        starts.insert(1, last_start // 2)
    windows = grid[1, 1].subgridspec(1, 3)
    for column, start in enumerate(starts):
        ax = fig.add_subplot(windows[0, column])
        observed = example[start:start + OBSERVED]
        target = example[start + OBSERVED - 1:start + OBSERVED + FORECAST]
        ax.plot(example[:, 0], example[:, 1], color="#bbbbbb", linewidth=1.3)
        ax.plot(observed[:, 0], observed[:, 1], color="#0077ae", linewidth=2.5,
                label=rf"$X_{{obs}}$ ({OBSERVED} steps)")
        # Connect the target to the last observation without counting it twice.
        ax.plot(target[:, 0], target[:, 1], color="#be2026", linewidth=2.5,
                label=rf"$X_{{true}}$ ({FORECAST} steps)")
        ax.scatter(*observed[-1, :2], marker="*", color="black", s=50, zorder=3)
        ax.set(xticks=[], yticks=[], title=("c   " if column == 0 else "") + f"Window start {start}")
        if column == 2:
            ax.legend(loc="lower right", fontsize=8, frameon=False)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window-start", type=int,
                        help="Zero-based start on the 20 s track with sample_id=0 (default: midpoint).")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "output/figures")
    args = parser.parse_args()
    output = args.output_dir / "fig9.svg"
    with rc_context({"svg.fonttype": "none", "svg.hashsalt": "convfis-9"}):
        figure = draw(args.window_start)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, metadata={"Date": None})
    print(output)

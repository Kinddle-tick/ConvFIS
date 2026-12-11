"""Task: reproduce Figure 1. Compare ADE and MAPE across the three MixTrack sampling intervals.

First run `python main_eval_compare_all.py` to generate the 6s, 10s and 20s panels.
"""

from release_tool.picture_combine import draw_figure


if __name__ == "__main__":
    draw_figure(1, "fig1_mix_track.ini")

"""Task: reproduce Figure 2. Compare displacement error across the prediction horizon.

First run `python main_eval_compare_all.py` to generate the 6s, 10s and 20s panels.
"""

from release_tool.picture_combine import draw_figure


if __name__ == "__main__":
    draw_figure(2, "fig2_time_error.ini")

"""Task: reproduce Figure 4. Compare ADE across four trajectory groups and three intervals.

First run `python main_eval_compare_all.py` to generate the 6s, 10s and 20s panels.
"""

from release_tool.picture_combine import draw_figure


if __name__ == "__main__":
    draw_figure(4, "fig4_difficulty_euclidean.ini")

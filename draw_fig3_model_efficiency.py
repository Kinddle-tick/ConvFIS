"""Task: reproduce Figure 3. Compare parameter count with throughput and MSE on MixTrack-10s.

First run `python main_eval_compare_all.py --seconds 10` to generate the 10s panels.
"""

from release_tool.picture_combine import draw_figure


if __name__ == "__main__":
    draw_figure(3, "fig3_params_speed_mse.ini")

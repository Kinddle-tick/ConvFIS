# ConvFIS

Research code for **Interpretable long-term target trajectory forecasting in open space via trainable fuzzy inference learning**.

ConvFIS learns fuzzy rules from 60 observations of longitude, latitude, height and speed to forecast the next 40 states. This repository includes the raw flight database and processed MixTrack datasets, ConvFIS and seven baselines, a common evaluation script and the [main figure scripts](#main-figures).

<!-- Add the journal citation, DOI and BibTeX entry here once the publication details are final. -->

[Setup](#setup) · [Training](#training) · [Model comparison](#model-comparison) · [Pretrained weights](#pretrained-weights) · [Main figures](#main-figures) · [Data and metrics](#data-and-metrics)

## Setup

Clone the repository and run the commands below from its root. We tested on Linux with Python 3.10.13 and PyTorch 2.5.1. For GPU training, install the PyTorch 2.5.1 build for your CUDA environment first.

```bash
git clone https://github.com/Kinddle-tick/ConvFIS.git
cd ConvFIS
python -m pip install -r requirements.txt
```

### Quick start with a local model

Train an LSTM for one epoch. The training log prints the final run directory under `output/runs_log/`.

```bash
python main_train_LSTM.py --epochs 1
```

Replace `<lstm-run>` with the name of that directory. This evaluates 32 windows using only your new checkpoint and the data in the repository.

```bash
python main_eval_compare_all.py --seconds 20 --models LSTM --checkpoint LSTM "output/runs_log/<lstm-run>" --limit 32
```

Open `output/preview/20s/indicator.csv` to inspect the errors. Omit `--limit 32` to evaluate the complete split.

## Training

Run any of the eight scripts directly from an IDE or terminal. Each defaults to MixTrack-20s and seed 1. Training uses CUDA when available and otherwise runs on CPU. The table gives the default settings at 20 s.

| Model | Training command | Batch size | Epoch limit |
| --- | --- | ---: | ---: |
| ConvFIS | `python main_train_ConvFIS.py` | 4,096 | 1,000 |
| GPT-2 | `python main_train_GPT2.py` | 512 | 5,000 |
| Transformer | `python main_train_Transformer.py` | 64 | 200 |
| iTransformer | `python main_train_iTransformer.py` | 4,096 | 500 |
| LSTM | `python main_train_LSTM.py` | 200 | 1,000 |
| MoE-LSTM | `python main_train_MoE_LSTM.py` | 4,096 | 500 |
| DLinear | `python main_train_Dlinear.py` | 512 | 5,000 |
| SparseTSF | `python main_train_SparseTSF.py` | 512 | 500 |

Choose another interval with `--seconds 6` or `--seconds 10`. Optional overrides include `--epochs`, `--batch-size`, `--seed` and `--device`. See [default.ini](default.ini) for interval-specific settings. Each script builds its network with `build_model()` and starts training with `trainer.train()`.

Training saves each run under `output/runs_log/<run>/`. To evaluate the best validation model, you only need `config.json` and `state_dict.pt` from `models/best_valid/`. Keep these two files together if you move a checkpoint. Git ignores training logs, model weights and generated figures under `output/`.

### ConvFIS experiments

| Experiment | Training command | Settings |
| --- | --- | --- |
| Model comparison, Figures 1–4 | `python main_train_ConvFIS.py` | 16 rules. Run once per sampling interval. |
| Rule-count ablation, Figure 5 | `python main_train_ConvFIS.py --experiment ablation` | Eight runs with 1, 2, 4, 8, 16, 32, 64 and 128 rules at 20 s. |
| Rule analysis, Figures 6–8 | `python main_train_ConvFIS.py --experiment rules` | 64 rules at 20 s. Saves snapshots at initialization and epochs 64 and 500. |

To train a single ablation model, append `--rules 16` to the ablation command. The [ablation batch sizes](model/training.py) range from 4,096 to 131,072. Set a smaller `--batch-size` if needed. For Figure 7, repeat the rule analysis with different seeds and pass the resulting runs to the plotting script.

## Model comparison

[The comparison script](main_eval_compare_all.py) evaluates each model on the same observation windows. It calls `model.eval()` and uses `torch.inference_mode()`. Evaluation defaults to CPU with batches of 64. Use `--device cuda` or `--batch-size` to change these settings.

### Compare local training runs

Specify the sampling interval and one `--checkpoint MODEL DIR` per local model. Use either the run directory, which selects `models/best_valid`, or a specific checkpoint directory. The model names match the training table.

```bash
python main_eval_compare_all.py --seconds 20 --models LSTM ConvFIS --checkpoint LSTM "output/runs_log/<lstm-run>" --checkpoint ConvFIS "output/runs_log/<convfis-run>" --output-dir output/my_comparison
```

This command writes the 20 s results to `output/my_comparison/20s/`. To include multiple intervals in one figure, repeat the comparison at 6 and 10 s with the corresponding runs and the same output directory.

### Compare the pretrained models

Models without a local `--checkpoint` use the [pretrained weights](#pretrained-weights). The first command below checks two models on a small subset. The second evaluates all eight models at all three intervals.

```bash
python main_eval_compare_all.py --seconds 20 --models LSTM ConvFIS --limit 32
python main_eval_compare_all.py
```

Full pretrained comparisons write to `output/panels/<interval>s/`. Local comparisons default to `output/local/<interval>s/`. Limited runs and pretrained subsets go to `output/preview/<interval>s/`. Pass `--output-dir` to set a different parent directory.

- `indicator.csv` contains the overall and group-specific errors, parameter counts, latency and throughput.
- `euclidean_by_step.csv` gives the mean position error at each of the 40 forecast steps.
- The SVG panels are inputs to the [Figure 1–4 scripts](#main-figures).

## Pretrained weights

The repository includes the MixTrack trajectory data for training and evaluating your own models. To reproduce the paper's results with the 40 pretrained checkpoints, download [parameters_v1.0.zip from the v1.0.0 release](https://github.com/Kinddle-tick/ConvFIS/releases/download/v1.0.0/parameters_v1.0.zip).

Save the ZIP in the repository root, alongside `requirements.txt`, and run the following command there. After extraction, the 20 s LSTM checkpoint should be at `pretrained/benchmark/20s/LSTM.pt`.

```bash
python -m zipfile -e parameters_v1.0.zip .
```

After installing the project dependencies, you can verify all 40 file hashes and run one forecast per checkpoint on CPU with the command below. Each checkpoint's model configuration, training run, epoch and SHA-256 digest are listed in the [manifest](pretrained/manifest.json).

```bash
python -m release_tool.reproduction.verify
```

| Directory under `pretrained/` | Contents |
| --- | --- |
| `benchmark/{6s,10s,20s}/` | Eight models per interval for Figures 1–4 |
| `ablation/` | Eight rule counts for Figure 5 |
| `rules/` | Five independent 64-rule models for Figures 6–7 |
| `antecedents/` | Three snapshots of one 64-rule model for Figure 8 |

## Main figures

Run the plotting scripts separately from the repository root. They write editable SVG files to `output/figures/`. Use `--output-dir` to keep figures from different runs separate.

The authors adjusted the fonts in the paper's figures using **Adobe Illustrator**. The SVG files generated by these scripts may differ slightly in typography and layout.

### Figures 1–4

> [!IMPORTANT]
> **Run `python main_eval_compare_all.py` before drawing Figures 1–4.** Wait for the comparison to finish. The drawing scripts assemble the SVG panels it saves in `output/panels/`. You can reuse these panels for all four figures.
>
> **Figure 3 alone** only requires `python main_eval_compare_all.py --seconds 10`. Figures 1, 2 and 4 require all three intervals (6, 10 and 20 s).

After the comparison, run the commands below from the repository root.

| Figure | Command | Required folders and panels |
| --- | --- | --- |
| 1 · Overall error | `python draw_fig1_ade_mape.py` | `6s/`, `10s/`, `20s/` · ADE and MAPE |
| 2 · Forecast horizon | `python draw_fig2_error_by_horizon.py` | `6s/`, `10s/`, `20s/` · error at each forecast step |
| 3 · Model efficiency | `python draw_fig3_model_efficiency.py` | `10s/` · parameter count versus throughput and MSE |
| 4 · Trajectory difficulty | `python draw_fig4_ade_by_difficulty.py` | `6s/`, `10s/`, `20s/` · ADE for each of four difficulty groups |

For [local training runs](#compare-local-training-runs), evaluate each required interval separately using the same `--output-dir`. Pass that directory to the drawing script with `--panels`. For example, if the comparison used `--output-dir output/my_comparison`, run `python draw_fig1_ade_mape.py --panels output/my_comparison`.

The [layout files](configs/) select the panels and their order. Edit the paths under `[panels]` to assemble a different selection. Paths are relative to `--panels`. Within a row, separate panel filenames with `|`. Keep the row and column titles aligned with the grid. The [assembly function](release_tool/picture_combine/svg_grid.py) uses only the Python standard library.

For a quick layout check, run `python main_eval_compare_all.py --limit 32`, then pass `--panels output/preview` to the drawing script. A small sample can leave some difficulty groups empty. Run the full split for quantitative comparisons.

### Figures 5–8

Figures 5–8 read 20 s ConvFIS checkpoints directly and skip the model comparison. With the [pretrained weights](#pretrained-weights) in place, run the commands in the middle column. For your own checkpoints, first run `python main_train_ConvFIS.py --experiment ablation` for Figure 5 or `python main_train_ConvFIS.py --experiment rules` for Figures 6–8. Then add the arguments in the last column using your training directories.

| Figure | Command | Local inputs |
| --- | --- | --- |
| 5 · Rule count | `python draw_fig5_rule_ablation.py` | `--checkpoints <run-1> <run-2> ...` selects one ablation run per rule count. |
| 6 · Rule firing | `python draw_fig6_rule_firing.py` | `--run <run>` selects one 64-rule model for all four panels. |
| 7 · Consequent dynamics | `python draw_fig7_consequent_dynamics.py` | `--runs <run-a> <run-b> ...` pools the learned consequents. The paper uses five independent runs, giving 320 consequents. |
| 8 · Rule assignments | `python draw_fig8_rule_assignments.py` | `--run <run>` selects one complete 64-rule run with all three snapshots. |

For example, after [training the ablation and rule models](#convfis-experiments), use the following commands with your run names.

```bash
python draw_fig5_rule_ablation.py --checkpoints "output/runs_log/<ablation-8>" "output/runs_log/<ablation-16>"
python draw_fig6_rule_firing.py --run "output/runs_log/<rules-a>"
python draw_fig7_consequent_dynamics.py --runs "output/runs_log/<rules-a>" "output/runs_log/<rules-b>"
python draw_fig8_rule_assignments.py --run "output/runs_log/<rules-a>"
```

Figures 5–7 use `models/best_valid/` by default and also accept a specific checkpoint directory. Figure 8 reads `models/init_train/`, `models/cp_train64/` and `models/cp_train500/` from the same run. It samples every tenth evaluation window and displays up to 1,000 windows per dominant rule.

Each of these scripts exports the plotted values as CSV alongside the SVG. Figures 5, 6 and 8 support `--limit` for a preview under `output/preview/`. Use `--device cuda` for GPU inference.

If a Windows Conda environment reports an OpenMP runtime conflict while drawing Figure 6, run `$env:MKL_THREADING_LAYER = "SEQUENTIAL"` in PowerShell before starting the script.

### Figures 9 and 10

Run `python draw_fig9_trajectory_windows.py` to illustrate the processed tracks, standardization and the 60-observation / 40-step split. Figure 9 uses the 6 s and 20 s datasets directly. Set `--window-start` to choose the middle example on the first 20 s track.

Figure 10 is a manually drawn architecture diagram. The [ConvFIS implementation](main_train_ConvFIS.py) defines the corresponding forward pass.

## Data and metrics

Training and evaluation read the processed CSVs directly. To reproduce preprocessing from the [raw flight database](source/quin33.sqlite), run the following optional command from the repository root.

```bash
python main_data_flight.py
```

The [preprocessing script](main_data_flight.py) writes `all_track.csv` and `info.json` under `output/data_group/quin33_{6,10,20}s/`. To rebuild only the 20 s dataset, run `python main_data_flight.py --seconds 20`.

For each flight, the script keeps the first observation at each timestamp, masks height outside [0, 500] and speed outside [75, 600], and applies second-order polynomial interpolation on a one-second grid. It then samples the requested interval, clips height and speed to the same bounds, retains tracks with more than 120 observations and shuffles whole tracks with seed 42 before assigning sample IDs.

Each [MixTrack dataset](source/data_group/) contains `all_track.csv` and `info.json`. The original protocol standardizes the four state variables across all tracks. It uses the first 70% of tracks for training and the remaining 30% for both validation and evaluation. Windows advance by one step within each track.

| Interval | Evaluation windows | Straight | Easy turn | Medium turn | Hard turn |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6 s | 202,799 | 79,012 | 71,404 | 33,175 | 19,208 |
| 10 s | 113,964 | 28,989 | 45,275 | 26,519 | 13,181 |
| 20 s | 47,979 | 3,876 | 17,366 | 21,028 | 5,709 |

[Difficulty groups](release_tool/reproduction/data.py) use an alpha-beta filter and scores normalized over each evaluation split. [Position metrics](release_tool/reproduction/metrics.py) use longitude and latitude after inverse standardization. Average displacement error (ADE) is the mean Euclidean distance in degrees. Mean absolute percentage error (MAPE) is reported in percent. For RMSE, we take the square root of the mean squared error across windows, then average over steps and coordinates.

## Acknowledgements

The time-series baselines build on [Time-Series-Library](https://github.com/thuml/Time-Series-Library) and [SparseTSF](https://github.com/lss-1138/SparseTSF).

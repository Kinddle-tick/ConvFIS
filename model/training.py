"""Shared CLI, dataset selection and checkpoint metadata for the training scripts."""

import argparse
from pathlib import Path

import torch


# Figure 5 used smaller batches as the number of rules grew.
ABLATION_BATCHES = {
    1: 131072, 2: 131072, 4: 131072, 8: 65536,
    16: 32768, 32: 16384, 64: 8192, 128: 4096,
}


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def parse_training_args(*, convfis=False):
    parser = argparse.ArgumentParser(description="Train a trajectory forecasting model.")
    parser.add_argument("--seconds", type=int, choices=(6, 10, 20), help="Trajectory sampling interval")
    parser.add_argument("--epochs", type=positive_int, help="Override the experiment's epoch limit")
    parser.add_argument("--batch-size", type=positive_int, help="Override the training batch size")
    parser.add_argument("--seed", type=int, help="Random seed for initialization and training")
    parser.add_argument("--device", help="PyTorch device, e.g. cpu or cuda:0")
    if convfis:
        parser.add_argument(
            "--experiment", choices=("comparison", "ablation", "rules"), default="comparison",
            help="Figures 1–4 (comparison), Figure 5 (ablation), or Figures 6–8 (rules)",
        )
        parser.add_argument("--rules", type=positive_int, help="Train just one rule count")
        parser.add_argument("--norm-dim", type=int, default=4, help="Local branch width (0 disables it)")
    options = parser.parse_args()
    if convfis:
        if options.norm_dim < 0:
            parser.error("--norm-dim cannot be negative")
        if options.experiment == "ablation" and options.rules not in (None, *ABLATION_BATCHES):
            parser.error("--experiment ablation expects a power of two from 1 to 128")
    return options


def training_config(section, options, *, rule_count=None):
    """Resolve run-specific values before ConfigManager seeds and builds the trainer arguments."""
    from config import load_config
    from support_config_parser import ConfigManager

    load_config()
    dataset = f"dataset_quin33_{options.seconds}s" if options.seconds is not None else None
    cfg = ConfigManager(str(Path(__file__).resolve().parents[1] / "default.ini"), dataset_section_name=dataset)
    cfg.section_general["default_dataset_section"] = cfg.default_dataset_section_name
    if options.seed is not None:
        cfg.section_general["seed"] = str(options.seed)
    cfg.args.seed = cfg.section_general.getint("seed")
    settings = cfg.config_engine[section]
    seconds = cfg.section_dataset.getint("x_unit_s")
    for name in ("batch_size", "epoch_limit", "valid_interval", "init_learning_rate"):
        suffix = f"{name}_{seconds}s"
        if suffix in settings:
            settings[name] = settings[suffix]

    if rule_count is not None:
        settings["rule_num"] = str(rule_count)
    if section == "model_ConvFis" and options.experiment != "comparison":
        cfg.save_dir_prefix = (
            f"ConvFis_quin33_{seconds}s_{options.experiment}_{rule_count}rules_seed{cfg.args.seed}"
        )
        settings["epoch_limit"] = "500"
        settings["batch_size"] = str(
            ABLATION_BATCHES[rule_count] if options.experiment == "ablation" else 16384
        )

    if options.epochs is not None:
        settings["epoch_limit"] = str(options.epochs)
        # Even a shortened run needs a validation checkpoint.
        settings["valid_interval"] = str(min(options.epochs, settings.getint("valid_interval")))
    if options.batch_size is not None:
        settings["batch_size"] = str(options.batch_size)
    cfg.parser(section)
    if options.device is not None:
        cfg.train_args.model_device = torch.device(options.device)
    return cfg


def create_trainer(model, cfg, model_config, *, warmup_steps=None):
    """Keep the historical Adam default or use AdamW with cosine hard restarts."""
    from frame.trainer import Trainer

    optimizers = (None, None)
    if warmup_steps is not None:
        from transformers import get_cosine_with_hard_restarts_schedule_with_warmup

        args = cfg.train_args
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=0.1, betas=(0.9, 0.95)
        )
        scheduler = get_cosine_with_hard_restarts_schedule_with_warmup(
            optimizer=optimizer, num_warmup_steps=warmup_steps, num_cycles=10,
            num_training_steps=args.epoch_limit * len(cfg.train_dataset) // args.batch_size,
        )
        optimizers = (optimizer, scheduler)

    trainer = Trainer(
        model, cfg.train_args, train_dataset=cfg.train_dataset, eval_dataset=cfg.valid_dataset,
        optimizers=optimizers,
    )
    trainer.set_model_config(model_config, interval_s=cfg.getint("x_unit_s"))
    cfg.config_summary(trainer.reporter, model_config._asdict())
    return trainer

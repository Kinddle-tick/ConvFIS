"""Task: train ConvFIS for the model comparison, rule ablation or rule analysis."""

from typing import NamedTuple

import torch

from model.fuzzy_inference import Layers


class ModelConfig(NamedTuple):
    state_dim_in: int = 4
    state_dim_out: int = 4
    time_dim_in: int = 60
    time_dim_out: int = 40
    rule_num: int = 16
    raw_branch_out_dim: int = 9
    pattern_num: int = 8
    dff_tnorm_min: bool = False
    time_horizon: int = 15
    norm_branch_in_dim: int = 2
    norm_branch_out_dim: int = 4


class ConvFis(torch.nn.Module):
    """Forecast state changes from raw and locally normalized trajectories."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm_branch_in_dim = config.norm_branch_in_dim
        self.norm_batch = config.norm_branch_out_dim > 0
        self.time_fuzzifier = Layers.TimeFuzzifierLayer(
            config.rule_num, config.state_dim_in, config.raw_branch_out_dim
        )
        if self.norm_batch:
            self.norm_fuzzifier = Layers.TimeFuzzifierLayer(
                config.rule_num, config.norm_branch_in_dim, config.norm_branch_out_dim
            )
        self.time_inference = Layers.TimeGaussianInferenceLayer(
            config.raw_branch_out_dim + config.norm_branch_out_dim,
            config.time_dim_in, config.pattern_num, config.rule_num, config.time_horizon, 5,
        )
        self.defuzzifier = Layers.SingletonHeightDefuzzifierLayer(
            config.rule_num, [config.time_dim_out, config.state_dim_out], config.dff_tnorm_min
        )
        self.loss_model = torch.nn.MSELoss(reduction="none")

    def loss(self, pred, target):
        errors = self.loss_model(pred, target)
        return (errors[..., :2].sum(-1) + (errors[..., 2:4] * 1e-5).sum(-1)).sum(-1)

    def forward(self, samples, labels=None, *args, **kwargs):
        raw, _ = self.time_fuzzifier(samples)
        inputs = raw
        if self.norm_batch:
            position = samples[..., :self.norm_branch_in_dim]
            centered = position - position.mean(dim=-2, keepdim=True)
            normalized = centered / position.std(dim=-2, keepdim=True)
            local, _ = self.norm_fuzzifier(normalized)
            inputs = torch.cat((raw, local), dim=-1)

        membership = self.time_inference(inputs)
        output = self.defuzzifier(raw, membership) + samples[..., -1:, :]
        result = {"output": output}
        if labels is not None:
            result["loss"] = self.loss(output, labels)
        if kwargs.get("mode") == "test":
            result["membership_degree"] = membership
            result["phi"] = self.defuzzifier.calculate_phi(membership)
        return result


def default_config() -> dict:
    return ModelConfig()._asdict()


def build_model(config: dict) -> torch.nn.Module:
    settings = dict(config)
    for branch in ("raw", "norm"):
        old = f"{branch}_branch_hidden_dim"
        if old in settings:
            settings[f"{branch}_branch_out_dim"] = settings.pop(old)
    return ConvFis(ModelConfig(**settings))


if __name__ == "__main__":
    from model.training import ABLATION_BATCHES, create_trainer, parse_training_args, training_config

    options = parse_training_args(convfis=True)
    if options.rules is not None:
        counts = [options.rules]
    elif options.experiment == "ablation":
        counts = list(ABLATION_BATCHES)
    elif options.experiment == "rules":
        counts = [64]
    else:
        counts = [None]  # Use the comparison setting in default.ini.

    for rule_count in counts:
        cfg = training_config("model_ConvFis", options, rule_count=rule_count)
        if options.experiment == "rules" or cfg.getint("rule_num") == 64:
            cfg.train_args.set_custom_save(init=True, middle=[64, 500], best=True, end=True)
        model_config = ModelConfig(
            state_dim_in=cfg.getint("state_dim"),
            state_dim_out=cfg.getint("state_dim_out"),
            time_dim_in=cfg.getint("seq_len"),
            time_dim_out=cfg.getint("pred_len"),
            rule_num=cfg.getint("rule_num"),
            norm_branch_out_dim=options.norm_dim,
        )
        model = build_model(model_config._asdict())
        trainer = create_trainer(model, cfg, model_config)
        trainer.train()

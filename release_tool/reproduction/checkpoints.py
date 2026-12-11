"""Load local training runs or the separately supplied pretrained weights."""

import hashlib
from importlib import import_module
import json
from pathlib import Path

import torch

from .. import PROJECT_ROOT


ROOT = PROJECT_ROOT / "pretrained"
TRAINING_MODULES = {
    "GPT-2": "main_train_GPT2",
    "Transformer": "main_train_Transformer",
    "iTransformer": "main_train_iTransformer",
    "LSTM": "main_train_LSTM",
    "MoE-LSTM": "main_train_MoE_LSTM",
    "DLinear": "main_train_Dlinear",
    "SparseTSF": "main_train_SparseTSF",
    "ConvFIS": "main_train_ConvFIS",
}


def load_training_checkpoint(name: str, directory, interval_s: int, device="cpu") -> torch.nn.Module:
    """Use the best validation model of a run, or a specific checkpoint directory."""
    folder = Path(directory)
    if (folder / "models").is_dir():
        folder = folder / "models" / "best_valid"
    config_path = folder / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            f"Missing {config_path}. Pass a training run containing models/best_valid "
            "or a checkpoint directory with config.json and state_dict.pt."
        )
    record = json.loads(config_path.read_text(encoding="utf-8"))
    if record.get("interval_s", interval_s) != interval_s:
        raise ValueError(f"{folder} was trained at {record['interval_s']} s, requested {interval_s} s")
    module = import_module(TRAINING_MODULES[name])
    model = module.build_model(record["model_config"])
    state = torch.load(folder / record["state_dict"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_model(key: str, device="cpu") -> torch.nn.Module:
    """Use the same constructors as training, with strict tensor-name and shape checks."""
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    record = manifest["checkpoints"][key]
    model_name = record["model"]
    config = manifest["model_configs"][record["config"]]
    path = ROOT / f"{key}.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Supply the pretrained weights under pretrained/ "
            "or select a local training run as described in the README."
        )
    module = import_module(TRAINING_MODULES[model_name])
    model = module.build_model(config)
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != record["sha256"]:
            raise ValueError(f"Checkpoint hash mismatch: {path}")
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    if model_name == "Transformer":
        # The archived sine/cosine tables equal the ones computed by the constructor.
        for branch in ("enc_embedding", "dec_embedding"):
            name = f"tfmodel.{branch}.position_embedding.pe"
            state[name] = model.get_buffer(name)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_rule_model(key, device, checkpoint=None):
    """Figures 6–8 use the 64-rule ConvFIS trained on MixTrack-20s."""
    if checkpoint is None:
        return load_model(key, device)
    model = load_training_checkpoint("ConvFIS", checkpoint, 20, device)
    if model.defuzzifier.rule_num != 64:
        raise ValueError(f"{checkpoint} needs 64 rules. Train with --experiment rules.")
    return model

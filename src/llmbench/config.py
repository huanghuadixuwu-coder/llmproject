from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


REQUIRED_FIELDS = {
    "experiment_name",
    "base_model",
    "dataset_mix",
    "finetune_method",
    "prune_method",
    "prune_ratio",
    "recovery_steps",
    "quant_method",
    "max_gpu_mem_gb",
    "remote_output_dir",
    "eval_suite",
}


@dataclass
class ExperimentConfig:
    raw: dict[str, Any]
    path: Path

    @property
    def experiment_name(self) -> str:
        return str(self.raw["experiment_name"])

    @property
    def finetune_method(self) -> str:
        return str(self.raw["finetune_method"])

    @property
    def prune_method(self) -> str:
        return str(self.raw["prune_method"])

    @property
    def quant_method(self) -> str:
        return str(self.raw["quant_method"])

    @property
    def prune_ratio(self) -> float:
        return float(self.raw["prune_ratio"])

    @property
    def recovery_steps(self) -> int:
        return int(self.raw["recovery_steps"])

    @property
    def max_gpu_mem_gb(self) -> int:
        return int(self.raw["max_gpu_mem_gb"])

    @property
    def commands(self) -> dict[str, str]:
        return dict(self.raw.get("commands", {}))

    @property
    def remote(self) -> dict[str, Any]:
        return dict(self.raw.get("remote", {}))

    @property
    def dataset_profile(self) -> dict[str, Any]:
        return dict(self.raw.get("dataset_profile", self.raw.get("dataset_mix", {})))

    @property
    def runtime_profile(self) -> str:
        return str(self.raw.get("runtime_profile", "main"))


def load_experiment_config(path: Path) -> ExperimentConfig:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    raw_keys = set(raw.keys())
    required = set(REQUIRED_FIELDS)
    if "dataset_mix" not in raw_keys and "dataset_profile" in raw_keys:
        required.discard("dataset_mix")
    missing = sorted(required - raw_keys)
    if missing:
        raise ValueError(f"Missing required config fields: {', '.join(missing)}")

    return ExperimentConfig(raw=raw, path=path)

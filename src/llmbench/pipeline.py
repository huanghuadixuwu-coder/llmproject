from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from llmbench.config import ExperimentConfig, load_experiment_config
from llmbench.reporting import build_experiment_markdown


DEFAULT_STAGE_ORDER = [
    "baseline",
    "finetune",
    "prune",
    "recovery",
    "quantize",
    "evaluate",
]


@dataclass
class StageResult:
    name: str
    status: str
    started_at: str
    ended_at: str
    duration_seconds: float
    command: str | None = None
    note: str | None = None


class ExperimentRunner:
    def __init__(
        self,
        config_path: Path,
        artifact_root: Path,
        simulate: bool = False,
        resume_from: Path | None = None,
    ) -> None:
        self.config: ExperimentConfig = load_experiment_config(config_path)
        self.artifact_root = artifact_root
        self.simulate = simulate
        self.resume_from = resume_from

    def run(self) -> Path:
        artifact_dir = self._prepare_artifact_dir()
        stage_log: list[dict[str, Any]] = []
        stage_metrics_dir = artifact_dir / "stage_metrics"
        stage_metrics_dir.mkdir(parents=True, exist_ok=True)

        self._snapshot_config(artifact_dir)

        for stage in DEFAULT_STAGE_ORDER:
            result = self._run_stage(stage, artifact_dir)
            stage_log.append(result.__dict__)

        metrics = self._build_metrics(artifact_dir, stage_log)
        self._write_json(artifact_dir / "stage_log.json", stage_log)
        self._write_json(artifact_dir / "metrics.json", metrics)

        report = build_experiment_markdown(
            experiment_id=artifact_dir.name,
            config=self.config.raw,
            metrics=metrics,
            stage_log=stage_log,
            simulate=self.simulate,
        )
        (artifact_dir / "report.md").write_text(report, encoding="utf-8")

        print(f"Experiment artifacts written to: {artifact_dir}")
        return artifact_dir

    def _prepare_artifact_dir(self) -> Path:
        self.artifact_root.mkdir(parents=True, exist_ok=True)
        if self.resume_from:
            artifact_dir = self.resume_from
            artifact_dir.mkdir(parents=True, exist_ok=True)
            return artifact_dir

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        artifact_dir = self.artifact_root / f"{self.config.experiment_name}_{timestamp}"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        return artifact_dir

    def _snapshot_config(self, artifact_dir: Path) -> None:
        snapshot_path = artifact_dir / "config.snapshot.yaml"
        snapshot_path.write_text(
            yaml.safe_dump(self.config.raw, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    def _run_stage(self, stage: str, artifact_dir: Path) -> StageResult:
        started = datetime.now()
        started_perf = time.perf_counter()
        command = self.config.commands.get(stage)
        stage_metrics_path = artifact_dir / "stage_metrics" / f"{stage}.json"

        if stage == "baseline":
            status = "completed"
            note = "Baseline stage registered for later comparison."
        elif stage == "recovery" and self.config.recovery_steps <= 0:
            status = "skipped"
            note = "Recovery stage skipped because recovery_steps <= 0."
        elif self.simulate or not command:
            status = "simulated"
            note = self._simulate_note(stage, command)
        else:
            self._run_command(command, stage, artifact_dir, stage_metrics_path)
            status = "completed"
            note = "External command completed successfully."

        ended = datetime.now()
        duration = time.perf_counter() - started_perf
        if not stage_metrics_path.exists():
            payload = {
                "stage": stage,
                "status": status,
                "duration_sec": round(duration, 3),
                "note": note,
            }
            self._write_json(stage_metrics_path, payload)

        return StageResult(
            name=stage,
            status=status,
            started_at=started.isoformat(timespec="seconds"),
            ended_at=ended.isoformat(timespec="seconds"),
            duration_seconds=round(duration, 3),
            command=command,
            note=note,
        )

    def _simulate_note(self, stage: str, command: str | None) -> str:
        if command:
            return f"Simulated execution. Replace with real remote command when environment is ready: {command}"
        return f"Simulated {stage} stage because no external command is configured yet."

    def _run_command(
        self,
        command: str,
        stage: str,
        artifact_dir: Path,
        stage_metrics_path: Path,
    ) -> None:
        env = os.environ.copy()
        env["LLMBENCH_ARTIFACT_DIR"] = str(artifact_dir)
        env["LLMBENCH_STAGE"] = stage
        env["LLMBENCH_STAGE_METRICS_PATH"] = str(stage_metrics_path)
        env["LLMBENCH_CONFIG_PATH"] = str(self.config.path)
        env["LLMBENCH_BASE_MODEL"] = str(self.config.raw.get("base_model", ""))
        env["LLMBENCH_FINETUNE_METHOD"] = self.config.finetune_method
        env["LLMBENCH_PRUNE_METHOD"] = self.config.prune_method
        env["LLMBENCH_PRUNE_RATIO"] = str(self.config.prune_ratio)
        env["LLMBENCH_QUANT_METHOD"] = self.config.quant_method
        env["LLMBENCH_RECOVERY_STEPS"] = str(self.config.recovery_steps)
        expanded = os.path.expandvars(command)
        subprocess.run(shlex.split(expanded), check=True, env=env)

    def _build_metrics(self, artifact_dir: Path, stage_log: list[dict[str, Any]]) -> dict[str, Any]:
        stage_metrics = self._load_stage_metrics(artifact_dir)
        stage_seconds = {
            item["name"]: item["duration_seconds"]
            for item in stage_log
            if item["status"] not in {"skipped"}
        }

        ft_quality = dict(stage_metrics.get("finetune", {}).get("quality", {}))
        eval_quality = dict(stage_metrics.get("evaluate", {}).get("quality", {}))
        final_quality = {
            "bertscore": eval_quality.get("bertscore", ft_quality.get("bertscore")),
            "rouge_l": eval_quality.get("rouge_l", ft_quality.get("rouge_l")),
            "eval_loss": eval_quality.get("eval_loss", ft_quality.get("eval_loss")),
            "perplexity": eval_quality.get("perplexity", ft_quality.get("perplexity")),
            "quality_retention_ratio": eval_quality.get("quality_retention_ratio"),
        }
        if final_quality["quality_retention_ratio"] is None:
            ft_bert = ft_quality.get("bertscore")
            fin_bert = final_quality.get("bertscore")
            if isinstance(ft_bert, (int, float)) and ft_bert > 0 and isinstance(fin_bert, (int, float)):
                final_quality["quality_retention_ratio"] = round(float(fin_bert) / float(ft_bert), 4)

        efficiency = {
            "train_runtime_sec": stage_metrics.get("finetune", {}).get(
                "efficiency", {}
            ).get("train_runtime_sec"),
            "tokens_per_sec": stage_metrics.get("finetune", {}).get("efficiency", {}).get("tokens_per_sec"),
            "peak_gpu_mem_gb": stage_metrics.get("finetune", {}).get("efficiency", {}).get("peak_gpu_mem_gb"),
        }
        if efficiency["train_runtime_sec"] is None:
            efficiency["train_runtime_sec"] = round(
                sum(stage_seconds.get(s, 0.0) for s in ["finetune", "prune", "recovery"]),
                3,
            )

        deployment = {}
        deployment.update(stage_metrics.get("quantize", {}).get("deployment", {}))
        deployment.update(stage_metrics.get("evaluate", {}).get("deployment", {}))
        deployment = {
            "first_token_latency_ms": deployment.get("first_token_latency_ms"),
            "gen_tokens_per_sec": deployment.get("gen_tokens_per_sec"),
            "model_size_gb": deployment.get("model_size_gb"),
            "inference_gpu_mem_gb": deployment.get("inference_gpu_mem_gb"),
        }

        compression = {
            "prune_ratio_actual": stage_metrics.get("prune", {}).get("compression", {}).get("prune_ratio_actual"),
            "param_reduction_ratio": stage_metrics.get("prune", {}).get("compression", {}).get("param_reduction_ratio"),
        }
        if compression["prune_ratio_actual"] is None:
            compression["prune_ratio_actual"] = self.config.prune_ratio

        metrics = {
            "experiment_name": self.config.experiment_name,
            "base_model": self.config.raw["base_model"],
            "finetune_method": self.config.finetune_method,
            "prune_method": self.config.prune_method,
            "quant_method": self.config.quant_method,
            "max_gpu_mem_gb": self.config.max_gpu_mem_gb,
            "prune_ratio": self.config.prune_ratio,
            "recovery_steps": self.config.recovery_steps,
            "simulate": self.simulate,
            "stage_durations_seconds": stage_seconds,
            "quality": final_quality,
            "efficiency": efficiency,
            "deployment": deployment,
            "compression": compression,
            "remote": self.config.remote,
            "runtime_profile": self.config.runtime_profile,
            "stage_metrics": stage_metrics,
        }
        return metrics

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    @staticmethod
    def _load_stage_metrics(artifact_dir: Path) -> dict[str, Any]:
        metrics_dir = artifact_dir / "stage_metrics"
        merged: dict[str, Any] = {}
        if not metrics_dir.exists():
            return merged
        for path in sorted(metrics_dir.glob("*.json")):
            merged[path.stem] = json.loads(path.read_text(encoding="utf-8"))
        return merged

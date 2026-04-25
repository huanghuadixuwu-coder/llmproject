from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llmbench.pipeline import ExperimentRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the 1.5B benchmark matrix.")
    parser.add_argument("--artifact-root", default="artifacts")
    parser.add_argument(
        "--runtime-profile",
        choices=["tiny", "main"],
        default="tiny",
    )
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Limit the number of matrix jobs for quick testing.")
    return parser


def _profile(runtime_profile: str) -> dict[str, Any]:
    if runtime_profile == "main":
        return {
            "train_split": "train[:1200]",
            "eval_split": "train[1200:1260]",
            "finetune_steps": 120,
            "recovery_steps": 90,
            "batch_size": 1,
            "grad_accum": 4,
            "max_length": 512,
        }
    return {
        "train_split": "train[:300]",
        "eval_split": "train[300:340]",
        "finetune_steps": 30,
        "recovery_steps": 20,
        "batch_size": 1,
        "grad_accum": 2,
        "max_length": 512,
    }


def _build_config(
    model_name: str,
    runtime_profile: str,
    finetune_method: str,
    prune_method: str,
    quant_method: str,
    profile: dict[str, Any],
) -> dict[str, Any]:
    prune_ratio_map = {
        "oneshot": 0.10,
        "oneshot_recovery": 0.15,
        "iterative_recovery": 0.20,
    }
    recovery_steps = 0 if prune_method == "oneshot" else profile["recovery_steps"]
    name = f"qwen25_15b_{finetune_method}_{prune_method}_{quant_method}_{runtime_profile}"

    finetune_cmd = (
        "python scripts/finetune_peft.py "
        f"--model-name {model_name} "
        "--dataset-name yahma/alpaca-cleaned "
        f"--dataset-split \"{profile['train_split']}\" "
        "--output-dir $LLMBENCH_ARTIFACT_DIR/finetune_adapter "
        f"--train-mode {finetune_method} "
        f"--max-steps {profile['finetune_steps']} "
        f"--batch-size {profile['batch_size']} "
        f"--grad-accum {profile['grad_accum']} "
        f"--max-length {profile['max_length']}"
    )
    prune_cmd = (
        "python scripts/prune_adapter.py "
        "--input-adapter-dir $LLMBENCH_ARTIFACT_DIR/finetune_adapter "
        "--output-adapter-dir $LLMBENCH_ARTIFACT_DIR/prune_adapter "
        f"--strategy {prune_method} "
        f"--ratio {prune_ratio_map[prune_method]} "
        "--iterations 2"
    )
    recovery_cmd = (
        "python scripts/finetune_peft.py "
        f"--model-name {model_name} "
        "--dataset-name yahma/alpaca-cleaned "
        f"--dataset-split \"{profile['train_split']}\" "
        "--output-dir $LLMBENCH_ARTIFACT_DIR/recovery_adapter "
        "--adapter-path $LLMBENCH_ARTIFACT_DIR/prune_adapter "
        f"--train-mode {finetune_method} "
        f"--max-steps {recovery_steps} "
        f"--batch-size {profile['batch_size']} "
        f"--grad-accum {profile['grad_accum']} "
        f"--max-length {profile['max_length']} "
        "--eval-samples 12"
    )
    quant_cmd = (
        "python scripts/quantize_adapter.py "
        "--input-adapter-dir $LLMBENCH_ARTIFACT_DIR/recovery_adapter "
        "--fallback-adapter-dir $LLMBENCH_ARTIFACT_DIR/prune_adapter "
        "--output-dir $LLMBENCH_ARTIFACT_DIR/quantized "
        f"--method {quant_method} "
        "--bits 4"
    )
    eval_cmd = (
        "python scripts/evaluate_generation.py "
        f"--model-name {model_name} "
        "--adapter-dir $LLMBENCH_ARTIFACT_DIR/recovery_adapter "
        "--fallback-adapter-dir $LLMBENCH_ARTIFACT_DIR/prune_adapter "
        "--dataset-name yahma/alpaca-cleaned "
        f"--dataset-split \"{profile['eval_split']}\" "
        "--max-samples 24 "
        f"--max-length {profile['max_length']} "
        "--max-new-tokens 96"
    )

    return {
        "experiment_name": name,
        "base_model": model_name,
        "dataset_mix": {"name": "yahma/alpaca-cleaned", "profile": runtime_profile},
        "dataset_profile": {
            "dataset_name": "yahma/alpaca-cleaned",
            "train_split": profile["train_split"],
            "eval_split": profile["eval_split"],
        },
        "runtime_profile": runtime_profile,
        "finetune_method": finetune_method,
        "prune_method": prune_method,
        "prune_ratio": prune_ratio_map[prune_method],
        "recovery_steps": recovery_steps,
        "quant_method": quant_method,
        "max_gpu_mem_gb": 16,
        "remote_output_dir": "/content/artifacts",
        "eval_suite": ["bertscore", "rouge_l", "eval_loss", "perplexity"],
        "remote": {"host": "colab-free", "workspace_dir": "/content", "python_cmd": "python3"},
        "training": {"batch_size": profile["batch_size"], "grad_accum": profile["grad_accum"]},
        "commands": {
            "finetune": finetune_cmd,
            "prune": prune_cmd,
            "recovery": recovery_cmd,
            "quantize": quant_cmd,
            "evaluate": eval_cmd,
        },
        "notes": ["Auto-generated by run_matrix.py"],
    }


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    artifact_root = Path(args.artifact_root)
    profile = _profile(args.runtime_profile)
    generated_dir = artifact_root / "_generated_configs"
    generated_dir.mkdir(parents=True, exist_ok=True)

    finetune_methods = ["lora", "qlora", "dora"]
    prune_methods = ["oneshot", "oneshot_recovery", "iterative_recovery"]
    quant_methods = ["awq", "gguf"]

    runs: list[dict[str, Any]] = []
    count = 0
    for ft in finetune_methods:
        for pr in prune_methods:
            for qt in quant_methods:
                count += 1
                if args.limit and count > args.limit:
                    break
                cfg = _build_config(
                    model_name=args.model_name,
                    runtime_profile=args.runtime_profile,
                    finetune_method=ft,
                    prune_method=pr,
                    quant_method=qt,
                    profile=profile,
                )
                path = generated_dir / f"{cfg['experiment_name']}.yaml"
                path.write_text(
                    yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
                runner = ExperimentRunner(
                    config_path=path,
                    artifact_root=artifact_root,
                    simulate=args.simulate,
                )
                out = runner.run()
                runs.append(
                    {
                        "config": str(path),
                        "artifact_dir": str(out),
                        "finetune_method": ft,
                        "prune_method": pr,
                        "quant_method": qt,
                    }
                )
            if args.limit and count > args.limit:
                break
        if args.limit and count > args.limit:
            break

    summary = {
        "runtime_profile": args.runtime_profile,
        "simulate": args.simulate,
        "runs": runs,
    }
    (artifact_root / "matrix_runs.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Matrix run complete. Runs: {len(runs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


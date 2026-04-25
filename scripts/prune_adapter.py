from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Structured pruning for PEFT adapter weights.")
    parser.add_argument("--input-adapter-dir", required=True)
    parser.add_argument("--output-adapter-dir", required=True)
    parser.add_argument(
        "--strategy",
        choices=["oneshot", "oneshot_recovery", "iterative_recovery"],
        default="oneshot",
    )
    parser.add_argument("--ratio", type=float, default=0.1)
    parser.add_argument("--iterations", type=int, default=2)
    return parser


def _load_adapter_weights(adapter_dir: Path) -> tuple[dict[str, Any], str]:
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.exists():
        from safetensors.torch import load_file

        return load_file(str(st_path)), "safetensors"
    pt_path = adapter_dir / "adapter_model.bin"
    if pt_path.exists():
        import torch

        return torch.load(str(pt_path), map_location="cpu"), "pt"
    raise FileNotFoundError(f"Adapter weights not found in: {adapter_dir}")


def _save_adapter_weights(adapter_dir: Path, tensors: dict[str, Any], fmt: str) -> Path:
    if fmt == "safetensors":
        from safetensors.torch import save_file

        output = adapter_dir / "adapter_model.safetensors"
        save_file(tensors, str(output))
        return output

    import torch

    output = adapter_dir / "adapter_model.bin"
    torch.save(tensors, str(output))
    return output


def _structured_prune_tensor(tensor: Any, ratio: float) -> tuple[Any, int]:
    import torch

    if tensor.ndim != 2:
        return tensor, 0
    rows = tensor.shape[0]
    prune_rows = int(rows * ratio)
    if prune_rows <= 0:
        return tensor, 0
    row_norm = torch.norm(tensor.float(), dim=1)
    prune_idx = torch.argsort(row_norm)[:prune_rows]
    pruned = tensor.clone()
    pruned[prune_idx] = 0
    return pruned, prune_rows * tensor.shape[1]


def _copy_adapter_meta(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for path in src.iterdir():
        if path.name.startswith("adapter_model."):
            continue
        if path.is_file():
            shutil.copy2(path, dst / path.name)


def main() -> int:
    import os

    parser = build_parser()
    args = parser.parse_args()

    started = time.perf_counter()
    input_dir = Path(args.input_adapter_dir)
    output_dir = Path(args.output_adapter_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _copy_adapter_meta(input_dir, output_dir)

    tensors, fmt = _load_adapter_weights(input_dir)

    total_params = 0
    zero_params_before = 0
    zeroed_added = 0

    import torch

    for tensor in tensors.values():
        if hasattr(tensor, "numel"):
            total_params += int(tensor.numel())
            zero_params_before += int((tensor == 0).sum().item())

    per_pass_ratio = args.ratio
    if args.strategy == "iterative_recovery" and args.iterations > 1:
        per_pass_ratio = 1.0 - (1.0 - args.ratio) ** (1.0 / float(args.iterations))

    passes = args.iterations if args.strategy == "iterative_recovery" else 1

    for _ in range(passes):
        updated: dict[str, Any] = {}
        for name, tensor in tensors.items():
            if isinstance(tensor, torch.Tensor) and "lora_" in name:
                pruned, added = _structured_prune_tensor(tensor, per_pass_ratio)
                updated[name] = pruned
                zeroed_added += added
            else:
                updated[name] = tensor
        tensors = updated

    output_weights = _save_adapter_weights(output_dir, tensors, fmt)

    zero_params_after = 0
    for tensor in tensors.values():
        if hasattr(tensor, "numel"):
            zero_params_after += int((tensor == 0).sum().item())

    actual_ratio = (zero_params_after - zero_params_before) / total_params if total_params else 0.0
    runtime = round(time.perf_counter() - started, 3)

    payload = {
        "stage": "prune",
        "status": "completed",
        "strategy": args.strategy,
        "output_adapter_dir": str(output_dir),
        "output_weights": str(output_weights),
        "duration_sec": runtime,
        "compression": {
            "prune_ratio_target": args.ratio,
            "prune_ratio_actual": round(actual_ratio, 4),
            "param_reduction_ratio": round(actual_ratio, 4),
            "total_params": total_params,
            "zeroed_params_added": zeroed_added,
        },
    }
    metrics_path = Path(os.environ.get("LLMBENCH_STAGE_METRICS_PATH", "stage_metrics/prune.json"))
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[prune_adapter] done. output={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

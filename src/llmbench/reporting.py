from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


BALANCED_QUALITY_DROP_THRESHOLD = 0.05
BALANCED_LATENCY_GAIN_THRESHOLD = 0.20


def build_experiment_markdown(
    experiment_id: str,
    config: dict[str, Any],
    metrics: dict[str, Any],
    stage_log: list[dict[str, Any]],
    simulate: bool,
) -> str:
    quality = metrics.get("quality", {})
    efficiency = metrics.get("efficiency", {})
    deployment = metrics.get("deployment", {})
    compression = metrics.get("compression", {})

    lines = [
        f"# Experiment Report: {experiment_id}",
        "",
        "## Summary",
        f"- Base model: `{metrics.get('base_model')}`",
        f"- Fine-tune method: `{metrics.get('finetune_method')}`",
        f"- Prune method: `{metrics.get('prune_method')}` at `{metrics.get('prune_ratio', 0.0):.0%}`",
        f"- Quantization method: `{metrics.get('quant_method')}`",
        f"- Runtime profile: `{metrics.get('runtime_profile', 'main')}`",
        f"- Execution mode: `{'simulate' if simulate else 'real-command'}`",
        "",
        "## Quality Metrics",
        f"- BERTScore: `{_fmt(quality.get('bertscore'))}`",
        f"- ROUGE-L: `{_fmt(quality.get('rouge_l'))}`",
        f"- Eval loss: `{_fmt(quality.get('eval_loss'))}`",
        f"- Perplexity: `{_fmt(quality.get('perplexity'))}`",
        f"- Quality retention ratio: `{_fmt(quality.get('quality_retention_ratio'))}`",
        "",
        "## Efficiency Metrics",
        f"- Train runtime (sec): `{_fmt(efficiency.get('train_runtime_sec'))}`",
        f"- Tokens/sec: `{_fmt(efficiency.get('tokens_per_sec'))}`",
        f"- Peak GPU memory (GB): `{_fmt(efficiency.get('peak_gpu_mem_gb'))}`",
        "",
        "## Deployment Metrics",
        f"- First token latency (ms): `{_fmt(deployment.get('first_token_latency_ms'))}`",
        f"- Generation speed (tok/s): `{_fmt(deployment.get('gen_tokens_per_sec'))}`",
        f"- Model size (GB): `{_fmt(deployment.get('model_size_gb'))}`",
        f"- Inference GPU memory (GB): `{_fmt(deployment.get('inference_gpu_mem_gb'))}`",
        "",
        "## Compression Metrics",
        f"- Prune ratio actual: `{_fmt(compression.get('prune_ratio_actual'))}`",
        f"- Parameter reduction ratio: `{_fmt(compression.get('param_reduction_ratio'))}`",
        "",
        "## Stage Log",
    ]

    for item in stage_log:
        lines.append(
            f"- `{item['name']}` | status=`{item['status']}` | duration=`{item['duration_seconds']}s`"
        )

    lines.extend(
        [
            "",
            "## Config Snapshot",
            "```json",
            json.dumps(config, ensure_ascii=False, indent=2),
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def build_summary(artifacts_dir: Path) -> dict[str, Any]:
    experiment_rows: list[dict[str, Any]] = []

    if artifacts_dir.exists():
        for metrics_file in sorted(artifacts_dir.glob("*/metrics.json")):
            row = json.loads(metrics_file.read_text(encoding="utf-8"))
            row["_experiment_id"] = metrics_file.parent.name
            experiment_rows.append(row)

    experiment_rows = [r for r in experiment_rows if _is_valid_row(r)]
    experiment_rows.sort(
        key=lambda row: _safe_num(
            row.get("quality", {}).get("bertscore"),
            fallback=float("-inf"),
        ),
        reverse=True,
    )

    champions = _build_champions(experiment_rows)
    radar_path = _try_build_radar(artifacts_dir, experiment_rows)
    markdown = _build_summary_markdown(experiment_rows, champions, radar_path)

    return {
        "raw": {
            "experiments": experiment_rows,
            "champions": champions,
            "balanced_rule": {
                "quality_drop_le": BALANCED_QUALITY_DROP_THRESHOLD,
                "latency_gain_ge": BALANCED_LATENCY_GAIN_THRESHOLD,
            },
            "radar_path": str(radar_path) if radar_path else None,
        },
        "markdown": markdown,
    }


def _build_summary_markdown(
    rows: list[dict[str, Any]], champions: dict[str, Any], radar_path: Path | None
) -> str:
    lines = [
        "# Benchmark Summary",
        "",
        f"- Experiment count: `{len(rows)}`",
        f"- Balanced rule: quality drop `<= {BALANCED_QUALITY_DROP_THRESHOLD:.0%}`, latency gain `>= {BALANCED_LATENCY_GAIN_THRESHOLD:.0%}`",
        "",
        "## Fine-Tuning Comparison",
        "| Method | Best Experiment | BERTScore | ROUGE-L | Train Runtime(s) | Peak GPU(GB) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]

    for method in ["lora", "qlora", "dora"]:
        best = _best_by(rows, lambda r: r.get("finetune_method") == method)
        lines.append(
            "| {m} | {e} | {b} | {r} | {t} | {g} |".format(
                m=method,
                e=best.get("experiment_name", "-"),
                b=_fmt(best.get("quality", {}).get("bertscore")),
                r=_fmt(best.get("quality", {}).get("rouge_l")),
                t=_fmt(best.get("efficiency", {}).get("train_runtime_sec")),
                g=_fmt(best.get("efficiency", {}).get("peak_gpu_mem_gb")),
            )
        )

    lines.extend(
        [
            "",
            "## Pruning Strategy Comparison",
            "| Strategy | Best Experiment | Quality Retention | Param Reduction | BERTScore |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for method in ["oneshot", "oneshot_recovery", "iterative_recovery"]:
        best = _best_by(rows, lambda r: r.get("prune_method") == method)
        lines.append(
            "| {m} | {e} | {q} | {p} | {b} |".format(
                m=method,
                e=best.get("experiment_name", "-"),
                q=_fmt(best.get("quality", {}).get("quality_retention_ratio")),
                p=_fmt(best.get("compression", {}).get("param_reduction_ratio")),
                b=_fmt(best.get("quality", {}).get("bertscore")),
            )
        )

    lines.extend(
        [
            "",
            "## Quantization Comparison",
            "| Method | Best Experiment | Model Size(GB) | First Token Latency(ms) | Gen Tok/s |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for method in ["awq", "gguf"]:
        best = _best_by(rows, lambda r: r.get("quant_method") == method)
        lines.append(
            "| {m} | {e} | {s} | {l} | {g} |".format(
                m=method,
                e=best.get("experiment_name", "-"),
                s=_fmt(best.get("deployment", {}).get("model_size_gb")),
                l=_fmt(best.get("deployment", {}).get("first_token_latency_ms")),
                g=_fmt(best.get("deployment", {}).get("gen_tokens_per_sec")),
            )
        )

    lines.extend(
        [
            "",
            "## Champions",
            f"- Quality champion: `{champions.get('quality', '-')}`",
            f"- Efficiency champion: `{champions.get('efficiency', '-')}`",
            f"- Deployment champion: `{champions.get('deployment', '-')}`",
            f"- Balanced recommendation: `{champions.get('balanced', '-')}`",
        ]
    )

    if radar_path is not None:
        lines.extend(["", "## Radar Chart", f"![radar]({radar_path.name})"])
    else:
        lines.extend(["", "## Radar Chart", "Radar chart not generated (matplotlib unavailable or no valid data)."])

    return "\n".join(lines) + "\n"


def _build_champions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"quality": "-", "efficiency": "-", "deployment": "-", "balanced": "-"}

    quality = max(rows, key=lambda r: _safe_num(r.get("quality", {}).get("bertscore")))
    efficiency = max(rows, key=lambda r: _safe_num(r.get("efficiency", {}).get("tokens_per_sec")))
    deployment = min(
        rows,
        key=lambda r: _safe_num(
            r.get("deployment", {}).get("first_token_latency_ms"),
            fallback=float("inf"),
        ),
    )

    q_best = _safe_num(quality.get("quality", {}).get("bertscore"))
    q_latency = _safe_num(
        quality.get("deployment", {}).get("first_token_latency_ms"), fallback=float("inf")
    )
    balanced_candidates: list[dict[str, Any]] = []
    if q_best > 0 and math.isfinite(q_latency):
        for row in rows:
            row_quality = _safe_num(row.get("quality", {}).get("bertscore"))
            row_latency = _safe_num(
                row.get("deployment", {}).get("first_token_latency_ms"), fallback=float("inf")
            )
            quality_drop = max(0.0, (q_best - row_quality) / q_best)
            latency_gain = (q_latency - row_latency) / q_latency if q_latency > 0 else 0.0
            if quality_drop <= BALANCED_QUALITY_DROP_THRESHOLD and latency_gain >= BALANCED_LATENCY_GAIN_THRESHOLD:
                balanced_candidates.append(row)

    balanced = (
        max(
            balanced_candidates,
            key=lambda r: (
                _safe_num(r.get("quality", {}).get("bertscore")),
                _safe_num(r.get("deployment", {}).get("gen_tokens_per_sec")),
            ),
        )
        if balanced_candidates
        else quality
    )

    return {
        "quality": quality.get("experiment_name", "-"),
        "efficiency": efficiency.get("experiment_name", "-"),
        "deployment": deployment.get("experiment_name", "-"),
        "balanced": balanced.get("experiment_name", "-"),
    }


def _try_build_radar(artifacts_dir: Path, rows: list[dict[str, Any]]) -> Path | None:
    if not rows:
        return None
    try:
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return None

    top = rows[: min(5, len(rows))]
    axes = ["Quality", "Speed", "VRAM", "Size", "Retention"]
    values = []
    labels = []
    for row in top:
        quality = _safe_num(row.get("quality", {}).get("bertscore"))
        speed = _safe_num(row.get("deployment", {}).get("gen_tokens_per_sec"))
        vram = _safe_num(row.get("efficiency", {}).get("peak_gpu_mem_gb"))
        size = _safe_num(row.get("deployment", {}).get("model_size_gb"))
        retention = _safe_num(row.get("quality", {}).get("quality_retention_ratio"))
        labels.append(row.get("experiment_name", "unknown"))
        values.append([quality, speed, -vram, -size, retention])

    normalized = _normalize(values)
    angles = np.linspace(0, 2 * np.pi, len(axes), endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, polar=True)
    for idx, series in enumerate(normalized):
        stats = series + series[:1]
        ax.plot(angles, stats, linewidth=2, label=labels[idx])
        ax.fill(angles, stats, alpha=0.08)
    ax.set_thetagrids(np.degrees(angles[:-1]), axes)
    ax.set_ylim(0, 1)
    ax.set_title("Method Trade-off Radar")
    ax.legend(loc="upper right", bbox_to_anchor=(1.4, 1.1), fontsize=8)
    fig.tight_layout()

    path = artifacts_dir / "radar.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _normalize(rows: list[list[float]]) -> list[list[float]]:
    if not rows:
        return rows
    cols = list(zip(*rows))
    mins = [min(c) for c in cols]
    maxs = [max(c) for c in cols]
    normalized: list[list[float]] = []
    for row in rows:
        out: list[float] = []
        for i, val in enumerate(row):
            if maxs[i] == mins[i]:
                out.append(1.0)
            else:
                out.append((val - mins[i]) / (maxs[i] - mins[i]))
        normalized.append(out)
    return normalized


def _best_by(rows: list[dict[str, Any]], predicate: Any) -> dict[str, Any]:
    subset = [r for r in rows if predicate(r)]
    if not subset:
        return {}
    return max(
        subset,
        key=lambda r: (
            _safe_num(r.get("quality", {}).get("bertscore")),
            _safe_num(r.get("quality", {}).get("rouge_l")),
            _safe_num(r.get("deployment", {}).get("gen_tokens_per_sec")),
        ),
    )


def _is_valid_row(row: dict[str, Any]) -> bool:
    if not isinstance(row, dict):
        return False
    if "quality" not in row or "efficiency" not in row or "deployment" not in row:
        return False
    base = str(row.get("base_model", ""))
    if "1.5B" not in base:
        return False
    return "experiment_name" in row


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        if abs(value) >= 100:
            return f"{value:.2f}"
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)


def _safe_num(value: Any, fallback: float = 0.0) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return fallback

# LLM Benchmark (1.5B)

This repository benchmarks **fine-tuning, pruning, and quantization strategies** under constrained GPU resources.

The default project target is:

- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Fine-tuning: `LoRA`, `QLoRA`, `DoRA`
- Pruning: `oneshot`, `oneshot+recovery`, `iterative+recovery`
- Quantization: `AWQ`, `GGUF`

The output focuses on reproducible comparison results, not a single aggregate score.

## What You Get

Each run produces:

- `artifacts/<exp_id>/metrics.json`
- `artifacts/<exp_id>/stage_log.json`
- `artifacts/<exp_id>/report.md`
- `artifacts/<exp_id>/stage_metrics/*.json`

Summary aggregation produces:

- `artifacts/summary.json`
- `artifacts/summary.md`
- `artifacts/radar.png` (if `matplotlib` is installed)

## Metrics Schema

`metrics.json` uses fixed top-level groups:

- `quality`: `bertscore`, `rouge_l`, `eval_loss`, `perplexity`, `quality_retention_ratio`
- `efficiency`: `train_runtime_sec`, `tokens_per_sec`, `peak_gpu_mem_gb`
- `deployment`: `first_token_latency_ms`, `gen_tokens_per_sec`, `model_size_gb`, `inference_gpu_mem_gb`
- `compression`: `prune_ratio_actual`, `param_reduction_ratio`

## Quick Start (Colab / Remote Linux)

```bash
git clone <your-repo-url>
cd LLMproject
bash scripts/bootstrap_free_cloud.sh --full
```

Run a tiny smoke matrix (simulate mode):

```bash
python run_matrix.py --runtime-profile tiny --simulate --limit 2
python summary_report.py --artifacts-dir artifacts
```

Run a real tiny matrix (example: first 2 jobs):

```bash
python run_matrix.py --runtime-profile tiny --limit 2
python summary_report.py --artifacts-dir artifacts
```

Run the full 3x3x2 matrix:

```bash
python run_matrix.py --runtime-profile main
python summary_report.py --artifacts-dir artifacts
```

## Single Experiment Mode

You can still run one config at a time:

```bash
python run_experiment.py --config <path-to-config.yaml>
```

## Comparison Logic

`summary.md` includes:

- Fine-tuning comparison table
- Pruning strategy comparison table
- Quantization comparison table
- Radar chart with 5 axes: quality, speed, VRAM, model size, quality retention
- Group champions:
  - quality champion
  - efficiency champion
  - deployment champion
  - balanced recommendation

Balanced recommendation rule:

- quality drop `<= 5%`
- latency gain `>= 20%`

## Core Scripts

- `scripts/finetune_peft.py`: LoRA / QLoRA / DoRA fine-tuning and stage metrics
- `scripts/prune_adapter.py`: structured adapter pruning (three strategies)
- `scripts/quantize_adapter.py`: AWQ/GGUF proxy quantization and deployment metrics
- `scripts/evaluate_generation.py`: BERTScore/ROUGE-L/eval_loss/perplexity and inference metrics

## Notes

- `run_matrix.py` auto-generates matrix configs under `artifacts/_generated_configs/`.
- Tiny profile is recommended first on Colab free tier.
- If a run is interrupted, re-run with a lower `--limit` and continue incrementally.
- Legacy 3B/7B config references are listed in `ARCHIVED_EXPERIMENTS.md`.

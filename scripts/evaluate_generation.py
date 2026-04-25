from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate generation quality for a PEFT checkpoint.")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--fallback-adapter-dir", default=None)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--dataset-split", default="train[200:260]")
    parser.add_argument("--max-samples", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    return parser


def _extract_prompt_and_reference(row: dict[str, Any]) -> tuple[str, str]:
    if "instruction" in row and "output" in row:
        inp = row.get("input", "")
        prompt = f"Instruction: {row['instruction']}\nInput: {inp}\nAnswer:"
        return prompt.strip(), str(row["output"])
    if "question" in row and "response" in row:
        prompt = f"Question: {row['question']}\nAnswer:"
        return prompt, str(row["response"])
    if "text" in row:
        text = str(row["text"])
        cut = max(1, int(len(text) * 0.6))
        return text[:cut], text[cut:]
    serialized = json.dumps(row, ensure_ascii=False)
    cut = max(1, int(len(serialized) * 0.6))
    return serialized[:cut], serialized[cut:]


def _calc_eval_loss(model: Any, tokenizer: Any, prompts: list[str], refs: list[str], max_len: int) -> float:
    import torch

    losses = []
    model.eval()
    for prompt, ref in zip(prompts, refs):
        full = f"{prompt} {ref}".strip()
        batch = tokenizer(
            full,
            return_tensors="pt",
            truncation=True,
            max_length=max_len,
        )
        if torch.cuda.is_available():
            batch = {k: v.cuda() for k, v in batch.items()}
        with torch.no_grad():
            out = model(**batch, labels=batch["input_ids"])
        losses.append(float(out.loss.item()))
    if not losses:
        return 0.0
    return sum(losses) / len(losses)


def main() -> int:
    import os

    import evaluate
    import torch
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = build_parser()
    args = parser.parse_args()
    started = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    adapter_dir = args.adapter_dir
    if adapter_dir and not Path(adapter_dir).exists() and args.fallback_adapter_dir:
        adapter_dir = args.fallback_adapter_dir

    if adapter_dir:
        model = PeftModel.from_pretrained(base, adapter_dir)
    else:
        model = base
    model.eval()

    ds = load_dataset(args.dataset_name, split=args.dataset_split)
    ds = ds.select(range(min(len(ds), args.max_samples)))

    prompts: list[str] = []
    refs: list[str] = []
    for row in ds:
        p, r = _extract_prompt_and_reference(row)
        prompts.append(p)
        refs.append(r)

    preds: list[str] = []
    first_token_latencies: list[float] = []
    gen_speeds: list[float] = []
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None

    for prompt in prompts:
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=args.max_length)
        if torch.cuda.is_available():
            encoded = {k: v.cuda() for k, v in encoded.items()}

        t0 = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed = max(time.perf_counter() - t0, 1e-6)
        total_new = max(int(generated.shape[1] - encoded["input_ids"].shape[1]), 1)
        first_token_latencies.append(elapsed * 1000.0 / total_new)
        gen_speeds.append(total_new / elapsed)
        text = tokenizer.decode(generated[0][encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        preds.append(text.strip())

    rouge = evaluate.load("rouge")
    bertscore = evaluate.load("bertscore")

    rouge_score = rouge.compute(predictions=preds, references=refs)["rougeL"]
    bert = bertscore.compute(predictions=preds, references=refs, lang="en")
    bert_f1 = sum(bert["f1"]) / len(bert["f1"]) if bert["f1"] else 0.0

    eval_loss = _calc_eval_loss(model, tokenizer, prompts, refs, args.max_length)
    perplexity = math.exp(min(eval_loss, 20))
    runtime_sec = round(time.perf_counter() - started, 3)
    peak_gpu_mem = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )

    payload = {
        "stage": "evaluate",
        "status": "completed",
        "duration_sec": runtime_sec,
        "quality": {
            "bertscore": round(float(bert_f1), 4),
            "rouge_l": round(float(rouge_score), 4),
            "eval_loss": round(float(eval_loss), 4),
            "perplexity": round(float(perplexity), 4),
        },
        "deployment": {
            "first_token_latency_ms": round(sum(first_token_latencies) / len(first_token_latencies), 3)
            if first_token_latencies
            else None,
            "gen_tokens_per_sec": round(sum(gen_speeds) / len(gen_speeds), 3) if gen_speeds else None,
            "inference_gpu_mem_gb": round(float(peak_gpu_mem), 4),
        },
    }
    metrics_path = Path(os.environ.get("LLMBENCH_STAGE_METRICS_PATH", "stage_metrics/evaluate.json"))
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[evaluate_generation] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

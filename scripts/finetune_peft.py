from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PEFT fine-tuning script supporting LoRA, QLoRA, and DoRA."
    )
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--dataset-split", default="train[:2000]")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--adapter-path", default=None, help="Optional adapter path for recovery fine-tuning.")
    parser.add_argument(
        "--train-mode",
        choices=["lora", "qlora", "dora"],
        default="qlora",
    )
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-samples", type=int, default=24)
    return parser


def _pick_text(record: dict[str, Any]) -> str:
    if "instruction" in record and "output" in record:
        inp = record.get("input", "")
        return (
            f"Instruction: {record['instruction']}\nInput: {inp}\nAnswer: {record['output']}"
        ).strip()
    if "question" in record and "response" in record:
        sys_prompt = record.get("system_prompt", "")
        return f"System: {sys_prompt}\nQuestion: {record['question']}\nAnswer: {record['response']}".strip()
    if "text" in record:
        return str(record["text"])
    for key in ("content", "answer", "output"):
        if key in record:
            return str(record[key])
    return json.dumps(record, ensure_ascii=False)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    started = time.perf_counter()

    try:
        import evaluate
        import torch
        from datasets import load_dataset
        from peft import (
            LoraConfig,
            PeftModel,
            get_peft_model,
            prepare_model_for_kbit_training,
        )
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as exc:
        raise SystemExit(
            "Missing dependencies. Install with: pip install -r requirements.full.txt"
        ) from exc

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cuda_ok = torch.cuda.is_available()
    use_qlora = args.train_mode == "qlora" and cuda_ok

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_qlora:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            trust_remote_code=True,
            device_map="auto",
            quantization_config=bnb_cfg,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        torch_dtype = torch.float16 if cuda_ok else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            device_map="auto" if cuda_ok else None,
        )

    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path, is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            use_dora=(args.train_mode == "dora"),
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(model, lora_cfg)

    ds = load_dataset(args.dataset_name, split=args.dataset_split)
    test_size = min(max(16, args.eval_samples), max(16, int(len(ds) * 0.1)))
    if len(ds) <= test_size:
        train_ds = ds
        eval_ds = ds.select(range(min(len(ds), args.eval_samples)))
    else:
        split = ds.train_test_split(test_size=test_size, seed=args.seed)
        train_ds = split["train"]
        eval_ds = split["test"].select(range(min(len(split["test"]), args.eval_samples)))

    def preprocess(example: dict[str, Any]) -> dict[str, Any]:
        text = _pick_text(example)
        enc = tokenizer(
            text,
            truncation=True,
            max_length=args.max_length,
            padding="max_length",
        )
        enc["labels"] = enc["input_ids"].copy()
        return enc

    tokenized_train = train_ds.map(preprocess, remove_columns=train_ds.column_names)
    tokenized_eval = eval_ds.map(preprocess, remove_columns=eval_ds.column_names)

    if cuda_ok:
        torch.cuda.reset_peak_memory_stats()

    targs = TrainingArguments(
        output_dir=str(output_dir),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=max(2, int(args.max_steps * 0.03)),
        logging_steps=max(5, args.max_steps // 6),
        save_steps=max(20, args.max_steps // 2),
        save_total_limit=2,
        report_to=[],
        fp16=cuda_ok,
        bf16=False,
        optim="paged_adamw_8bit" if use_qlora else "adamw_torch",
        evaluation_strategy="steps",
        eval_steps=max(10, args.max_steps // 2),
        disable_tqdm=False,
    )

    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    train_result = trainer.train()
    eval_result = trainer.evaluate()

    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    prompts: list[str] = []
    refs: list[str] = []
    for row in eval_ds:
        if len(prompts) >= args.eval_samples:
            break
        if "instruction" in row and "output" in row:
            inp = row.get("input", "")
            prompts.append(f"Instruction: {row['instruction']}\nInput: {inp}\nAnswer:")
            refs.append(str(row["output"]))
        else:
            text = _pick_text(row)
            cut = max(1, int(len(text) * 0.6))
            prompts.append(text[:cut])
            refs.append(text[cut:])

    preds: list[str] = []
    first_token_latencies: list[float] = []
    gen_speeds: list[float] = []
    model.eval()
    for prompt in prompts:
        encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=args.max_length)
        if cuda_ok:
            encoded = {k: v.cuda() for k, v in encoded.items()}
        t0 = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed = max(time.perf_counter() - t0, 1e-6)
        new_tokens = max(int(generated.shape[1] - encoded["input_ids"].shape[1]), 1)
        first_token_latencies.append((elapsed * 1000.0) / new_tokens)
        gen_speeds.append(new_tokens / elapsed)
        text = tokenizer.decode(generated[0][encoded["input_ids"].shape[1] :], skip_special_tokens=True)
        preds.append(text.strip())

    rouge_metric = evaluate.load("rouge")
    bert_metric = evaluate.load("bertscore")
    rouge_l = rouge_metric.compute(predictions=preds, references=refs)["rougeL"] if preds else 0.0
    bert_out = bert_metric.compute(predictions=preds, references=refs, lang="en") if preds else {"f1": [0.0]}
    bertscore = sum(bert_out["f1"]) / len(bert_out["f1"]) if bert_out["f1"] else 0.0

    train_runtime_sec = float(train_result.metrics.get("train_runtime", 0.0))
    processed_tokens = args.max_steps * args.batch_size * args.grad_accum * args.max_length
    tokens_per_sec = processed_tokens / train_runtime_sec if train_runtime_sec > 0 else 0.0
    peak_gpu = torch.cuda.max_memory_allocated() / (1024**3) if cuda_ok else 0.0
    eval_loss = float(eval_result.get("eval_loss", train_result.training_loss))
    perplexity = math.exp(min(eval_loss, 20))

    train_metrics = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "model_name": args.model_name,
        "dataset_name": args.dataset_name,
        "dataset_split": args.dataset_split,
        "train_mode_requested": args.train_mode,
        "train_mode_effective": "qlora" if use_qlora else args.train_mode,
        "max_steps": args.max_steps,
        "loss": float(train_result.training_loss),
        "eval_loss": eval_loss,
        "perplexity": float(perplexity),
        "cuda_available": cuda_ok,
        "output_dir": str(output_dir),
    }
    (output_dir / "train_metrics.json").write_text(
        json.dumps(train_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    stage_payload = {
        "stage": os.environ.get("LLMBENCH_STAGE", "finetune"),
        "status": "completed",
        "duration_sec": round(time.perf_counter() - started, 3),
        "adapter_output_dir": str(output_dir),
        "quality": {
            "bertscore": round(float(bertscore), 4),
            "rouge_l": round(float(rouge_l), 4),
            "eval_loss": round(float(eval_loss), 4),
            "perplexity": round(float(perplexity), 4),
        },
        "efficiency": {
            "train_runtime_sec": round(float(train_runtime_sec), 4),
            "tokens_per_sec": round(float(tokens_per_sec), 4),
            "peak_gpu_mem_gb": round(float(peak_gpu), 4),
        },
        "deployment": {
            "first_token_latency_ms": round(sum(first_token_latencies) / len(first_token_latencies), 3)
            if first_token_latencies
            else None,
            "gen_tokens_per_sec": round(sum(gen_speeds) / len(gen_speeds), 3) if gen_speeds else None,
            "inference_gpu_mem_gb": round(float(peak_gpu), 4),
        },
    }
    stage_metrics_path = Path(
        os.environ.get("LLMBENCH_STAGE_METRICS_PATH", "stage_metrics/finetune.json")
    )
    stage_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    stage_metrics_path.write_text(
        json.dumps(stage_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[finetune_peft] done. output_dir={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

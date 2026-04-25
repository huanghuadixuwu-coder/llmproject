# Free Cloud Fine-Tuning Options (Verified on 2026-04-25)

This note tracks cloud options that can be used with little or no upfront cost for our fine-tuning benchmark workflow.

## Quick conclusion

For this project, the best free starting points are:

- `Google Colab (free tier)` for short, interactive experiments.
- `Amazon SageMaker Studio Lab` for a free Jupyter environment without creating a full AWS account.

`Google Cloud Free Trial` is useful as a temporary onboarding credit, but it is not a stable free GPU training option in trial mode.

## Platform matrix

| Platform | Free status | Good for this project | Caveats |
| --- | --- | --- | --- |
| Google Colab | Free tier exists | Yes (best entry point) | GPU access is heavily restricted, dynamic, and not guaranteed. |
| SageMaker Studio Lab | Free service | Yes (good second option) | Feature set is smaller than full SageMaker Studio. |
| Google Cloud Free Trial | $300 / 90-day trial credit | Partial | Trial has restrictions and is time-limited; not a long-term free GPU plan. |

## Why this recommendation

### 1) Google Colab (free tier)

Official FAQ confirms:

- Colab has free-of-charge access including GPUs/TPUs.
- Free resources are not guaranteed and limits fluctuate.
- Free notebooks can run up to about 12 hours depending on usage and availability.

This matches our benchmark scaffold: run smaller PEFT jobs, checkpoint often, and keep each run bounded.

### 2) SageMaker Studio Lab

AWS docs state:

- Studio Lab is a free service.
- You can run notebooks without signing up for a full AWS account.
- It has fewer capabilities than full SageMaker Studio.

This is a practical backup when Colab availability is unstable.

### 3) Google Cloud Free Trial (not primary)

Google Cloud docs state:

- New users get $300 credit for 90 days.
- Trial has product restrictions and is not permanent.
- In trial mode, some compute operations are restricted.

Treat this as temporary experimentation budget, not as the core long-term training environment.

## How to run in this repo

We added:

- `scripts/train_free_cloud.sh` (auto-detect cloud environment and set artifact path).
- `scripts/bootstrap_free_cloud.sh` (install base deps, optional full training deps).
- `run_matrix.py` (run the 1.5B comparison matrix directly).

### Colab quick run

```bash
git clone <your-repo-url>
cd LLMproject
bash scripts/bootstrap_free_cloud.sh --full
python run_matrix.py --runtime-profile tiny --simulate --limit 2
python summary_report.py --artifacts-dir artifacts
```

### Studio Lab quick run

```bash
git clone <your-repo-url>
cd LLMproject
bash scripts/bootstrap_free_cloud.sh --full
python run_matrix.py --runtime-profile tiny --limit 2
python summary_report.py --artifacts-dir artifacts
```

Once your real training commands are ready in `commands`, remove `--simulate`.

## Sources

- Google Colab FAQ: https://research.google.com/colaboratory/intl/en-GB/faq.html
- Amazon SageMaker Studio Lab docs: https://docs.aws.amazon.com/sagemaker/latest/dg/studio-lab.html
- Google Cloud free trial docs: https://cloud.google.com/free/docs/free-cloud-features

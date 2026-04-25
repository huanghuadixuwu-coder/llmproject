# 1.5B 对比实验操作说明（Colab / 远程 Linux）

当前项目主目标是对比：

- 微调：LoRA / QLoRA / DoRA
- 剪枝：oneshot / oneshot+recovery / iterative+recovery
- 量化：AWQ / GGUF

模型固定为 `Qwen/Qwen2.5-1.5B-Instruct`。

## 一、先跑冒烟（推荐）

```bash
git clone <your-repo-url>
cd LLMproject
bash scripts/bootstrap_free_cloud.sh --full
python run_matrix.py --runtime-profile tiny --limit 2
python summary_report.py --artifacts-dir artifacts
```

这一步用于确认流程可跑通，不追求最终分数。

## 二、跑完整 tiny 矩阵

```bash
python run_matrix.py --runtime-profile tiny
python summary_report.py --artifacts-dir artifacts
```

## 三、跑 main 矩阵（正式对比）

```bash
python run_matrix.py --runtime-profile main
python summary_report.py --artifacts-dir artifacts
```

## 四、看结果

- 单实验报告：`artifacts/<exp_id>/report.md`
- 总结报告：`artifacts/summary.md`
- 汇总数据：`artifacts/summary.json`
- 雷达图（若环境有 matplotlib）：`artifacts/radar.png`

## 五、常见问题

- 显存不足：先用 `--runtime-profile tiny`，或给 `run_matrix.py` 加 `--limit` 分批跑。
- 会话中断：重新执行同样命令，未完成的实验会继续产出新目录，不影响旧结果。
- 下载慢：配置 HF_TOKEN，可提升 Hugging Face 下载速度与稳定性。


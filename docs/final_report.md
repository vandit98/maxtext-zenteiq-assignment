# Final report

## Run status

Real Colab CPU/GPU/TPU logs have not been committed yet. After running `notebooks/zenteiq_maxtext_colab_runner.ipynb` on each backend, run:

```bash
python scripts/parse_metrics.py
python scripts/estimate_params.py
```

Then paste or link:

- `results/tables/final_step_summary.md`
- `results/tables/final_step_wide.csv`
- `results/tables/all_metrics_long.csv`
- raw logs from `results/logs/`
- raw JSONL metrics from `results/metrics/`

## Task 1 summary

See `docs/task1_data_formats.md`.

## Task 2 dense models

Runs required:

| Model | Backend | Steps | Dataset |
| --- | --- | ---: | --- |
| Qwen3 0.6B | CPU | 50 | synthetic |
| Qwen3 0.6B | GPU | 50 | synthetic |
| Qwen3 0.6B | TPU | 50 | synthetic |
| Qwen3 scaled ~1B | CPU | 50 | synthetic |
| Qwen3 scaled ~1B | GPU | 50 | synthetic |
| Qwen3 scaled ~1B | TPU | 50 | synthetic |

Generated table location after parsing: `results/tables/final_step_summary.md`.

## Task 3 MoE model

Runs required:

| Model | Backend | Steps | Dataset |
| --- | --- | ---: | --- |
| DeepSeek-style MoE under 1B | CPU | 50 | synthetic |
| DeepSeek-style MoE under 1B | GPU | 50 | synthetic |
| DeepSeek-style MoE under 1B | TPU | 50 | synthetic |

Generated table location after parsing: `results/tables/final_step_summary.md`.

## Interpretation checklist

Use the actual metric tables to discuss:

- `perf/step_time_seconds`
- `perf/per_device_tokens_per_sec`
- `perf/per_device_tflops_per_sec`
- `perf/per_device_tflops`
- `learning/loss`
- `learning/lm_loss`
- `learning/perplexity`
- `learning/current_learning_rate`
- `learning/grad_norm`
- `learning/total_weights`
- `learning/moe_lb_loss` for MoE
- any extra metrics reported by the run

Do not omit columns from `final_step_wide.csv` in the final submission; the assignment explicitly asks for all metrics.


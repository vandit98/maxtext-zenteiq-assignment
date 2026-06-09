# ZenteiQ MaxText ML Engineer Assignment

This repository contains a reproducible MaxText v0.2.2 assignment workspace for:

- Task 1: MaxText data input format notes
- Task 2: dense Qwen runs on synthetic data
- Task 3: DeepSeek-style MoE run scaled below 1B total parameters
- Final metric tables generated from MaxText JSONL metrics, without hand-picking metrics

The repository is intentionally independent of any work codebase. It only uses public MaxText documentation/source and local assignment files.

## Important status

The configs and tooling are ready, but real CPU/GPU/TPU metrics must be produced by running the Colab notebook on each backend. I did not fabricate logs for hardware I cannot access from this local workspace.

## Repository layout

```text
configs/
  qwen3_0_6b.yml              # Dense base run
  qwen3_1b_scaled.yml         # Dense scaled run, approximately 1.03B params
  deepseek_moe_under_1b.yml   # DeepSeek-style MoE, below 1B total params
docs/
  task1_data_formats.md       # Data format notes
  config_decisions.md         # Scaling and MoE rationale
  final_report.md             # Consolidated report shell
notebooks/
  zenteiq_maxtext_colab_runner.ipynb
scripts/
  run_matrix.py               # Runs all models for one backend
  run_maxtext_job.py          # Runs one MaxText job and captures logs
  parse_metrics.py            # Builds all-metric CSV/Markdown tables
  estimate_params.py          # Prints approximate total/active parameter counts
results/
  logs/                       # Raw stdout logs go here
  metrics/                    # MaxText metrics_file JSONL goes here
  tables/                     # Generated CSV/Markdown summaries go here
```

## How to run in Colab

Run `notebooks/zenteiq_maxtext_colab_runner.ipynb` three times:

1. Colab CPU runtime: set `BACKEND = "cpu"`.
2. Colab GPU runtime: set `BACKEND = "gpu"`.
3. Colab TPU runtime: set `BACKEND = "tpu"`.

Each run executes all three assignment models for 50 steps:

- `qwen3_0_6b`
- `qwen3_1b_scaled`
- `deepseek_moe_under_1b`

After all three backend runs, keep the files under `results/logs/` and `results/metrics/`, then run:

```bash
python scripts/parse_metrics.py
python scripts/estimate_params.py
```

The parser writes:

- `results/tables/all_metrics_long.csv`: every reported scalar metric for every step
- `results/tables/final_step_wide.csv`: final-step all-metric table by run
- `results/tables/final_step_summary.md`: Markdown table for the report

## MaxText source version

The assignment links MaxText v0.2.2 docs. The notebook clones:

```bash
git clone --depth 1 --branch maxtext-v0.2.2 https://github.com/AI-Hypercomputer/maxtext.git
```

and installs the matching source checkout in editable mode.


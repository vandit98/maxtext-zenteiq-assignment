#!/usr/bin/env python3
"""Parse MaxText metrics_file JSONL outputs into all-metric tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def infer_backend(run_name: str) -> str:
  for backend in ("cpu", "gpu", "tpu"):
    if run_name.endswith(f"_{backend}"):
      return backend
  return "unknown"


def infer_model(run_name: str) -> str:
  for suffix in ("_cpu", "_gpu", "_tpu"):
    if run_name.endswith(suffix):
      return run_name[: -len(suffix)]
  return run_name


def read_jsonl(path: Path) -> list[dict]:
  records = []
  for line_number, line in enumerate(path.read_text(encoding="utf8").splitlines(), start=1):
    if not line.strip():
      continue
    try:
      records.append(json.loads(line))
    except json.JSONDecodeError as exc:
      raise ValueError(f"{path}:{line_number} is not valid JSON") from exc
  return records


def main() -> int:
  parser = argparse.ArgumentParser()
  parser.add_argument("--metrics-dir", default="results/metrics")
  parser.add_argument("--tables-dir", default="results/tables")
  args = parser.parse_args()

  repo_root = Path(__file__).resolve().parents[1]
  metrics_dir = (repo_root / args.metrics_dir).resolve()
  tables_dir = (repo_root / args.tables_dir).resolve()
  tables_dir.mkdir(parents=True, exist_ok=True)

  metric_files = sorted(metrics_dir.glob("*.jsonl"))
  if not metric_files:
    raise SystemExit(f"No metrics JSONL files found under {metrics_dir}")

  long_rows: list[dict[str, str | float]] = []
  final_rows: list[dict[str, str | float]] = []
  all_metric_keys: set[str] = set()

  for path in metric_files:
    records = read_jsonl(path)
    if not records:
      continue
    for record in records:
      run_name = str(record.get("run_name", path.stem))
      step = record.get("step", "")
      for key, value in sorted(record.items()):
        if key in {"run_name", "step"}:
          continue
        all_metric_keys.add(key)
        long_rows.append(
            {
                "run_name": run_name,
                "model": infer_model(run_name),
                "backend": infer_backend(run_name),
                "step": step,
                "metric": key,
                "value": value,
            }
        )

    final = max(records, key=lambda item: float(item.get("step", -1)))
    run_name = str(final.get("run_name", path.stem))
    final_row = {
        "run_name": run_name,
        "model": infer_model(run_name),
        "backend": infer_backend(run_name),
        "final_step": final.get("step", ""),
    }
    for key in sorted(all_metric_keys | {k for k in final if k not in {"run_name", "step"}}):
      if key in final:
        final_row[key] = final[key]
    final_rows.append(final_row)

  long_path = tables_dir / "all_metrics_long.csv"
  with long_path.open("w", newline="", encoding="utf8") as f:
    writer = csv.DictWriter(f, fieldnames=["run_name", "model", "backend", "step", "metric", "value"])
    writer.writeheader()
    writer.writerows(long_rows)

  final_fieldnames = ["run_name", "model", "backend", "final_step", *sorted(all_metric_keys)]
  final_path = tables_dir / "final_step_wide.csv"
  with final_path.open("w", newline="", encoding="utf8") as f:
    writer = csv.DictWriter(f, fieldnames=final_fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(final_rows)

  md_path = tables_dir / "final_step_summary.md"
  preferred = [
      "perf/step_time_seconds",
      "perf/per_device_tokens_per_sec",
      "perf/per_device_tflops_per_sec",
      "perf/per_device_tflops",
      "learning/loss",
      "learning/lm_loss",
      "learning/perplexity",
      "learning/current_learning_rate",
      "learning/grad_norm",
      "learning/total_weights",
      "learning/moe_lb_loss",
  ]
  md_cols = ["model", "backend", "final_step", *[c for c in preferred if c in all_metric_keys]]
  with md_path.open("w", encoding="utf8") as f:
    f.write("| " + " | ".join(md_cols) + " |\n")
    f.write("| " + " | ".join("---" for _ in md_cols) + " |\n")
    for row in sorted(final_rows, key=lambda r: (str(r["model"]), str(r["backend"]))):
      values = [row.get(col, "") for col in md_cols]
      f.write("| " + " | ".join(str(v) for v in values) + " |\n")

  print(f"Wrote {long_path}")
  print(f"Wrote {final_path}")
  print(f"Wrote {md_path}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())


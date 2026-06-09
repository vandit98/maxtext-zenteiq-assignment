#!/usr/bin/env python3
"""Run one MaxText pretraining job and capture raw logs plus JSONL metrics."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--config", required=True, help="Path to a MaxText YAML config.")
  parser.add_argument("--backend", required=True, choices=("cpu", "gpu", "tpu"))
  parser.add_argument("--run-name", required=True)
  parser.add_argument("--output-root", default="results")
  parser.add_argument("--base-output-directory", default="/content/maxtext_output")
  parser.add_argument(
      "--extra",
      action="append",
      default=[],
      help="Extra MaxText CLI override, e.g. key=value. Can be repeated.",
  )
  return parser.parse_args()


def main() -> int:
  args = parse_args()
  repo_root = Path(__file__).resolve().parents[1]
  output_root = (repo_root / args.output_root).resolve()
  logs_dir = output_root / "logs"
  metrics_dir = output_root / "metrics"
  logs_dir.mkdir(parents=True, exist_ok=True)
  metrics_dir.mkdir(parents=True, exist_ok=True)

  config_path = Path(args.config)
  if not config_path.is_absolute():
    config_path = (repo_root / config_path).resolve()

  log_path = logs_dir / f"{args.run_name}.log"
  metrics_path = metrics_dir / f"{args.run_name}.jsonl"

  cmd = [
      sys.executable,
      "-m",
      "maxtext.trainers.pre_train.train",
      str(config_path),
      f"run_name={args.run_name}",
      f"base_output_directory={args.base_output_directory}",
      f"metrics_file={metrics_path}",
      "steps=50",
      "dataset_type=synthetic",
      "enable_checkpointing=false",
      "save_checkpoint_on_completion=false",
      "async_checkpointing=false",
      "enable_tensorboard=false",
      "gcs_metrics=false",
      "log_period=1",
      *args.extra,
  ]

  env = os.environ.copy()
  env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
  env.setdefault("TF_CPP_MIN_LOG_LEVEL", "0")
  if args.backend == "cpu":
    env["JAX_PLATFORM_NAME"] = "cpu"

  status_path = output_root / "run_status.jsonl"
  started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
  status = {
      "run_name": args.run_name,
      "backend": args.backend,
      "config": str(config_path),
      "log_path": str(log_path),
      "metrics_path": str(metrics_path),
      "started_at": started_at,
      "command": cmd,
  }

  print(json.dumps(status, indent=2))
  start = time.time()
  with log_path.open("w", encoding="utf8") as log_file:
    log_file.write(json.dumps(status) + "\n")
    log_file.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=repo_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
      sys.stdout.write(line)
      log_file.write(line)
    return_code = proc.wait()

  status.update(
      {
          "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "duration_seconds": round(time.time() - start, 3),
          "return_code": return_code,
      }
  )
  with status_path.open("a", encoding="utf8") as f:
    f.write(json.dumps(status) + "\n")
  return return_code


if __name__ == "__main__":
  raise SystemExit(main())


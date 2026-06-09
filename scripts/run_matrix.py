#!/usr/bin/env python3
"""Run the assignment's model matrix for one Colab backend."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


RUNS = {
    "qwen3_0_6b": "configs/qwen3_0_6b.yml",
    "qwen3_1b_scaled": "configs/qwen3_1b_scaled.yml",
    "deepseek_moe_under_1b": "configs/deepseek_moe_under_1b.yml",
}


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser()
  parser.add_argument("--backend", required=True, choices=("cpu", "gpu", "tpu"))
  parser.add_argument(
      "--only",
      default=",".join(RUNS),
      help=f"Comma-separated subset. Options: {', '.join(RUNS)}",
  )
  parser.add_argument("--base-output-directory", default="/content/maxtext_output")
  parser.add_argument(
      "--extra",
      action="append",
      default=[],
      help="Extra MaxText override passed to each job, e.g. key=value.",
  )
  return parser.parse_args()


def main() -> int:
  args = parse_args()
  repo_root = Path(__file__).resolve().parents[1]
  selected = [name.strip() for name in args.only.split(",") if name.strip()]
  bad = [name for name in selected if name not in RUNS]
  if bad:
    raise SystemExit(f"Unknown run(s): {', '.join(bad)}")

  for name in selected:
    run_name = f"{name}_{args.backend}"
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "run_maxtext_job.py"),
        "--backend",
        args.backend,
        "--config",
        RUNS[name],
        "--run-name",
        run_name,
        "--base-output-directory",
        args.base_output_directory,
    ]
    for extra in args.extra:
      cmd.extend(["--extra", extra])
    print("\n" + "=" * 100)
    print(f"Running {run_name}")
    print("=" * 100)
    result = subprocess.run(cmd, cwd=repo_root, check=False)
    if result.returncode != 0:
      return result.returncode
  return 0


if __name__ == "__main__":
  raise SystemExit(main())


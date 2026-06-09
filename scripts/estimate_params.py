#!/usr/bin/env python3
"""Approximate dense and MoE parameter counts for the assignment configs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DenseConfig:
  name: str
  vocab_size: int
  emb_dim: int
  num_query_heads: int
  num_kv_heads: int
  head_dim: int
  mlp_dim: int
  num_layers: int
  tied_logits: bool


@dataclass(frozen=True)
class MoeConfig:
  name: str
  vocab_size: int
  emb_dim: int
  num_query_heads: int
  q_lora_rank: int
  kv_lora_rank: int
  qk_nope_head_dim: int
  qk_rope_head_dim: int
  v_head_dim: int
  dense_mlp_dim: int
  moe_mlp_dim: int
  num_layers: int
  first_dense_layers: int
  num_experts: int
  num_experts_per_tok: int
  shared_experts: int
  tied_logits: bool


def dense_params(cfg: DenseConfig) -> int:
  q_dim = cfg.num_query_heads * cfg.head_dim
  kv_dim = cfg.num_kv_heads * cfg.head_dim
  token_embedding = cfg.vocab_size * cfg.emb_dim
  logits = 0 if cfg.tied_logits else cfg.vocab_size * cfg.emb_dim
  attention = cfg.emb_dim * q_dim + cfg.emb_dim * kv_dim * 2 + q_dim * cfg.emb_dim
  mlp = 3 * cfg.emb_dim * cfg.mlp_dim
  norms = 2 * cfg.emb_dim
  return token_embedding + logits + cfg.num_layers * (attention + mlp + norms)


def moe_attention_params(cfg: MoeConfig) -> int:
  q_nope_rope = cfg.num_query_heads * (cfg.qk_nope_head_dim + cfg.qk_rope_head_dim)
  kv_nope_value = cfg.num_query_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim)
  q = cfg.emb_dim * cfg.q_lora_rank + cfg.q_lora_rank * q_nope_rope
  kv = cfg.emb_dim * (cfg.kv_lora_rank + cfg.qk_rope_head_dim) + cfg.kv_lora_rank * kv_nope_value
  out = cfg.num_query_heads * cfg.v_head_dim * cfg.emb_dim
  return q + kv + out


def moe_params(cfg: MoeConfig) -> tuple[int, int]:
  token_embedding = cfg.vocab_size * cfg.emb_dim
  logits = 0 if cfg.tied_logits else cfg.vocab_size * cfg.emb_dim
  attention = moe_attention_params(cfg)
  dense_mlp = 3 * cfg.emb_dim * cfg.dense_mlp_dim
  expert = 3 * cfg.emb_dim * cfg.moe_mlp_dim
  dense_layers = cfg.first_dense_layers
  moe_layers = cfg.num_layers - dense_layers

  total = token_embedding + logits
  total += dense_layers * (attention + dense_mlp + 2 * cfg.emb_dim)
  total += moe_layers * (
      attention
      + (cfg.num_experts + cfg.shared_experts) * expert
      + cfg.emb_dim * cfg.num_experts
      + 2 * cfg.emb_dim
  )

  active = token_embedding + logits
  active += dense_layers * (attention + dense_mlp + 2 * cfg.emb_dim)
  active += moe_layers * (
      attention
      + (cfg.num_experts_per_tok + cfg.shared_experts) * expert
      + cfg.emb_dim * cfg.num_experts
      + 2 * cfg.emb_dim
  )
  return total, active


def fmt(value: int) -> str:
  return f"{value / 1_000_000_000:.3f}B"


def main() -> int:
  dense = [
      DenseConfig("qwen3_0_6b", 151936, 1024, 16, 8, 128, 3072, 28, True),
      DenseConfig("qwen3_1b_scaled", 151936, 1536, 12, 6, 128, 4608, 28, True),
  ]
  moe = MoeConfig(
      name="deepseek_moe_under_1b",
      vocab_size=129280,
      emb_dim=1024,
      num_query_heads=16,
      q_lora_rank=384,
      kv_lora_rank=128,
      qk_nope_head_dim=32,
      qk_rope_head_dim=16,
      v_head_dim=128,
      dense_mlp_dim=2048,
      moe_mlp_dim=512,
      num_layers=8,
      first_dense_layers=1,
      num_experts=8,
      num_experts_per_tok=2,
      shared_experts=1,
      tied_logits=False,
  )

  print("Approximate parameter counts")
  for cfg in dense:
    print(f"{cfg.name}: total={fmt(dense_params(cfg))}")
  total, active = moe_params(moe)
  print(f"{moe.name}: total={fmt(total)}, active_per_token={fmt(active)}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())


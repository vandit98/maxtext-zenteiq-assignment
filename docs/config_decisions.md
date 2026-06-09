# Config decisions

## Dense Qwen base

The base dense run uses MaxText's built-in `model_name=qwen3-0.6b` config. I did not rewrite the architecture fields for this run because the assignment asks to start from Qwen 0.6B from MaxText config.

Relevant built-in dimensions from MaxText v0.2.2:

| Field | Value |
| --- | ---: |
| `base_emb_dim` | 1024 |
| `base_num_query_heads` | 16 |
| `base_num_kv_heads` | 8 |
| `head_dim` | 128 |
| `base_mlp_dim` | 3072 |
| `base_num_decoder_layers` | 28 |
| `vocab_size` | 151936 |

Approximate dense parameter count from `scripts/estimate_params.py`: 0.60B.

## Dense Qwen scaled model

The assignment note says to scale Qwen 0.6B to 1B and submit logs. The next built-in MaxText Qwen config is `qwen3-1.7b`, but that is a much larger jump for Colab. I instead created a custom Qwen3-shaped config around 1B parameters:

| Field | 0.6B base | scaled config | Reason |
| --- | ---: | ---: | --- |
| `base_emb_dim` | 1024 | 1536 | Wider hidden state raises model capacity while remaining single-device feasible. |
| `base_num_query_heads` | 16 | 12 | Keeps `num_query_heads * head_dim = emb_dim` for the custom width. |
| `base_num_kv_heads` | 8 | 6 | Maintains the same 2:1 Q:KV grouping ratio. |
| `head_dim` | 128 | 128 | Keeps attention head math aligned with Qwen defaults. |
| `base_mlp_dim` | 3072 | 4608 | Keeps MLP expansion at 3x hidden width. |
| `base_num_decoder_layers` | 28 | 28 | Keeps depth unchanged so the scale change is mainly width. |
| `vocab_size` | 151936 | 151936 | Same tokenizer/vocab family. |

Approximate parameter count: 1.03B. This is close to the requested 1B target without using the larger built-in 1.7B config.

## DeepSeek MoE under 1B

The MoE config keeps the DeepSeek decoder block and MLA attention style, but scales the model down heavily:

| Field | Value | Purpose |
| --- | ---: | --- |
| `base_emb_dim` | 1024 | Moderate hidden size for Colab. |
| `base_num_decoder_layers` | 8 | Keeps compile/runtime bounded. |
| `first_num_dense_layers` | 1 | Preserves a dense warmup layer before MoE layers. |
| `num_experts` | 8 | Total routed experts in each MoE layer. |
| `num_experts_per_tok` | 2 | Top-k routed experts active per token. |
| `shared_experts` | 1 | One always-active expert path. |
| `base_moe_mlp_dim` | 512 | Small expert MLP width to keep total params under 1B. |
| `sparse_matmul` | false | Uses portable dropless dense MoE path across CPU/GPU/TPU Colab. |

Approximate MoE parameter count from `scripts/estimate_params.py`: about 0.40B total, with about 0.33B active per token under the estimator's active-parameter accounting. The important MoE distinction is that total parameters include all experts, but each token only activates `num_experts_per_tok + shared_experts` experts in MoE layers.

## Backend interpretation expectations

CPU should be slowest because it lacks the high-throughput matrix units and memory bandwidth that JAX/XLA can use on accelerators. GPU should be much faster on dense matmuls and may benefit from CUDA kernels, though the exact Colab GPU SKU matters. TPU should usually be strong for BF16 matmuls and XLA-compiled workloads, especially after compile/warmup, but small batch/sequence settings and single-host overhead can limit utilization.

The scaled dense model should have higher step time and higher theoretical FLOPs than Qwen 0.6B. Tokens/sec will usually drop, while per-device TFLOP/s may rise if the larger matrices use accelerator hardware more efficiently.

The MoE model can have fewer active parameters per token than its total parameter count suggests, but the portable dense MoE path used here may still do extra masked/dense work compared with optimized sparse expert kernels. That is part of what the Task 3 interpretation should call out after the actual logs are collected.

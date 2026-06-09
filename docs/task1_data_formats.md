# Task 1: MaxText data input formats

MaxText separates the model/training loop from the data loader through `dataset_type`. For the assignment runs I use `dataset_type=synthetic`, because the dense and MoE tasks explicitly ask for synthetic data. The real dataset pipelines in the v0.2.2 docs are `grain`, `hf`, and `tfds`.

## Supported options

| `dataset_type` | Main file/data formats | Strengths | Tradeoffs |
| --- | --- | --- | --- |
| `synthetic` | Generated token batches, no external dataset | Best for hardware/model smoke tests and benchmarking because it removes input pipeline bottlenecks | Not meaningful for model quality; loss is only a systems/debug signal |
| `grain` | ArrayRecord, Parquet, TFRecord | Recommended for deterministic and preemption-resilient training. ArrayRecord gives random access and global shuffle. Parquet can be performant with hierarchical shuffle. | Requires data conversion or prepared files. For sequential formats, sharding/file-count details matter on multi-host jobs. |
| `hf` | Hugging Face Hub datasets, plus local/cloud JSON, Parquet, Arrow, CSV, TXT | Easiest path for experiments because it can stream common datasets and supports many formats | Hugging Face Hub streaming can limit scalability; preemption determinism is weaker than Grain. |
| `tfds` | TFRecord datasets from TensorFlow Datasets | Performant and common for C4-style pretraining examples | Only supports TFRecord and is non-deterministic across preemptions. |

## Practical interpretation

For training quality runs, I would prefer `grain` with ArrayRecord if the dataset is large and the run may be preempted. The reason is reproducibility: Grain stores enough iterator state to resume the same data order after a checkpoint, and ArrayRecord supports random access/global shuffle. That matters for long LLM pretraining where repeated or skipped examples can change convergence.

For a quick prototype or a data source already on Hugging Face, `hf` is the lowest-friction choice. It is useful for validating tokenizer and model wiring, but I would not choose it first for a serious multi-host run unless the data is staged in a scalable storage path.

For TFDS, the main advantage is a proven TFRecord path and established examples like C4. The limitation is format flexibility and weaker restart determinism.

For this assignment, `synthetic` is the correct setting because the requested comparison is about MaxText training behavior across CPU, GPU, and TPU, not dataset quality. Synthetic data keeps all three backends comparable by avoiding external data download, tokenization, and input pipeline variance.

## Sources checked

- MaxText v0.2.2 data pipeline guide: https://maxtext.readthedocs.io/en/maxtext-v0.2.2/guides/data_input_pipeline.html
- MaxText v0.2.2 Grain guide: https://maxtext.readthedocs.io/en/maxtext-v0.2.2/guides/data_input_pipeline/data_input_grain.html
- MaxText v0.2.2 pretraining guide: https://maxtext.readthedocs.io/en/maxtext-v0.2.2/tutorials/pretraining.html
- MaxText v0.2.2 `base.yml` says `dataset_type` must be `synthetic`, `hf`, `grain`, or `tfds`.


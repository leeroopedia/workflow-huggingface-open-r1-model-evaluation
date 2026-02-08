# Open R1 Model Evaluation

> Evaluate reasoning language models on standard benchmarks (AIME, MATH-500, GPQA, LiveCodeBench) using LightEval with a vLLM backend, matching DeepSeek-R1 evaluation methodology.

## Overview

### What is this?

A ready-to-use evaluation pipeline that benchmarks trained language models on the same reasoning tasks used to assess DeepSeek-R1. It generates multiple responses per problem, scores them against ground truth, and computes pass@1 accuracy — giving you a direct, comparable measure of model quality.

### Why use this?

Setting up reproducible LLM evaluation is tedious: you need the right benchmark configurations, sampling parameters, parallelism strategy, and result formatting to get numbers that are comparable across models. This workflow packages all of that into a single command, using the exact same settings as the DeepSeek-R1 evaluation (temperature 0.6, top-p 0.95, 32K context) so your results are directly comparable to published baselines.

### When to use this?

Use this workflow when you need to measure a model's reasoning ability after training (SFT or GRPO) or when comparing models against DeepSeek-R1 baselines.

**Example use cases:**
- Evaluate a fine-tuned model after SFT distillation or GRPO training
- Compare reasoning ability across model sizes (1.5B, 7B, 32B, 70B)
- Track training progress with per-checkpoint evaluation
- Reproduce DeepSeek-R1 benchmark results for verification

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (1+ GPUs; tensor parallelism for 32B+ models)
- ~16 GB GPU memory for 7B models, ~80 GB for 32B+ models

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-open-r1-model-evaluation.git
cd workflow-huggingface-open-r1-model-evaluation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Evaluate DeepSeek-R1-Distill-Qwen-1.5B on MATH-500
python scripts/run_evaluation.py \
    --model_name deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
    --benchmarks math_500

# List all available benchmarks
python scripts/run_evaluation.py --list_benchmarks
```

---

## Project Structure

```
workflow-huggingface-open-r1-model-evaluation/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                 # Default evaluation settings
│   └── benchmarks/                  # Per-benchmark config presets
│       ├── math_500.yaml
│       ├── aime24.yaml
│       └── full_suite.yaml
├── src/
│   ├── __init__.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── benchmarks.py            # Benchmark registry and task formatting
│   │   ├── runner.py                # Local CLI and Slurm job execution
│   │   └── results.py               # Result upload to HuggingFace Hub
│   └── utils/
│       ├── __init__.py
│       ├── hub.py                   # Model size detection, GPU count computation
│       └── parallelism.py           # Tensor-parallel size calculation
├── scripts/
│   ├── run_evaluation.py            # Main entry point (local execution)
│   ├── run_benchmarks_slurm.py      # Slurm-based batch submission
│   ├── upload_results.py            # Push results to Hub
│   └── get_tensor_parallel_size.py  # TP sizing utility
└── tests/
    ├── __init__.py
    ├── test_benchmarks.py
    ├── test_hub.py
    └── test_parallelism.py
```

**Why this structure?** This is an evaluation/benchmarking workflow, so the code is organized around the evaluation lifecycle: benchmark registration (`evaluation/benchmarks.py`), job execution (`evaluation/runner.py`), and result analysis (`evaluation/results.py`). Hardware-specific utilities (GPU sizing, model inspection) live in `utils/` since they're shared concerns. Config presets in `config/benchmarks/` let users quickly run standard evaluations without memorizing parameters.

---

## Configuration

Evaluation behavior is controlled via CLI arguments. Config YAML files in `config/` document recommended settings for reference.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_name` | HuggingFace model ID or local path | `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` |
| `--model_revision` | Model revision / branch | `main` |
| `--benchmarks` | Benchmark names or `all` | *(required)* |
| `--temperature` | Sampling temperature | `0.6` |
| `--top_p` | Top-p sampling threshold | `0.95` |
| `--max_model_length` | Maximum context length | `32768` |
| `--max_new_tokens` | Maximum generation tokens | `32768` |
| `--tensor_parallel` | Enable tensor parallelism | `false` |
| `--num_gpus` | GPUs for tensor parallelism | `1` |
| `--data_parallel_size` | Data-parallel replicas | `1` |
| `--gpu_memory_utilization` | vLLM GPU memory fraction | `0.8` |

### Available Benchmarks

| Benchmark | Description | Recommended Responses/Query |
|-----------|-------------|----------------------------|
| `math_500` | MATH-500 general mathematics | 4 |
| `aime24` | AIME 2024 competition math | 64 |
| `aime25` | AIME 2025 competition math | 64 |
| `gpqa` | GPQA Diamond graduate-level science | 8 |
| `lcb` | LiveCodeBench code generation | 16 |
| `lcb_v4` | LiveCodeBench v4 code generation | 16 |

---

## Detailed Usage

### Step-by-Step Guide

**1. Choose benchmarks** based on what you want to measure:
```bash
# Math reasoning only
python scripts/run_evaluation.py --model_name my-model --benchmarks math_500 aime24

# Full suite
python scripts/run_evaluation.py --model_name my-model --benchmarks all
```

**2. Configure parallelism** based on model size:
```bash
# Small models (1.5B-7B): single GPU
python scripts/run_evaluation.py --model_name my-7b-model --benchmarks math_500

# Medium models: data parallelism for throughput
python scripts/run_evaluation.py --model_name my-7b-model \
    --benchmarks all --data_parallel_size 4

# Large models (32B+): tensor parallelism across GPUs
python scripts/run_evaluation.py --model_name my-32b-model \
    --benchmarks math_500 --tensor_parallel --num_gpus 4
```

**3. Check tensor-parallel sizing** for your model:
```bash
python scripts/get_tensor_parallel_size.py --model_name my-32b-model --default_tp 8
```

**4. Upload results** to the HuggingFace Hub:
```bash
python scripts/upload_results.py \
    --data_files data/evals/results.parquet \
    --hub_repo_id my-org/eval-results \
    --config_name my-model-math500
```

### Slurm Cluster Execution

For Slurm-based batch submission (requires `slurm/evaluate.slurm` script):

```bash
python scripts/run_benchmarks_slurm.py \
    --model_id my-org/my-model \
    --benchmarks all
```

### Custom Benchmarks

Register additional benchmarks programmatically:

```python
from src.evaluation.benchmarks import LIGHTEVAL_TASKS, register_lighteval_task

register_lighteval_task(LIGHTEVAL_TASKS, "lighteval", "my_bench", "my_task_name", num_fewshot=0)
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The project uses standard Python conventions with type hints on all function signatures. Lint with:

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## References

- [Open R1 Repository](https://github.com/huggingface/open-r1) — Original implementation
- [LightEval](https://github.com/huggingface/lighteval) — Evaluation framework
- [vLLM](https://docs.vllm.ai) — High-throughput inference engine
- [DeepSeek-R1 Paper](https://arxiv.org/abs/2501.12948) — Evaluation methodology reference

---

## License

Apache License 2.0 — see the [Open R1 repository](https://github.com/huggingface/open-r1) for the original license.

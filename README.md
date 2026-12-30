```text
                                          ████  ████
                                         ░░███ ░░███
 ████████    ██████   ████████    ██████  ░███  ░███  █████████████
░░███░░███  ░░░░░███ ░░███░░███  ███░░███ ░███  ░███ ░░███░░███░░███
 ░███ ░███   ███████  ░███ ░███ ░███ ░███ ░███  ░███  ░███ ░███ ░███
 ░███ ░███  ███░░███  ░███ ░███ ░███ ░███ ░███  ░███  ░███ ░███ ░███
 ████ █████░░████████ ████ █████░░██████  █████ █████ █████░███ █████
░░░░ ░░░░░  ░░░░░░░░ ░░░░ ░░░░░  ░░░░░░  ░░░░░ ░░░░░ ░░░░░ ░░░ ░░░░░
```

# nanoLLM

Train a language model on your own text, teach it how to answer questions with example conversations, and check what it learned.

**[Get started](docs/README.md#install)** with a small example that runs on a CPU. It creates its own examples, trains a tiny model, and reloads it for a second round of training.

## Vietnamese datasets

| What you want to do | Dataset |
| --- | --- |
| Teach the model Vietnamese from documents | [Open Vietnamese Pretrain](https://huggingface.co/datasets/hkab/open-vietnamese-pretrain) |
| Teach it to follow instructions and hold a conversation | [Open Vietnamese SFT](https://huggingface.co/datasets/hkab/open-vietnamese-sft) |
| Check its answers on Vietnamese tasks | [nanoLLM CORE](https://huggingface.co/datasets/hkab/nanollm-core) |

[Train with these datasets](docs/README.md#train-qwen-on-vietnamese-data) or [prepare your own files](bash/pretokenize/README.md).

## Speed baseline

We trained each model on the same Vietnamese documents using **one NVIDIA H100 80 GB** with PyTorch 2.9.1, CUDA 12.8, and BF16 precision. Each update processed 4,096 tokens. We timed 50 updates after 10 warmup steps.

| Model | Total parameters | Active per token | Tokens/s |
| --- | ---: | ---: | ---: |
| [Qwen3.5 0.8B](bash/pretrain/qwen/pretrain.sh) | 1.007B | 1.007B | 8,692 |
| [Qwen-MA](bash/pretrain/qwen-ma/pretrain.sh) | 1.035B | 1.035B | 5,116 |
| [Ling 3.0 Tiny](bash/pretrain/ling/pretrain.sh) | 7.893B | 1.382B | 1,285 |
| [Ling-MA](bash/pretrain/ling-ma/pretrain.sh) | 8.216B | 1.704B | 1,182 |
| [Inkling 2](bash/pretrain/inkling2/pretrain.sh) | 2.594B | 0.569B | 6,102 |

**B** means billion. Total counts all weights in the training model. Active estimates how many belong to the parts used for one token, including both vocabulary tables. A token is a piece of text, and each model can split words differently.

Qwen’s 0.8B checkpoint grows to 1.007B because the trainer separates its input and output weights. Inkling reuses layers, so its active count understates the work per token. [See exact counts and calculations](docs/baseline.md#parameter-counts).

**Use a coding agent to make training faster.** Give it the benchmark and a concrete goal.

> Find the slowest part of training. Change one thing, run the same benchmark again, and show me the speed difference. Check that the tests still pass.

[Repeat the benchmark](docs/baseline.md) · [Find slow operations](docs/base-training-performance.md) · [Explore all training stages](bash/README.md)

## Citation

If you use nanoLLM in your work, please cite the software and any datasets you used.

```bibtex
@software{hkab2026nanollm,
  author = {{HKAB}},
  title  = {{nanoLLM}},
  year   = {2026},
  url    = {https://github.com/HKAB/nanollm}
}
```

[Dataset citations](docs/citations.md) · [MIT license](LICENSE)

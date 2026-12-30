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

Tokens are pieces of text, often a word or part of one. We measured 50 training steps per stage on one NVIDIA H100 after 10 warmup steps.

| Stage | Tokens per second |
| --- | ---: |
| Learning from documents (pretraining) | 8,596 |
| Learning from conversations (fine-tuning) | 8,862 |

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

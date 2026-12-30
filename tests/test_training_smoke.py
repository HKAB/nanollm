"""Offline CPU check of both packers and the base-to-SFT checkpoint handoff."""

import json
import os
from pathlib import Path
import subprocess
import sys

from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from nanollm.models.qwen import Qwen3_5Model, Qwen3_5ModelConfig
from nanollm.models.registry import map_hf_config


def test_training_from_local_files(tmp_path):
    # Full attention only so this test does not depend on CUDA FLA kernels.
    config = dict(
        architectures=["Qwen3_5ForConditionalGeneration"], vocab_size=32,
        max_position_embeddings=64, hidden_size=16, num_attention_heads=2,
        num_hidden_layers=2, intermediate_size=32, head_dim=8, num_key_value_heads=1,
        layer_types=["full_attention"] * 2,
    )
    model = Qwen3_5Model(Qwen3_5ModelConfig(**map_hf_config(config, "qwen3_5")))
    model.init_weights()
    snapshot = tmp_path / "qwen"
    snapshot.mkdir()
    (snapshot / "config.json").write_text(json.dumps(config))
    save_file(model.state_dict(), str(snapshot / "model.safetensors"))
    vocab = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "unk", "Hello", "user", "assistant"]
    tokenizer = Tokenizer(models.WordLevel({v: i for i, v in enumerate(vocab)}, unk_token="unk"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token=vocab[2], bos_token=vocab[0],
        additional_special_tokens=[vocab[1]],
    ).save_pretrained(snapshot)

    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HOME=str(tmp_path / "hf"),
               NANOLLM_CACHE_DIR=str(tmp_path), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               NANOLLM_DTYPE="float32", TORCH_COMPILE_DISABLE="1")

    def run(module, *args):
        result = subprocess.run(
            [sys.executable, "-m", f"scripts.{module}", *args],
            cwd=Path(__file__).resolve().parents[1], env=env, text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120,
        )
        assert result.returncode == 0, result.stdout
        return result.stdout

    examples = {
        "pretrain": {"text": "Hello " * 64},
        "sft": {"messages": [{"role": role, "content": "Hello"} for role in ("user", "assistant")]},
    }
    for mode, example in examples.items():
        for i in range(2):
            (tmp_path / f"{mode}{i}.jsonl").write_text((json.dumps(example) + "\n") * 4)
        run("pretokenize", "--mode", mode, "--input-dir", tmp_path / f"{mode}*.jsonl",
            "--tokenizer", snapshot, "--output-dir", tmp_path / mode, "--cpu-count", "1",
            "--chunk-size", "32", "--seq-len", "33")

    common = ["--run", "dummy", "--model-tag", "tiny", "--device-type", "cpu", "--no-compile",
              "--num-iterations", "1", "--device-batch-size", "1", "--total-batch-size", "32",
              "--max-seq-len", "32", "--eval-every", "-1", "--sample-every", "-1"]
    base = run("base_train", *common, "--pretrained-model-path", snapshot,
               "--dataset-root", tmp_path / "pretrain", "--core-metric-every", "-1")
    sft = run("chat_sft", *common, "--dataset-root", tmp_path / "sft",
              "--direct-core-every", "-1", "--chatcore-every", "-1")
    for log in (base, sft):
        assert "Full attention backend: PyTorch SDPA" in log
        assert "step 00001/" in log
    assert "Loaded optimizer state" in sft
    assert "Min val loss: inf" not in sft
    assert (tmp_path / "chatsft_checkpoints/step_00001/model_000001.pt").is_file()

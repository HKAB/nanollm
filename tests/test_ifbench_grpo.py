import json
import sys
from dataclasses import asdict

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from nanollm.tokenizers.gemma4_tokenizer import Gemma4Tokenizer, TurnStops
from tasks.rl.ifbench import IFBench


def write_split(root, split, ids):
    row = {"prompt": "Xin chào", "instruction_id_list": ids, "kwargs": [{} for _ in ids]}
    (root / f"{split}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")


@pytest.mark.parametrize("shaped", [False, True])
def test_reward_depends_only_on_requested_constraints(tmp_path, shaped):
    pytest.importorskip("ifbench.instructions_registry")
    write_split(tmp_path, "train", ["punctuation:no_comma"])
    task = IFBench(tmp_path, "train", shaped=shaped)
    texts = ["Đúng", "Dạ đúng", "- Đúng", "Đúng\nnhé", "Dạ, đúng"]
    assert task.group_rewards(task[0], texts) == [1, 1, 1, 1, 0]


def test_strict_and_shaped_ifbench(tmp_path):
    pytest.importorskip("ifbench.instructions_registry")
    write_split(tmp_path, "train", ["detectable_format:json_format", "punctuation:no_comma"])
    task = IFBench(tmp_path, "train", shaped=True)
    row = task[0]
    assert task.score(row, " ") == 0
    assert task.score(row, "[1,2]") == 0.5
    assert task.score(row, "**{}**", shaped=True) == pytest.approx(0.575)
    assert not task.evaluate(row, "**{}**")
    assert task.evaluate(row, "{}")
    assert task.group_rewards(row, ["{}", "{\n}"]) == [1, 1]


def tiny_tokenizer():
    tokens = ["<unk>", "<bos>", "<eos>", "<|turn>", "<turn|>", "user", "model", "{}", "[]", ","]
    tokens += [str(i) for i in range(12)] + list("abcdefghij")
    tokenizer = Tokenizer(models.WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(tokens[:5])
    return Gemma4Tokenizer(tokenizer)


def test_ma_generation_prefix_and_stop():
    tokenizer = tiny_tokenizer()
    row = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": ""}]}
    assert tokenizer.render_for_completion(row) == [1, 3, 5, 22, 4, 3, 6]
    assert TurnStops(tokenizer).get_eos_token_ids() == {2, 4}
    assert tokenizer.get_eos_token_ids() == {2}


@pytest.mark.parametrize("limit, updates", [(1, 0), (16, 2)])
def test_ifbench_nanovllm_step(tmp_path, monkeypatch, capsys, limit, updates):
    pytest.importorskip("ifbench.instructions_registry")
    from nanollm.checkpoint_manager import load_model, save_checkpoint
    from nanollm.models.qwen import Qwen3_5ModelConfig, Qwen3_5Model
    from scripts import chat_rl_grpo

    monkeypatch.setenv("NANOLLM_CACHE_DIR", str(tmp_path))
    torch.manual_seed(12)
    config = Qwen3_5ModelConfig(
        vocab_size=32, context_length=64, emb_dim=16, n_heads=2, n_layers=2, hidden_dim=32,
        head_dim=8, n_kv_groups=1, layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
        linear_value_head_dim=8, architectures=["QwenMaForCausalLM"],
    )
    model = Qwen3_5Model(config).float().eval()
    model.init_weights()
    save_checkpoint(tmp_path / "chatopd_checkpoints" / "tiny", 1, model.state_dict(), None,
                    {"model_config": asdict(config)}, tokenizer=tiny_tokenizer())
    for split in ("train", "val"):
        write_split(tmp_path, split, ["punctuation:no_comma"])
    monkeypatch.setattr(sys, "argv", [
        "grpo", "--task", "ifbench", "--dataset-root", str(tmp_path), "--device-type", "cpu",
        "--model-source", "opd", "--model-tag", "tiny", "--save-tag", "smoke",
        "--rollout-prompts", "1", "--num-samples", "16", "--max-new-tokens", str(limit),
        "--device-batch-size", "2", "--minibatch-size", "8", "--eval-every", "1", "--lr", "1e-3",
    ])
    chat_rl_grpo.main()
    summary = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("Round 1/"))
    assert "truncated:" in summary and f"updates: {updates}" in summary
    if limit == 1:
        # One-token answers either run out of room or immediately emit a stop.
        assert "| reward: 0.0000 |" in summary
        assert "finished pass: 0.0%" in summary and "trained: 0/16" in summary
        assert "truncated score: 0.0000" not in summary
    else:
        assert "trained: 16/16" in summary
        assert float(summary.split("ref KL: ")[1].split()[0]) > 0
    assert "prompts/s | ETA 0:00:00" in summary
    updated, _, meta = load_model("rl", torch.device("cpu"), phase="eval", model_tag="smoke")
    assert meta["user_config"]["kl_beta"] == 0.01
    assert meta["step"] == 1 and meta["user_config"]["ratio_level"] == "token"
    assert torch.isfinite(updated.lm_head.weight).all()
    assert torch.equal(updated.lm_head.weight, model.lm_head.weight) == (updates == 0)

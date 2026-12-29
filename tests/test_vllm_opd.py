import math
import sys

import pytest
import torch

from nanollm.opd.vllm import VLLMTeacher, parse_scores, sparse_jsd


def test_grouped_jsd_gradient():
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 1.0]], requires_grad=True)
    ids = torch.tensor([1, 2])
    scores = torch.tensor(
        [[1, math.log(0.6), math.log(0.6)], [1, math.log(0.5), math.log(0.2)]], requires_grad=True
    )
    actual = sparse_jsd(logits, ids, scores)
    p = logits.softmax(-1)
    expected = []
    for a, b in [
        (torch.stack([p[0, 1], p[0, [0, 2, 3]].sum()]), torch.tensor([0.6, 0.4])),
        (torch.stack([p[1, 1], p[1, 2], p[1, [0, 3]].sum()]), torch.tensor([0.5, 0.2, 0.3])),
    ]:
        m = (a + b) / 2
        expected.append(((a * (a / m).log()).sum() + (b * (b / m).log()).sum()) / 2)
    ref = torch.stack(expected)
    torch.testing.assert_close(actual, ref)
    actual.sum().backward()
    torch.testing.assert_close(logits.grad, torch.autograd.grad(ref.sum(), logits)[0])
    assert scores.grad is None


def response(prompts):
    def row(token):
        return {str(token): {"logprob": -5.0}, "1": {"logprob": -0.5}}

    return {
        "choices": [
            {"index": i, "prompt_logprobs": [None] + [row(t) for t in p[1:]]}
            for i, p in reversed(list(enumerate(prompts)))
        ]
    }


def test_score_alignment(monkeypatch):
    teacher = VLLMTeacher("http://teacher:8000/v1/", "gemma", 32)
    calls = []

    def post(url, json, **kwargs):
        assert url == "http://teacher:8000/v1/completions"
        assert json["add_special_tokens"] is False and json["prompt_logprobs"] == 4
        calls.append(json["prompt"])

        class Reply:
            status_code = 200

        reply = Reply()
        reply.json = lambda: response(json["prompt"])
        return reply

    monkeypatch.setattr(teacher.session, "post", post)
    rows = teacher.score([([9, 8], [2, 1]), ([6], [1]), ([8, 2, 9], [7])], 2)
    assert calls == [[[9, 8, 2, 1], [6, 1]], [[8, 2, 9, 7]]]
    assert rows == [[(1, -0.5, -5.0), (1, -0.5, -0.5)], [(1, -0.5, -0.5)], [(1, -0.5, -5.0)]]


@pytest.mark.parametrize("scores", [[None], [None, {}], [None, {"2": {"logprob": float("nan")}}]])
def test_reject_bad_scores(scores):
    with pytest.raises(ValueError):
        parse_scores([{"index": 0, "prompt_logprobs": scores}], [([1], [2])], 32)


class Tokenizer:
    @property
    def tokenizer(self):
        return self

    def __len__(self):
        return 32

    def get_vocab(self):
        return {str(i): i for i in range(32)}

    def get_eos_token_ids(self):
        return {31}

    def get_pad_token_id(self):
        return 0

    def token_to_id(self, text):
        return {"<bos>": 3, "<turn|>": 30, "<channel|>": 29}[text]

    def encode(self, text, add_special_tokens=False):
        return [4, 5] if text.startswith("teacher") else [6]

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        return "teacher" + messages[0]["content"]


@pytest.mark.parametrize("objective", ["sparse-jsd", "sampled", "replay"])
def test_remote_step(monkeypatch, tmp_path, objective):
    import datasets
    from transformers import AutoTokenizer

    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    from nanollm.models import qwen
    from scripts import chat_opd

    cfg = qwen.Qwen3_5ModelConfig(
        vocab_size=32,
        context_length=32,
        emb_dim=16,
        n_heads=2,
        n_layers=2,
        hidden_dim=32,
        head_dim=8,
        qk_norm=True,
        n_kv_groups=1,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
    )
    model = qwen.Qwen3_5Model(cfg).float().eval()
    model.init_weights()
    initial = model.lm_head.weight.detach().clone()
    tok = Tokenizer()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: tok)
    monkeypatch.setattr(chat_opd, "load_native_model", lambda *a, **kw: (model, tok, {}))
    calls = []

    def post(self, route, body):
        if route == "/tokenize":
            return {"tokens": [6]}
        assert all(p[:2] == [4, 5] for p in body["prompt"])
        calls.append(len(body["prompt"]))
        return response(body["prompt"])

    monkeypatch.setattr(VLLMTeacher, "post", post)
    path = tmp_path / "train.jsonl"
    path.write_text('{"prompt":"hi"}\n{"prompt":"xin chào"}\n')
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "opd",
            "--teacher-vllm-url",
            "http://teacher",
            "--teacher-tokenizer",
            "fake",
            "--prompt-file",
            str(path),
            "--max-steps",
            "1",
            "--device-type",
            "cpu",
            "--rollout-prompts",
            "2",
            "--max-new-tokens",
            "3",
            "--device-batch-size",
            "2",
            "--num-samples",
            "2",
            "--objective",
            objective,
        ],
    )
    if objective == "replay":
        path.write_text('{"messages":[{"role":"user","content":"math"}]}\n' * 2)
        sys.argv[-1] = "sparse-jsd"
        sys.argv.extend(["--prompt-column", "messages", "--gradient-checkpointing"])
    chat_opd.main()
    assert calls == [1, 4]
    assert torch.isfinite(model.lm_head.weight).all()
    assert not torch.equal(initial, model.lm_head.weight)

import pytest
import torch
import torch.distributed as dist

from nanollm.sft.core import direct_prompt, evaluate_direct
from nanollm.sft.training import (
    backward_update,
    finish_update,
    synthetic_batch,
    update_batches,
)


class SimpleLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, x, y, loss_reduction, **kwargs):
        assert loss_reduction == "sum"
        return ((self.weight * x - y)[y != -1] ** 2).sum()


def test_reused_buffers_and_accumulation():
    def loader():
        a = torch.tensor([1.0, 2.0])
        yield a, torch.tensor([0, -1])
        a.fill_(3)
        yield a, torch.tensor([1, 0])

    model = SimpleLoss()
    batches = update_batches(loader(), 2)
    loss, count = backward_update(model, batches)
    assert count == 3
    assert loss.item() == pytest.approx((0.25 + 0.25 + 2.25) / 3)
    assert model.weight.grad.item() == pytest.approx((1 + 3 + 9) / 3)
    finish_update(model, torch.optim.SGD(model.parameters(), lr=0.1))
    assert model.weight.item() == pytest.approx(0.4)
    with pytest.raises(ValueError, match="No supervised"):
        backward_update(model, [(torch.zeros(1), torch.tensor([-1]), None, None)])


def worker(rank, path):
    dist.init_process_group("gloo", init_method="file://" + path, rank=rank, world_size=2)
    try:
        model = SimpleLoss()
        batch = (torch.ones(3), torch.tensor([0, -1, -1] if rank == 0 else [1, 1, 1]), None, None)
        loss, count = backward_update(model, [batch])
        assert count == 4 and loss.item() == 0.25
        grad = model.weight.grad
        dist.all_reduce(grad)
        assert grad.item() / 2 == pytest.approx(-0.5)
    finally:
        dist.destroy_process_group()


def test_distributed_weighting(tmp_path):
    torch.multiprocessing.spawn(worker, args=(str(tmp_path / "store"),), nprocs=2)


def test_synthetic_boundaries():
    x, y, cu, pos = synthetic_batch(2, 8, 4, 100, "cpu")
    assert x.shape == y.shape == (2, 8)
    assert cu.tolist() == [0, 4, 8, 12, 16]
    assert pos[1].tolist() == [0, 1, 2, 3] * 2
    assert (y[:, 3::4] == -1).all()


class Text:
    def token_to_id(self, text):
        return {"<bos>": 1, "<turn|>": 2}[text]

    def encode(self, text):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))

    def get_eos_token_ids(self):
        return {3}


class Answers(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = iter([[65, 66, 65, 65, 97, 32], [2, 2, 46, 32, 65], [32, 3], [32], [32]])

    def forward(self, tokens, cu_seqlens, position_ids, logit_positions):
        assert (position_ids[0, cu_seqlens[:-1].long()] == 0).all()
        assert torch.equal(logit_positions, cu_seqlens[1:] - 1)
        out = next(self.calls)
        assert len(out) == len(logit_positions)
        return torch.nn.functional.one_hot(torch.tensor(out)[:, None], 128).float()


def test_exact_match_requires_whole_terminated_answer():
    tok = Text()
    item = direct_prompt(tok, {"query": "Câu hỏi", "choices": ["một", "hai"], "gold": 0})
    text = tok.decode(item[0][1:])
    assert "A. một\nB. hai" in text and "<|think|>" not in text
    assert text.endswith("<turn|>\n<|turn>model\n")
    model = Answers()
    metrics = evaluate_direct(model, tok, {"demo": [item] * 6}, "cpu", 8, 4096)
    # 'A', 'B', 'A.', unterminated 'A   ', 'a', ' A'
    assert metrics["macro"] == pytest.approx(2 / 6)
    assert metrics["valid_format"] == 0.5
    assert model.training

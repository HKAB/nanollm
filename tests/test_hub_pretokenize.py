import sys

import datasets
import huggingface_hub
import orjson
import pytest

from scripts import pretokenize as pt


@pytest.mark.parametrize("mode", ["pretrain", "sft"])
def test_hub_staging_and_resume(tmp_path, monkeypatch, mode):
    messages = [{"role": "user", "content": "Xin chào"}, {"role": "assistant", "content": "Chào!"}]
    doc = {"text": "Xin chào"} if mode == "pretrain" else {"messages": messages}
    repo = f"hkab/open-vietnamese-{mode}"
    monkeypatch.setattr(sys, "argv", ["pretokenize", "--mode", mode, "--tokenizer", "test",
                        "--output-dir", str(tmp_path), "--hf-limit", "1", "--input-dir",
                        f"https://huggingface.co/datasets/{repo}/"])
    monkeypatch.setattr(huggingface_hub, "dataset_info", lambda *a, **kw: type("Info", (), {"sha": "pin"}))
    monkeypatch.setattr(datasets, "get_dataset_config_names", lambda *a, **kw: ["a", "b"])
    calls = []

    def load(name, config, **kwargs):
        assert name == repo
        assert kwargs == dict(split="train", revision="pin", streaming=True)
        calls.append(config)
        yield dict(doc, metadata="ignored")
        pytest.fail("row limit exceeded")

    monkeypatch.setattr(datasets, "load_dataset", load)
    args = pt.parse_args()
    paths = pt.input_files(args)
    assert len(paths) == 2
    for path in paths:
        assert list(pt.eligible_rows(path, 0, 10000, ())) == [doc]
    assert pt.input_files(args) == paths
    assert calls == ["a", "b"]
    args.hf_limit = 2
    with pytest.raises(ValueError, match="Hub input changed"):
        pt.input_files(args)


def test_chat_messages_match_sharegpt():
    messages = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hey"}]
    assert pt.sharegpt_to_messages({"messages": messages}) == messages
    assert pt.sharegpt_to_messages({"conversations": [
        {"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hey"}]}) == messages


def test_empty_sft_does_not_publish_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pretokenize", "--mode", "sft", "--tokenizer", "test",
                        "--input-dir", str(tmp_path), "--output-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="No SFT blocks produced"):
        pt.run_sft(pt.parse_args(), tmp_path / "state.db", [])
    assert not (tmp_path / "pretokenize_metadata.json").exists()

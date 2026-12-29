import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from scripts import prepare_sft as s


def pair(answer):
    return {
        "messages": [
            {"role": "user", "content": "Can you find my booking?"},
            {"role": "assistant", "content": answer},
        ]
    }


def test_parallel_xlam():
    text = '<tool_call>{"name":"get","arguments":{"id":12}}</tool_call>'
    row = pair(text + "\n" + text)
    row["chat_template_kwargs"] = {
        "xml_tools": [
            '<tools>[{"type":"function","function":{"name":"get","parameters":{"id":{"type":"int"}}}}]</tools>'
        ]
    }
    system, _, reply = s.convert(row, "xlam_traces_no_think")
    assert '"properties":{"id":{"type":"integer"}}' in system["content"]
    assert len(s.CALL.findall(reply["content"])) == 2
    assert json.loads(s.CALL.findall(reply["content"])[0])["arguments"] == {"id": 12}


def test_noisy_name_and_argument_types():
    row = pair(
        "<tool_call>\n<function=xắn_a-b.7>\n<parameter=id>\n0005\n</parameter>"
        "<parameter=ok>\ntrue\n</parameter></function></tool_call>"
    )
    row["tools"] = [
        {
            "function": {
                "name": "xắn_a-b.7",
                "parameters": {
                    "properties": {"id": {"type": "string"}, "ok": {"type": "boolean"}},
                    "required": ["id"],
                },
            }
        }
    ]
    reply = s.convert(row, "fc")[-1]["content"]
    assert json.loads(s.CALL.fullmatch(reply)[1]) == {
        "name": "xắn_a-b.7",
        "arguments": {"id": "0005", "ok": True},
    }
    row["tools"][0]["function"]["name"] = "other"
    with pytest.raises(ValueError, match="unknown_tool"):
        s.convert(row, "fc")


def test_reasoning():
    row = pair("<think>unfinished")
    row["chat_template_kwargs"] = {"enable_thinking": True}
    with pytest.raises(ValueError, match="incomplete_reasoning"):
        s.convert(row, s.OT)
    row["messages"][-1]["content"] = "<think>complete</think>Yes."
    assert s.convert(row, s.OT)[0]["content"] == "<|think|>"


def test_tool_loss():
    class Char:
        def token_to_id(self, token):
            return 0

        def encode(self, text, **kwargs):
            self.ids = list(map(ord, text))
            return self

    turns = [
        {"role": role, "content": value}
        for role, value in [
            ("system", "schema"),
            ("user", "question"),
            ("assistant", "call"),
            ("tool", "observation"),
            ("assistant", "answer"),
        ]
    ]
    ids, mask = s.render(turns, Char())
    assert "".join(chr(i) for i, m in zip(ids, mask) if m) == "call<turn|>answer<turn|>"


def test_budget_and_pack(tmp_path):
    assert s.allocate({"a": 1, "b": 1}, {"a": 2, "b": 40}, 20) == {"a": 2, "b": 18}
    with pytest.raises(ValueError):
        s.allocate({"a": 1}, {"a": 1}, 20)
    rows = np.array([(0, 0, 3, 1, 0, b"a"), (0, 3, 2, 1, 0, b"b")], dtype=s.INDEX)
    data = np.array([1, 2, 3 + s.FLAG, 1, 4 + s.FLAG], dtype=np.uint32)
    blocks = s.pack(rows, {0: data}, 6, 0)
    path = tmp_path / "test.parquet"
    assert s.write_shard(path, blocks) == 2
    assert pq.read_table(path).to_pylist() == [
        {"input_ids": [1, 4, 1, 2, 3, 0], "loss_mask": [0, 1, 0, 0, 1, 0], "seq_lens": [2, 3, 1]}
    ]


def test_random_best_fit_preserves_segments_and_is_seeded():
    lengths = [1, 2, 3, 4, 5, 6, 7, 8]
    ids = np.repeat(np.arange(1, 9, dtype=np.uint32), lengths)
    rows = np.array([(0, sum(lengths[:i]), n, 1, 0, b"x") for i, n in enumerate(lengths)], dtype=s.INDEX)

    def order(seed):
        blocks = s.pack(rows, {0: ids}, 10, 0, np.random.default_rng(seed))
        seen = []
        for words, segs in blocks:
            assert sum(segs) == 10
            for segment in np.split(words, np.cumsum(segs)[:-1]):
                assert len(set(segment)) == 1
                if segment[0]:
                    assert len(segment) == segment[0]
                    seen.append(int(segment[0]))
        assert sorted(seen) == list(range(1, 9))
        return seen

    assert order(10) == order(10)
    assert order(10) != order(11)

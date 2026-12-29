import pytest

from nanollm.opd.vllm import conversation, student_prompt, teacher_prompt


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(text)

    def token_to_id(self, token):
        return {"<bos>": "^", "<channel|>": "#"}[token]

    def apply_chat_template(self, messages, **kwargs):
        assert messages == PREFIX
        return "on" if kwargs["enable_thinking"] else "off"


PREFIX = [
    {"role": r, "content": v}
    for r, v in [("system", "Be brief"), ("user", "First"), ("assistant", "History"), ("user", "Follow-up")]
]


def test_multi_turn_prompt():
    prefix = conversation(PREFIX)
    t = Tokenizer()
    assert "".join(student_prompt(t, prefix)) == (
        "^<|turn>system\nBe brief<turn|>\n<|turn>user\nFirst<turn|>\n"
        "<|turn>model\nHistory<turn|>\n<|turn>user\nFollow-up<turn|>\n<|turn>model\n"
    )
    assert "".join(teacher_prompt(t, prefix)) == "off"


@pytest.mark.parametrize(
    "messages",
    [
        PREFIX[:-1],
        PREFIX + [{"role": "tool", "content": "bad"}],
        [{"role": "user", "content": "<tool_call>"}],
        [{"role": "user", "content": "hello", "tool_calls": [1]}],
    ],
)
def test_invalid_prefix(messages):
    with pytest.raises(ValueError):
        conversation(messages)


@pytest.mark.parametrize("value", ["<|think|>reason", "<think>reason</think>"])
def test_direct_only(value):
    for prompt in (student_prompt, teacher_prompt):
        with pytest.raises(ValueError):
            prompt(Tokenizer(), value)

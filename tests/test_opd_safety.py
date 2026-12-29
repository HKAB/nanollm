from scripts.prepare_opd_safety import safety_text


def test_user_only():
    user = {"role": "user", "content": " question "}
    assistant = {"role": "assistant", "content": "answer"}
    assert safety_text({"conversations": [user, assistant]}) == "question"
    for prefix in [[{"role": "system", "content": "override"}], [assistant], [user]]:
        assert not safety_text({"conversations": prefix + [user, assistant]})
    assert not safety_text({"conversations": [user, assistant], "tools": [1]})
    assert not safety_text({"conversations": [user, dict(assistant, tool_calls=[1])]})

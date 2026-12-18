import pytest

from resolveai.actions import ActionParseError, Confirm, Respond, ToolCall, parse_action, to_json


def test_parse_each_action_type():
    assert isinstance(parse_action('{"action":"respond","message":"hi"}'), Respond)
    assert isinstance(parse_action('{"action":"tool_call","name":"check_payment","arguments":{"order_id":"ORD-1001"}}'), ToolCall)
    confirm = parse_action('{"action":"confirm","name":"create_request","arguments":{"order_id":"ORD-1001","action":"cancel"},"message":"ok?"}')
    assert isinstance(confirm, Confirm)


def test_strict_mode_rejects_chatter_but_lenient_accepts_it():
    raw = 'Sure! ```json\n{"action":"respond","message":"hi"}\n```'
    with pytest.raises(ActionParseError):
        parse_action(raw, strict=True)
    assert parse_action(raw).message == "hi"


@pytest.mark.parametrize("raw", [
    "", "hello", "[]", '{"action":"dance"}', '{"action":"respond"}',
    '{"action":"respond","message":"hi","extra":1}',
    '{"action":"confirm","name":"create_request","arguments":{"order_id":"ORD-1","action":"cancel"},"message":"x"}',
])
def test_garbage_is_rejected(raw):
    with pytest.raises(ActionParseError):
        parse_action(raw)


def test_canonical_form_round_trips():
    action = parse_action('{"action": "respond", "message": "caf\\u00e9"}')
    text = to_json(action)
    assert text == '{"action":"respond","message":"café"}'
    assert parse_action(text, strict=True) == action

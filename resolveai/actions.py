"""The JSON the model is allowed to produce, and a parser for it."""
import json
import re
from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError

ORDER_ID_PATTERN = r"^ORD-\d{4}$"
ORDER_ID_SEARCH = re.compile(r"\bORD-\d{4}\b", re.IGNORECASE)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OrderArgs(_Strict):
    order_id: str = Field(pattern=ORDER_ID_PATTERN)


class EligibilityArgs(OrderArgs):
    action: Literal["cancel", "replace", "refund"]


class CreateRequestArgs(EligibilityArgs):
    pass


class EscalateArgs(_Strict):
    issue_summary: str = Field(min_length=5, max_length=300)


class ToolCall(_Strict):
    action: Literal["tool_call"]
    name: str
    arguments: dict


class Ask(_Strict):
    action: Literal["ask"]
    message: str = Field(min_length=1, max_length=1200)


class Confirm(_Strict):
    action: Literal["confirm"]
    name: Literal["create_request"]
    arguments: CreateRequestArgs
    message: str = Field(min_length=1, max_length=1200)


class Respond(_Strict):
    action: Literal["respond"]
    message: str = Field(min_length=1, max_length=1500)


Action = Union[ToolCall, Ask, Confirm, Respond]
_BY_NAME = {"tool_call": ToolCall, "ask": Ask, "confirm": Confirm, "respond": Respond}


class ActionParseError(ValueError):
    pass


def _extract_json(raw, strict):
    text = raw.strip()
    if strict:
        return json.loads(text)
    # Lenient mode (runtime): tolerate a code fence or a little chatter around the object.
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start = text.find("{")
    if start == -1:
        raise ActionParseError("no JSON object found")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def parse_action(raw, strict=False):
    """Turn model text into an Action. Raises ActionParseError if it is not a valid action."""
    try:
        data = _extract_json(raw, strict)
    except (json.JSONDecodeError, ActionParseError) as exc:
        raise ActionParseError(f"not valid JSON: {exc}") from exc

    if not isinstance(data, dict) or data.get("action") not in _BY_NAME:
        raise ActionParseError("missing or unknown 'action'")
    try:
        return _BY_NAME[data["action"]].model_validate(data)
    except ValidationError as exc:
        raise ActionParseError(f"schema error: {exc.errors()[0]['msg']}") from exc


def to_json(action):
    """Canonical text form of an action. Used for training targets and for chat history."""
    return json.dumps(action.model_dump(exclude_none=True), ensure_ascii=False, separators=(",", ":"))

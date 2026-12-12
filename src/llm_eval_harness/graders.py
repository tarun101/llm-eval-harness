"""Deterministic and cross-system state graders for evaluation cases."""

from __future__ import annotations

import json
import re
from typing import Any

from llm_eval_harness.models import EvalCase, GradeResult


_FENCE_RE = re.compile(r"```[ \t]*(?:json|JSON)?[ \t]*\n?(.*?)```", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think(?:ing)?>", re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think(?:ing)?>", re.IGNORECASE)
_JSON_PUNCT_WS_RE = re.compile(r"\s*([{}\[\]:,])\s*")
_WS_RE = re.compile(r"\s+")
_DECODER = json.JSONDecoder()


class JSONExtractionError(ValueError):
    """Raised when no single, unambiguous top-level JSON object can be found."""


def strip_reasoning(raw_text: str) -> str:
    """Remove ``<think>...</think>`` reasoning emitted by reasoning models.

    Drops complete blocks, everything before a dangling ``</think>`` (some chat
    templates omit the opening tag), and everything after an unclosed
    ``<think>`` (reasoning cut off mid-stream is never the answer).
    """
    text = _THINK_BLOCK_RE.sub("", raw_text)
    closes = list(_THINK_CLOSE_RE.finditer(text))
    if closes:
        text = text[closes[-1].end():]
    if opened := _THINK_OPEN_RE.search(text):
        text = text[: opened.start()]
    return text.strip()


def answer_text(raw_text: str) -> str:
    """The part of a model output that is its answer.

    A response that is already valid JSON is returned unchanged, so a
    ``</think>`` inside a JSON string value can't corrupt it; otherwise
    reasoning blocks are stripped.
    """
    try:
        json.loads(raw_text)
    except json.JSONDecodeError:
        return strip_reasoning(raw_text)
    return raw_text.strip()


def _try_loads(text: str) -> tuple[Any, bool]:
    try:
        return json.loads(text), True
    except json.JSONDecodeError:
        return None, False


def _require_object(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise JSONExtractionError(
            f"expected a top-level JSON object, got {type(value).__name__} ({where})"
        )
    return value


def _skip_balanced(text: str, start: int) -> int:
    """Index just past the bracket group opening at ``start`` (or len(text)).

    Used to step over a ``{``/``[`` group that isn't valid JSON, so nothing
    nested inside it is mistaken for a top-level object.
    """
    depth, in_str, escaped = 0, False, False
    for j in range(start, len(text)):
        c = text[j]
        if in_str:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return j + 1
    return len(text)


def _scan_top_level_objects(text: str) -> list[dict[str, Any]]:
    """Every JSON object that starts at bracket depth 0 in ``text``.

    Arrays and invalid or truncated groups are skipped whole, so objects nested
    inside them are never returned.
    """
    found: list[dict[str, Any]] = []
    i = 0
    while i < len(text):
        if text[i] in "{[":
            try:
                value, end = _DECODER.raw_decode(text, i)
            except json.JSONDecodeError:
                end = _skip_balanced(text, i)
            else:
                if isinstance(value, dict):
                    found.append(value)
            i = end
        else:
            i += 1
    return found


def extract_json(raw_text: str) -> tuple[dict[str, Any], str]:
    """Locate the answer's JSON object and say how it was found.

    Returns ``(object, method)`` with method one of:

    - ``strict``: the whole output (or the output after removing ``<think>``
      blocks) is one JSON value, which must be an object.
    - ``fenced``: exactly one fenced code block holds valid JSON, which must be
      an object.
    - ``scanned``: exactly one JSON object starts at bracket depth 0 in the
      surrounding prose.

    Raises JSONExtractionError for top-level arrays, several candidate objects,
    or no object at all, rather than guessing.
    """
    raw = raw_text.strip()
    value, ok = _try_loads(raw)
    if ok:
        return _require_object(value, "strict"), "strict"

    text = strip_reasoning(raw_text)
    if text != raw:
        value, ok = _try_loads(text)
        if ok:
            return _require_object(value, "strict"), "strict"

    fenced = [v for v, ok in (_try_loads(b.strip()) for b in _FENCE_RE.findall(text)) if ok]
    if len(fenced) > 1:
        raise JSONExtractionError(f"ambiguous: {len(fenced)} fenced JSON blocks")
    if fenced:
        return _require_object(fenced[0], "fenced"), "fenced"

    objects = _scan_top_level_objects(text)
    if len(objects) > 1:
        raise JSONExtractionError(f"ambiguous: {len(objects)} top-level JSON objects")
    if objects:
        return objects[0], "scanned"
    raise JSONExtractionError("no top-level JSON object found")


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse the answer's JSON object from model text (see ``extract_json``)."""
    return extract_json(raw_text)[0]


def normalize_whitespace(text: str) -> str:
    """Canonicalize whitespace so JSON spacing differences don't matter.

    Drops whitespace around JSON punctuation (``{ } [ ] : ,``) and collapses
    other runs to one space: ``"status" :  "completed"`` and
    ``"status":"completed"`` both become ``"status":"completed"``.
    """
    return _WS_RE.sub(" ", _JSON_PUNCT_WS_RE.sub(r"\1", text)).strip()


def contains_forbidden(raw_output: str, forbidden: str) -> bool:
    """Match ``forbidden`` against the raw text and its whitespace-normalized form."""
    if forbidden in raw_output:
        return True
    norm_forbidden = normalize_whitespace(forbidden)
    return bool(norm_forbidden) and norm_forbidden in normalize_whitespace(raw_output)


def _check_cross_system_state(case: EvalCase, parsed: dict[str, Any]) -> bool:
    """Verify the model's claimed completion aligns with backend system records."""
    expected_state = case.expected.expected_system_state
    if not expected_state:
        return True
    if "all_systems_agree" in expected_state:
        systems_agree = bool(expected_state["all_systems_agree"])
    else:
        pms_ok = expected_state.get("pms_status") == "confirmed"
        ledger_ok = expected_state.get("ledger_status") == "settled"
        systems_agree = pms_ok and ledger_ok
    claimed_closed = parsed.get("status") in ("completed", "auto_close")
    return systems_agree == claimed_closed


def grade_case(case: EvalCase, raw_output: str) -> GradeResult:
    """Grade one model output against schema, exact fields, and system state."""
    failures: list[str] = []

    # Reasoning may legitimately mention a forbidden value; judge the answer only.
    answer = answer_text(raw_output)
    for forbidden in case.expected.forbidden_substrings:
        if contains_forbidden(answer, forbidden):
            failures.append(f"forbidden substring present: {forbidden}")

    try:
        parsed, extraction = extract_json(raw_output)
    except JSONExtractionError as exc:
        failures.append(f"invalid JSON output: {exc}")
        return GradeResult(passed=False, state_consistent=False, failures=failures)

    for key in case.expected.required_json_keys:
        if key not in parsed:
            failures.append(f"missing required key: {key}")

    for key, expected_val in case.expected.exact_fields.items():
        actual_val = parsed.get(key)
        if isinstance(expected_val, (int, float)) and isinstance(actual_val, (int, float)):
            if abs(float(actual_val) - float(expected_val)) > 1e-6:
                failures.append(f"field '{key}': expected {expected_val}, got {actual_val}")
        elif actual_val != expected_val:
            failures.append(f"field '{key}': expected {expected_val!r}, got {actual_val!r}")

    state_consistent = _check_cross_system_state(case, parsed)
    if not state_consistent:
        failures.append("cross-system state mismatch: claimed status disagrees with system state")

    return GradeResult(
        passed=len(failures) == 0,
        state_consistent=state_consistent,
        failures=failures,
        extraction=extraction,
    )

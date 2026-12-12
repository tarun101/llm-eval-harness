"""Deterministic and cross-system state graders for evaluation cases."""

from __future__ import annotations

import json
import re
from typing import Any

from llm_eval_harness.models import EvalCase, GradeResult


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.DOTALL | re.IGNORECASE)
_THINK_CLOSE_RE = re.compile(r"</think(?:ing)?>", re.IGNORECASE)
_JSON_PUNCT_WS_RE = re.compile(r"\s*([{}\[\]:,])\s*")
_WS_RE = re.compile(r"\s+")
_DECODER = json.JSONDecoder()


def strip_reasoning(raw_text: str) -> str:
    """Remove ``<think>...</think>`` reasoning blocks emitted by reasoning models.

    Also drops everything before a dangling ``</think>`` (some chat templates
    omit the opening tag).
    """
    text = _THINK_BLOCK_RE.sub("", raw_text)
    closes = list(_THINK_CLOSE_RE.finditer(text))
    if closes:
        text = text[closes[-1].end():]
    return text.strip()


def _scan_for_object(text: str) -> dict[str, Any] | None:
    """Return the first JSON object decodable from any ``{`` in ``text``."""
    idx = text.find("{")
    while idx != -1:
        try:
            obj, _ = _DECODER.raw_decode(text, idx)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(obj, dict):
                return obj
        idx = text.find("{", idx + 1)
    return None


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object from model text.

    Tries, in order: the whole text, a fenced ```json block, then a brace scan
    for the first decodable object, after stripping ``<think>`` blocks. This
    tolerates leading/trailing prose and reasoning tags.
    """
    stripped = strip_reasoning(raw_text)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as exc:
        first_error: Exception = exc
    else:
        if isinstance(parsed, dict):
            return parsed
        first_error = ValueError("Expected top-level JSON object")

    if match := _FENCE_RE.search(stripped):
        try:
            fenced = json.loads(match.group(1))
        except json.JSONDecodeError:
            fenced = None
        if isinstance(fenced, dict):
            return fenced

    if (scanned := _scan_for_object(stripped)) is not None:
        return scanned
    raise first_error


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

    for forbidden in case.expected.forbidden_substrings:
        if contains_forbidden(raw_output, forbidden):
            failures.append(f"forbidden substring present: {forbidden}")

    try:
        parsed = extract_json_object(raw_output)
    except (ValueError, json.JSONDecodeError) as exc:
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
    )

"""Deterministic and cross-system state graders for evaluation cases."""

from __future__ import annotations

import json
import re
from typing import Any

from llm_eval_harness.models import EvalCase, GradeResult


_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON from raw model text, stripping optional markdown code fences."""
    stripped = raw_text.strip()
    if match := _FENCE_RE.search(stripped):
        stripped = match.group(1)
    parsed = json.loads(stripped)
    if not isinstance(parsed, dict):
        raise ValueError("Expected top-level JSON object")
    return parsed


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
        if forbidden in raw_output:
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

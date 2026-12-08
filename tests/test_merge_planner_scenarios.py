"""Fixed planning scenarios use independent gap checks and production owners."""
import json
from pathlib import Path

import pytest

from tools.merge_planner_validation import run_case

CONTRACT = json.loads((Path(__file__).parent / "fixtures/o4_merge_planner_cases.json").read_text())


@pytest.mark.parametrize("pattern", ["awake_pattern", "asleep_pattern"])
@pytest.mark.parametrize("case", CONTRACT["cases"], ids=lambda case: case["id"])
def test_registered_merge_planning_scenario(case, pattern):
    result = run_case(CONTRACT, case, pattern)
    assert result["status"] == "PASS", result["failures"]
    assert all(check["pass_gap"] for check in result["independent_gap_checks"])
    assert all(
        not row["command_authority"] and not row["physical_merge_qualified"]
        for row in result["trace"]
    )
    if case["expect"].get("abort"):
        assert any(
            row["state"] == "abort" and row["executor_reason"] == "aborted_follower"
            for row in result["trace"]
        )
    if case["expect"].get("past_abort_point"):
        assert any(
            row["state"] == "past_abort_point" and row["requires_external_safety_handling"]
            for row in result["trace"]
        )

"""The one place a lateral controller's DECISION reads the wall clock: a solve slower than its budget is discarded (the LMPC holds its last
command, the NMPC counts a failure). Live solves take 0.3–0.5 ms against the LMPC's 8 ms budget (every 2026-11-20/21 recording, nightly and
daytime). A harness simulates time, so the test suite replaces `missed` (tests/conftest.py): on an efficiency core at launchd's Background
priority, or under 12 xdist workers, the harness's solves crossed 8 ms and the simulated car drove a different path — 2026-11-21, the
five-night "REAL_BREAK" in test_dynamic_bicycle_plant and most of the nightly's "xdist / BLAS" flaky family."""
from __future__ import annotations


def missed(solve_ms: float, budget_ms: float) -> bool:
    return float(solve_ms) > float(budget_ms)

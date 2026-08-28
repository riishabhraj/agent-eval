from agent_eval.regression import compare_runs, run_test_suite
from agent_eval.scenarios.seed import (
    DEMO_AGENT_CONFIG,
    DEMO_BUG_PROFILE_V1,
    DEMO_BUG_PROFILE_V2,
    SEED_SCENARIOS,
)


def test_run_test_suite_clean_all_pass():
    run = run_test_suite("clean", "1.0", SEED_SCENARIOS, DEMO_AGENT_CONFIG)
    assert run.total == len(SEED_SCENARIOS)
    assert run.failed == 0
    assert run.pass_rate == 1.0


def test_run_test_suite_with_bug_profile_fails_expected_scenarios():
    run = run_test_suite("v1", "1.0", SEED_SCENARIOS, DEMO_AGENT_CONFIG, DEMO_BUG_PROFILE_V1)
    failing_ids = {r.scenario_id for r in run.results if r.result == "FAIL"}
    assert failing_ids == set(DEMO_BUG_PROFILE_V1.keys())


def test_compare_runs_detects_regressions_and_fixes():
    v1 = run_test_suite("v1", "1.0", SEED_SCENARIOS, DEMO_AGENT_CONFIG, DEMO_BUG_PROFILE_V1)
    v2 = run_test_suite("v2", "2.0", SEED_SCENARIOS, DEMO_AGENT_CONFIG, DEMO_BUG_PROFILE_V2)
    report = compare_runs(v1, v2)

    assert set(report.newly_failing) == set(DEMO_BUG_PROFILE_V2.keys())
    assert set(report.newly_passing) == set(DEMO_BUG_PROFILE_V1.keys())
    assert report.baseline_pass_rate < report.new_pass_rate


def test_compare_identical_runs_has_no_changes():
    run_a = run_test_suite("a", "1.0", SEED_SCENARIOS, DEMO_AGENT_CONFIG)
    run_b = run_test_suite("b", "1.0", SEED_SCENARIOS, DEMO_AGENT_CONFIG)
    report = compare_runs(run_a, run_b)
    assert not report.newly_failing
    assert not report.newly_passing
    assert len(report.unchanged_passing) == len(SEED_SCENARIOS)

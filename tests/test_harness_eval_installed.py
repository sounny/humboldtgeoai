"""`geoai eval` must not crash when the example fixtures are absent (non-editable installs)."""

from humboldt_geoai import harness_eval


def test_eval_skips_fixture_workflows_when_examples_missing(monkeypatch):
    monkeypatch.setattr(harness_eval, "_fixtures_available", lambda: False)
    report = harness_eval.run_harness_eval()
    assert report["e2e_workflows"]["skipped"]
    assert report["cache_eval"]["skipped"]
    summary = harness_eval.format_eval_summary(report)
    assert "E2E workflows: skipped" in summary
    assert "Cache speedup: skipped" in summary


def test_packaged_data_files_exist():
    assert harness_eval._BENCHMARK_PATH.is_file()
    assert harness_eval._HELDOUT_PATH.is_file()
    from humboldt_geoai.agent_harness import DEFAULT_KNOWLEDGE_PATH

    assert DEFAULT_KNOWLEDGE_PATH.is_file()

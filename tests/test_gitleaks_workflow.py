import os

import yaml

WORKFLOW_PATH = ".github/workflows/gitleaks.yml"


def _load():
    assert os.path.exists(WORKFLOW_PATH), "gitleaks.yml workflow missing"
    with open(WORKFLOW_PATH, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_gitleaks_workflow_is_a_blocking_gate():
    workflow = _load()
    triggers = workflow.get("on", workflow.get(True, {}))
    assert "pull_request" in triggers, "Workflow should run on pull_request"
    assert "push" in triggers, "Workflow should run on pushes to main"

    job = workflow["jobs"]["scan"]
    assert job.get("continue-on-error") is not True, "A secret scan that cannot fail is not a gate"

    run_text = "\n".join(step.get("run", "") for step in job["steps"])
    assert "gitleaks git" in run_text and "gitleaks dir" in run_text
    assert "--redact" in run_text, "Findings must never print secret values"
    assert "|| true" not in run_text, "Scan failures must fail the job"
    assert "gh pr edit" not in run_text, "The scan must not rewrite PR descriptions"
    assert os.path.exists(".gitleaks.toml")


def test_gitleaks_workflow_checks_out_full_history():
    checkout = next(step for step in _load()["jobs"]["scan"]["steps"] if "checkout" in step.get("uses", ""))
    assert checkout["with"]["fetch-depth"] == 0

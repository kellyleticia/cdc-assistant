"""Guards: the held-out set must never be used by CI.

Fails if any GitHub Actions workflow or the CI comparison script references
data/final_evaluation.jsonl.
"""

from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_ci_never_reads_final_evaluation():
    workflow_dir = ROOT / ".github" / "workflows"
    workflows = list(workflow_dir.glob("*.yml")) + list(workflow_dir.glob("*.yaml"))
    assert workflows, f"no workflow files found under {workflow_dir}"

    ci_scripts = workflows + [ROOT / "scripts" / "compare_results.py"]
    for path in ci_scripts:
        assert path.exists(), f"CI file not found: {path}"
        text = path.read_text(encoding="utf-8")
        assert "final_evaluation" not in text, (
            f"{path} references data/final_evaluation.jsonl, which must never "
            "be used in CI"
        )

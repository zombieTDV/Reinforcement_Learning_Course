"""Smoke tests: verify the project skeleton imports, multi-track labs, and governance layout."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

LAB_TRACKS = (
    "labs/lab1_rl_foundations",
    "labs/lab2_single_agent_rl",
    "labs/lab3_value_based_rl",
    "labs/lab4_dqn",
)

TEAM_MEMBERS = ("vuong", "manh", "uyen", "tuan", "huy", "thanh", "nhat")


def test_src_packages_importable():
    import labs  # noqa: F401
    import labs.lab1_rl_foundations  # noqa: F401
    import labs.lab2_single_agent_rl  # noqa: F401
    import labs.lab3_value_based_rl  # noqa: F401
    import labs.lab4_dqn  # noqa: F401
    import src.data  # noqa: F401
    import src.eval  # noqa: F401
    import src.experiments  # noqa: F401
    import src.models  # noqa: F401
    import src.training  # noqa: F401
    import src.utils  # noqa: F401


def test_core_directories_exist():
    for rel in (
        "agents/rules",
        "agents/templates",
        "configs",
        "data/raw",
        "data/processed",
        "data/external",
        "docs/assignments",
        "docs/AI-Human-logs",
        "docs/phases",
        "docs/progress",
        "docs/experiments",
        "docs/bugs",
        "docs/references",
        "docs/shared",
        "notebooks",
        "experiments/example/runs",
        "experiments/example/results",
        "experiments/example/plots",
        "experiments/example/checkpoints",
        "labs",
        "requirements",
        "tests",
    ):
        assert (PROJECT_ROOT / rel).is_dir(), f"missing directory: {rel}"


def test_multi_track_labs_layout():
    for lab in LAB_TRACKS:
        lab_dir = PROJECT_ROOT / lab
        assert (lab_dir / "README.md").is_file(), f"missing lab README: {lab}"
        for sub in (
            "src",
            "tests",
            "configs",
            "notebooks",
            "experiments/example/runs",
            "experiments/example/results",
            "experiments/example/plots",
            "experiments/example/checkpoints",
        ):
            assert (lab_dir / sub).is_dir(), f"missing lab dir: {lab}/{sub}"


def test_constitutional_agents_isolation():
    """Assert agents/ strictly contains rules, templates, and README.md with no mutable project files."""
    agents_dir = PROJECT_ROOT / "agents"
    assert (agents_dir / "README.md").is_file()
    assert (agents_dir / "rules").is_dir()
    assert (agents_dir / "templates").is_dir()

    # Forbidden mutable directories inside agents/
    forbidden_dirs = ("phases", "progress", "experiments", "bugs", "references")
    for d in forbidden_dirs:
        assert not (agents_dir / d).exists(), f"mutable directory '{d}' must not exist in agents/"

    # Forbidden mutable root docs inside agents/
    forbidden_files = (
        "DEFINE.md",
        "DESIGN.md",
        "PURPOSE.md",
        "OVERVIEW.md",
        "HOW_TO_SETUP_AI_AGENT.md",
        "ML_PIPELINE_REFERENCE_v3.md",
    )
    for f in forbidden_files:
        assert not (agents_dir / f).exists(), f"mutable file '{f}' must be under docs/, not agents/"


def test_documentation_and_member_logs_exist():
    required_files = [
        "agents/README.md",
        "docs/README.md",
        "docs/DEFINE.md",
        "docs/DESIGN.md",
        "docs/assignments/Lab1.pdf",
        "docs/assignments/Lab2.pdf",
        "docs/assignments/Lab3.pdf",
        "docs/assignments/Lab4.pdf",
        "docs/shared/HOW_TO_SETUP_AI_AGENT.md",
        "docs/shared/HANDOFF_TEMPLATE.md",
        "docs/AI-Human-logs/README.md",
        "agents/templates/CREATE_FOLDER_STRUCTURE_TEMPLATE.md",
        "agents/templates/AI_USAGE_LOG_TEMPLATE.md",
        "agents/rules/AGENT_AI.md",
        "agents/rules/LOGGING_CHECKPOINT_RULES.md",
        "agents/rules/RESULTS_REPORTING.md",
        "agents/rules/CODEBASE_AUDIT.md",
        "agents/rules/NAMING_CONVENTION.md",
        "agents/rules/MD_CONVENTION.md",
        "agents/rules/PYTORCH_FRAMEWORK_RULES.md",
        "agents/templates/SMOKE_TEST_CHECKLIST.md",
        "agents/templates/PROJECT_ROADMAP_TEMPLATE.md",
        "agents/templates/PHASE_DOC_TEMPLATE.md",
        "agents/templates/PROGRESS_STATUS_TEMPLATE.md",
        "agents/templates/EXPERIMENT_TEMPLATE.md",
        "agents/templates/BUG_TEMPLATE.md",
        "agents/templates/REFERENCE_TEMPLATE.md",
        "requirements/base.txt",
        "requirements/dev.txt",
        "requirements.txt",
        "pyproject.toml",
    ]
    for member in TEAM_MEMBERS:
        required_files.append(f"docs/AI-Human-logs/{member}.md")

    for rel in required_files:
        assert (PROJECT_ROOT / rel).is_file(), f"missing file: {rel}"

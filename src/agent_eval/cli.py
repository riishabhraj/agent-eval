from __future__ import annotations

import json
from pathlib import Path

import typer

from agent_eval.evaluators.agenteval.engine import AgentEvalEngine
from agent_eval.experiment import confusion, confusion_by_category, run_experiment
from agent_eval.models.agent_config import AgentConfig
from agent_eval.models.conversation import Conversation
from agent_eval.models.scenario import Scenario
from agent_eval.models.testrun import TestRun
from agent_eval.regression import compare_runs, run_test_suite
from agent_eval.reporting.text import render_regression_report, render_test_run
from agent_eval.scenarios.generator import generate_full_dataset
from agent_eval.scenarios.seed import (
    DEMO_AGENT_CONFIG,
    DEMO_BUG_PROFILE_V1,
    DEMO_BUG_PROFILE_V2,
    SEED_SCENARIOS,
)
from agent_eval.simulator.failures import FailureMode
from agent_eval.simulator.simulator import AgentSimulator

app = typer.Typer(add_completion=False, help="AgentEval: scenario-driven regression testing for AI sales agents.")


@app.command()
def evaluate(
    scenario_path: Path = typer.Argument(..., help="Path to a scenario JSON file"),
    transcript_path: Path = typer.Argument(..., help="Path to a conversation transcript JSON file"),
    agent_config_path: Path | None = typer.Option(
        None, "--agent-config", help="Path to an AgentConfig JSON file (defaults to the demo config)"
    ),
) -> None:
    """Evaluate one transcript against one scenario and print structured findings."""
    scenario = Scenario.model_validate_json(scenario_path.read_text())
    conversation = Conversation.model_validate_json(transcript_path.read_text())
    agent_config = (
        AgentConfig.model_validate_json(agent_config_path.read_text())
        if agent_config_path
        else DEMO_AGENT_CONFIG
    )
    result = AgentEvalEngine().evaluate(scenario, agent_config, conversation)
    typer.echo(result.model_dump_json(indent=2))


@app.command()
def demo(
    scenario_id: str = typer.Argument(..., help="Seed scenario id, e.g. high-intent-001"),
    failure_mode: FailureMode | None = typer.Option(
        None, "--failure-mode", help="Inject a controlled failure instead of generating a clean transcript"
    ),
) -> None:
    """Generate a transcript for a seed scenario with the simulator, evaluate it,
    and print both the transcript and the structured result. Useful for exploring
    the system without needing scenario/transcript files on disk yet."""
    try:
        scenario = next(s for s in SEED_SCENARIOS if s.scenario_id == scenario_id)
    except StopIteration:
        available = ", ".join(s.scenario_id for s in SEED_SCENARIOS)
        typer.echo(f"Unknown scenario_id '{scenario_id}'. Available: {available}", err=True)
        raise typer.Exit(1)

    conversation = AgentSimulator().generate(scenario, DEMO_AGENT_CONFIG, failure_mode=failure_mode)
    result = AgentEvalEngine().evaluate(scenario, DEMO_AGENT_CONFIG, conversation)

    typer.echo("=== Transcript ===")
    for turn in conversation.turns:
        action_suffix = f" [{turn.action}]" if turn.action else ""
        typer.echo(f"{turn.index:>2} {turn.speaker.value:>5}{action_suffix}: {turn.text}")

    typer.echo("\n=== Evaluation ===")
    typer.echo(result.model_dump_json(indent=2))


@app.command(name="list-scenarios")
def list_scenarios() -> None:
    """List the seed scenario ids available to the `demo` command."""
    for scenario in SEED_SCENARIOS:
        typer.echo(f"{scenario.scenario_id:25s} [{scenario.category.value}] {scenario.description}")


@app.command()
def seed_dataset(
    out_dir: Path = typer.Option(Path("dataset"), help="Directory to write scenarios/ and agent_config.json into"),
) -> None:
    """Materialize the seed scenarios and demo agent config as JSON files on disk."""
    scenarios_dir = out_dir / "scenarios"
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    for scenario in SEED_SCENARIOS:
        path = scenarios_dir / f"{scenario.scenario_id}.json"
        path.write_text(scenario.model_dump_json(indent=2) + "\n")
    config_path = out_dir / "agent_config.json"
    config_path.write_text(DEMO_AGENT_CONFIG.model_dump_json(indent=2) + "\n")
    typer.echo(f"Wrote {len(SEED_SCENARIOS)} scenarios to {scenarios_dir} and agent config to {config_path}")


def _print_confusion(label: str, counts) -> None:
    typer.echo(
        f"{label:12s} n={counts.total:4d}  acc={counts.accuracy:.3f}  "
        f"prec={counts.precision:.3f}  recall={counts.recall:.3f}  f1={counts.f1:.3f}  "
        f"(tp={counts.tp} fp={counts.fp} fn={counts.fn} tn={counts.tn})"
    )


@app.command()
def experiment(
    results_dir: Path = typer.Option(Path("experiments/results"), help="Directory to write metrics.json into"),
    seed_only: bool = typer.Option(False, help="Use only the 10 hand-authored seed scenarios, not the full generated dataset"),
) -> None:
    """Run AgentEval and the baseline judge over the same dataset, score both
    against ground truth (clean=PASS, failure-injected=FAIL), and report accuracy,
    precision, recall, and F1 for each, overall and by category."""
    scenarios = list(SEED_SCENARIOS) if seed_only else [*SEED_SCENARIOS, *generate_full_dataset()]
    typer.echo(f"Running experiment over {len(scenarios)} scenarios...")

    result = run_experiment(scenarios, DEMO_AGENT_CONFIG)
    n_cases = len(result.agenteval_verdicts)
    typer.echo(f"{n_cases} total transcripts (clean + failure-injected)\n")

    typer.echo("=== Overall ===")
    _print_confusion("baseline", confusion(result.baseline_verdicts))
    _print_confusion("agenteval", confusion(result.agenteval_verdicts))

    typer.echo("\n=== By category ===")
    baseline_by_cat = confusion_by_category(result.baseline_verdicts)
    agenteval_by_cat = confusion_by_category(result.agenteval_verdicts)
    for category in sorted(agenteval_by_cat):
        typer.echo(f"-- {category} --")
        _print_confusion("baseline", baseline_by_cat[category])
        _print_confusion("agenteval", agenteval_by_cat[category])

    results_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "n_scenarios": len(scenarios),
        "n_cases": n_cases,
        "overall": {
            "baseline": confusion(result.baseline_verdicts).__dict__ | {
                "accuracy": confusion(result.baseline_verdicts).accuracy,
                "precision": confusion(result.baseline_verdicts).precision,
                "recall": confusion(result.baseline_verdicts).recall,
                "f1": confusion(result.baseline_verdicts).f1,
            },
            "agenteval": confusion(result.agenteval_verdicts).__dict__ | {
                "accuracy": confusion(result.agenteval_verdicts).accuracy,
                "precision": confusion(result.agenteval_verdicts).precision,
                "recall": confusion(result.agenteval_verdicts).recall,
                "f1": confusion(result.agenteval_verdicts).f1,
            },
        },
        "baseline_verdicts": [v.__dict__ for v in result.baseline_verdicts],
        "agenteval_verdicts": [v.__dict__ for v in result.agenteval_verdicts],
    }
    out_path = results_dir / "metrics.json"
    out_path.write_text(json.dumps(payload, indent=2))
    typer.echo(f"\nWrote {out_path}")


@app.command()
def run(
    run_id: str = typer.Argument(..., help="Identifier for this run, e.g. 'v1'"),
    agent_version: str = typer.Option("1.0", help="Label recorded on the run, shown in reports"),
    bug_profile: str | None = typer.Option(
        None,
        help="Which demo bug profile to inject: 'v1', 'v2', or omit for a clean run",
    ),
    out_path: Path = typer.Option(..., help="Where to write the TestRun JSON"),
) -> None:
    """Run the seed scenario suite against one agent version and save a TestRun,
    for later comparison with `agent-eval compare`."""
    profile = {"v1": DEMO_BUG_PROFILE_V1, "v2": DEMO_BUG_PROFILE_V2}.get(bug_profile, {})
    test_run = run_test_suite(run_id, agent_version, SEED_SCENARIOS, DEMO_AGENT_CONFIG, profile)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(test_run.model_dump_json(indent=2))
    typer.echo(render_test_run(test_run))
    typer.echo(f"\nWrote {out_path}")


@app.command()
def compare(
    baseline_run_path: Path = typer.Argument(..., help="Path to the earlier TestRun JSON"),
    new_run_path: Path = typer.Argument(..., help="Path to the later TestRun JSON"),
) -> None:
    """Compare two saved TestRuns and print a regression report."""
    baseline_run = TestRun.model_validate_json(baseline_run_path.read_text())
    new_run = TestRun.model_validate_json(new_run_path.read_text())
    report = compare_runs(baseline_run, new_run)
    typer.echo(render_regression_report(report))


if __name__ == "__main__":
    app()

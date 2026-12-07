"""vat run scenarios/ --agent agent.json --runs 3 [--mode audio] [--bolna http://localhost:5001]"""
import asyncio
import csv
import json
import time
from pathlib import Path

import typer

from . import llm, report, store
from .agents import BolnaAgent, LocalAgent
from .audio import stt
from .run import compare, run_suite, summarize
from .spec import load_scenarios

app = typer.Typer(add_completion=False, help="Unit tests for voice agents.")

LATENCY_NOTE = {
    ("text", False): "agent LLM response time",
    ("audio", False): "our STT + agent LLM response time, no TTS",
    ("text", True): "text sent to Bolna's first output",
    ("audio", True): "caller end of speech to Bolna's first audio",
}


@app.command()
def run(
    paths: list[Path] = typer.Argument(..., help="Scenario YAML files or folders"),
    agent: Path = typer.Option(..., exists=True, help="Bolna agent config JSON (agent_config + agent_prompts)"),
    runs: int = typer.Option(3, min=1, help="Calls per scenario (LLMs are random)"),
    mode: str = typer.Option("text", help="text, or audio (TTS + noise on the caller side)"),
    bolna: str = typer.Option(None, help="Base URL of a running Bolna server; default runs the prompt on VAT_MODEL"),
    judge: bool = typer.Option(True, help="Score with the LLM judge as well as the rules"),
    baseline: Path = typer.Option(None, exists=True, help="Compare against this baseline JSON"),
    save_baseline: Path = typer.Option(None, help="Write this run's summary as a baseline JSON"),
    max_drop: float = typer.Option(0.25, help="Pass-rate drop per scenario that counts as a regression"),
    max_latency_rise: float = typer.Option(0.5, help="Relative p95 rise per scenario that counts as a regression"),
    out: Path = typer.Option(Path(".vat"), help="Where runs, audio, reports and the SQLite db go"),
    label: str = typer.Option("", help="Free-text note stored with the run"),
):
    """Run every scenario N times, score the calls, write a report, exit 1 on regression."""
    if mode not in ("text", "audio"):
        raise typer.BadParameter("mode must be text or audio")
    scenarios = load_scenarios(paths)
    cfg = json.loads(agent.read_text())
    prompt = cfg["agent_prompts"]["task_1"]["system_prompt"]
    make_agent = (lambda: BolnaAgent(bolna, cfg, stt=stt)) if bolna else (lambda: LocalAgent(cfg))
    run_dir = out / "runs" / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    def show(c):
        bad = [k["rule"] for k in c["checks"] if k["passed"] is False]
        if c["judge"] and not c["judge"]["passed"]:
            bad.append(f"judge: {c['judge'].get('reason') or 'failed'}")
        if c["error"]:
            bad.append(c["error"])
        typer.echo(f"{'PASS' if c['passed'] else 'FAIL'}  {c['scenario']} #{c['rep'] + 1}  "
                   f"({len(c['turns'])} turns){'  - ' + '; '.join(bad) if bad else ''}")

    calls = asyncio.run(run_suite(scenarios, make_agent, mode, runs, prompt, judge, run_dir, show))
    summary = summarize(calls)
    meta = {"agent": agent.name, "mode": mode, "bolna": bolna, "runs": runs, "model": llm.MODEL,
            "judge_model": llm.JUDGE_MODEL if judge else None, "label": label,
            "created": time.strftime("%Y-%m-%d %H:%M"), "latency_note": LATENCY_NOTE[(mode, bool(bolna))]}
    run_id = store.save(out / "vat.db", meta, summary, calls)
    base = json.loads(baseline.read_text()) if baseline else None
    regressions = compare(summary, base, max_drop, max_latency_rise) if base else []
    report.render(run_dir / "report.html", meta, summary, calls, regressions, base)
    if save_baseline:
        save_baseline.write_text(json.dumps(summary, indent=2))

    typer.echo(f"\nrun {run_id}: pass rate {summary['pass_rate']:.0%} over {summary['calls']} calls"
               + (f", latency p50 {summary['p50_ms']:.0f} ms / p95 {summary['p95_ms']:.0f} ms ({meta['latency_note']})"
                  if summary["p50_ms"] is not None else ""))
    for name, r in summary["scenarios"].items():
        typer.echo(f"  {name:<22} {r['pass_rate']:>4.0%}")
    typer.echo(f"report: {run_dir / 'report.html'}")
    if regressions:
        typer.echo("\nREGRESSIONS:\n  " + "\n  ".join(regressions))
        raise typer.Exit(1)


@app.command()
def baseline(run_id: int, path: Path = typer.Argument(Path("baseline.json")), out: Path = typer.Option(Path(".vat"))):
    """Save a stored run's summary as a baseline JSON, without re-running it."""
    calls = store.load_calls(out / "vat.db", run_id)
    if not calls:
        raise typer.BadParameter(f"no calls for run {run_id}")
    path.write_text(json.dumps(summarize(calls), indent=2))
    typer.echo(f"{path}: baseline from run {run_id} ({len(calls)} calls)")


@app.command()
def labels(run_id: int, out: Path = typer.Option(Path(".vat")), csv_path: Path = typer.Option(None, "--csv")):
    """Write a CSV of a run's calls with the judge's verdict and an empty column for your own label."""
    calls = store.load_calls(out / "vat.db", run_id)
    path = csv_path or out / f"labels_run{run_id}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["call_id", "scenario", "rep", "judge_pass", "human_pass"])
        for c in calls:
            if c["judge"]:
                w.writerow([c["id"], c["scenario"], c["rep"] + 1, int(c["judge"]["passed"]), ""])
    typer.echo(f"{path}: fill human_pass with 1 or 0 after reading each call in the report, then run vat agreement")


@app.command()
def agreement(csv_path: Path = typer.Argument(..., exists=True)):
    """How often the LLM judge agrees with your hand labels."""
    rows = [r for r in csv.DictReader(open(csv_path)) if r["human_pass"].strip() in ("0", "1")]
    if not rows:
        raise typer.BadParameter("no rows with human_pass set to 0 or 1")
    agree = sum(r["judge_pass"] == r["human_pass"].strip() for r in rows)
    typer.echo(f"judge matched your labels on {agree} of {len(rows)} calls ({agree / len(rows):.0%})")

"""
Survey Simulation Agent — Computational Social Science Research Tool

Demonstrates multi-agent LLM orchestration for synthetic population survey research:
  - PersonaAgent: generates demographically diverse synthetic respondents
  - RespondentAgent: simulates survey responses using adaptive reasoning
  - AnalysisAgent: produces statistical and qualitative analysis
  - SimulationOrchestrator: coordinates the full pipeline via tool use

Usage:
    python main.py --topic "climate change" --personas 8 --survey data/sample_survey.json
"""

import argparse
import sys
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.rule import Rule
from rich.text import Text

from config import Config
from agents.orchestrator import SimulationOrchestrator

console = Console()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Survey Simulation Agent — Computational Social Science Research Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--topic", default="climate change and environmental policy",
                        help="Research topic to focus persona diversity and framing (default: climate change)")
    parser.add_argument("--personas", type=int, default=8,
                        help="Number of synthetic personas to generate (default: 8)")
    parser.add_argument("--survey", default="data/sample_survey.json",
                        help="Path to survey JSON file (default: data/sample_survey.json)")
    parser.add_argument("--output", default="simulation",
                        help="Output filename prefix for results (default: simulation)")
    parser.add_argument("--model", default="claude-opus-4-7",
                        help="Anthropic model to use (default: claude-opus-4-7)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducible persona generation (default: 42)")
    parser.add_argument("--output-dir", default="results",
                        help="Directory for output files (default: results/)")
    return parser


def validate_survey_file(path: str) -> Path:
    p = Path(path)
    if not p.exists():
        console.print(f"[bold red]Error:[/bold red] Survey file not found: {path}")
        sys.exit(1)
    return p


def print_header(topic: str, n_personas: int, survey_path: str, model: str) -> None:
    console.print()
    console.print(Panel(
        Text.assemble(
            ("Survey Simulation Agent\n", "bold cyan"),
            ("Computational Social Science Research Tool\n\n", "dim"),
            ("Topic:      ", "bold"), (f"{topic}\n", "white"),
            ("Personas:   ", "bold"), (f"{n_personas}\n", "white"),
            ("Survey:     ", "bold"), (f"{survey_path}\n", "white"),
            ("Model:      ", "bold"), (f"{model}", "white"),
        ),
        title="[bold]Configuration[/bold]",
        border_style="cyan",
    ))
    console.print()


def print_results(result: dict, output_dir: Path, prefix: str) -> None:
    console.print(Rule("[bold green]Simulation Complete[/bold green]"))
    console.print()

    n_personas = len(result["personas"])
    n_responses = len(result["responses"])
    console.print(f"[green]✓[/green] Generated [bold]{n_personas}[/bold] personas")
    console.print(f"[green]✓[/green] Collected [bold]{n_responses}[/bold] survey responses")

    if result["analysis"]:
        stats = result["analysis"].get("statistics", {}).get("by_question", {})
        if stats:
            console.print(f"[green]✓[/green] Computed statistics for [bold]{len(stats)}[/bold] quantitative questions")

    output_files = list(output_dir.glob(f"{prefix}_*.json"))
    if output_files:
        console.print(f"[green]✓[/green] Exported [bold]{len(output_files)}[/bold] dataset files to [dim]{output_dir}/[/dim]")
        for f in sorted(output_files):
            console.print(f"    [dim]→ {f.name}[/dim]")

    if result.get("summary"):
        console.print()
        console.print(Panel(
            result["summary"],
            title="[bold]Executive Summary[/bold]",
            border_style="green",
            padding=(1, 2),
        ))

    if result["analysis"].get("narrative_analysis"):
        console.print()
        console.print(Panel(
            result["analysis"]["narrative_analysis"],
            title="[bold]Research Analysis[/bold]",
            border_style="blue",
            padding=(1, 2),
        ))
    console.print()


def main() -> None:
    load_dotenv()

    parser = build_parser()
    args = parser.parse_args()

    survey_path = validate_survey_file(args.survey)
    print_header(args.topic, args.personas, args.survey, args.model)

    try:
        config = Config(
            model=args.model,
            num_personas=args.personas,
            seed=args.seed,
            output_dir=args.output_dir,
        )
    except ValueError as e:
        console.print(f"[bold red]Configuration error:[/bold red] {e}")
        console.print("Set your API key: [bold]export ANTHROPIC_API_KEY=sk-ant-...[/bold]")
        sys.exit(1)

    orchestrator = SimulationOrchestrator(config)

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task("Running simulation pipeline...", total=None)

        try:
            result = orchestrator.run(
                topic=args.topic,
                survey_path=str(survey_path),
                output_prefix=args.output,
            )
        except anthropic.APIError as e:
            progress.stop()
            console.print(f"[bold red]API error:[/bold red] {e}")
            sys.exit(1)
        except Exception as e:
            progress.stop()
            console.print(f"[bold red]Unexpected error:[/bold red] {e}")
            raise

        progress.update(task, description="Done.")

    print_results(result, config.output_dir, args.output)


if __name__ == "__main__":
    import anthropic  # noqa: F401 — imported here for exception handling in main()
    main()

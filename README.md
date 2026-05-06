# Survey Simulation Agent

A multi-agent AI system for computational social science research, demonstrating **synthetic population survey simulation** via orchestrated LLM agents.

Built as part of a portfolio for doctoral research in Computational Social Science.

---

## What it does

This system simulates how demographically and politically diverse populations respond to survey questions — without recruiting real participants. It is designed for:

- Rapid pilot testing of survey instruments
- Studying opinion polarization across demographic groups
- Generating synthetic training data for NLP/CSS research
- Reproducible, open-science behavioral data generation

## Architecture

```
main.py
  └── SimulationOrchestrator      ← tool-use loop, coordinates the pipeline
        ├── PersonaAgent           ← generates N diverse synthetic personas (structured output)
        ├── RespondentAgent        ← simulates responses per persona (adaptive thinking)
        └── AnalysisAgent          ← statistical + qualitative analysis (adaptive thinking)
```

Each agent is a standalone `anthropic.Anthropic` client call. The orchestrator uses a **manual tool-use loop** for maximum transparency and control.

### Agent design choices

| Agent | API features used | Why |
|---|---|---|
| `PersonaAgent` | `output_config` (JSON schema), prompt caching | Deterministic structured persona generation |
| `RespondentAgent` | `thinking: adaptive`, `output_config` | Adaptive reasoning to simulate human psychology |
| `AnalysisAgent` | `thinking: adaptive`, prompt caching | Deep qualitative synthesis of response patterns |
| `SimulationOrchestrator` | Tool use (manual loop), prompt caching | Explicit pipeline control, visible tool calls |

## Installation

```bash
pip install -r requirements.txt
cp .env.example .env
# edit .env and add your ANTHROPIC_API_KEY
```

## Usage

```bash
# Run with defaults (climate change survey, 8 personas)
python main.py

# Custom topic and persona count
python main.py --topic "immigration policy" --personas 12

# Use your own survey file
python main.py --survey data/my_survey.json --output my_study

# Full options
python main.py --help
```

## Survey format

Surveys are JSON files with the following structure:

```json
{
  "id": "unique_id",
  "title": "Survey Title",
  "description": "Brief description",
  "questions": [
    {
      "id": "q1",
      "text": "Question text",
      "type": "likert_5",
      "likert_anchors": ["Strongly Disagree", "Strongly Agree"]
    }
  ]
}
```

Supported question types: `likert_5`, `likert_7`, `multiple_choice`, `open_ended`, `binary`

## Output

Results are written to `results/` (configurable):

- `{prefix}_personas.json` — generated personas with full demographic/political profiles
- `{prefix}_responses.json` — per-persona survey responses with reasoning and confidence scores
- `{prefix}_analysis.json` — statistics and narrative analysis

All outputs are deterministic given the same `--seed` value, enabling reproducibility.

## Model

Uses `claude-opus-4-7` with adaptive thinking by default. Configure via `--model`.

## Sample Output

A complete run on the topic **"climate change"** with 4 personas is available in [`examples/`](examples/):

| File | Contents |
|---|---|
| [`sample_personas.json`](examples/sample_personas.json) | 4 synthetic personas with full demographic, political, and media profiles |
| [`sample_responses.json`](examples/sample_responses.json) | Per-persona answers with per-question reasoning and confidence scores |
| [`sample_analysis.json`](examples/sample_analysis.json) | Quantitative statistics + narrative analysis |

### Quantitative statistics (climate change, n=4)

| Question | Mean | SD | Left | Center-left | Center | Right |
|---|---|---|---|---|---|---|
| Q1: Human activities cause climate change (1–5) | 4.25 | 1.50 | 5 | 5 | 5 | 2 |
| Q2: Support carbon tax (1–5) | 3.25 | 1.50 | 4 | 4 | 4 | 1 |
| Q4: Willing to pay higher taxes (1–5) | 3.00 | 1.41 | 4 | 3 | 4 | 1 |
| Q5: Urgency of carbon neutrality by 2050 (1–7) | 5.00 | 2.71 | 7 | 6 | 6 | 1 |

### Excerpt from narrative analysis

> The left-right divide is the dominant axis of variation in this dataset, dwarfing all other demographic factors. The gap between the left and right respondents is striking on every quantitative item: Q1 (5 vs. 2), Q2 (4 vs. 1), Q4 (4 vs. 1), and most dramatically Q5 (7 vs. 1, a 6-point urgency gap). This pattern aligns closely with the polarization literature on climate attitudes (McCright & Dunlap, 2011).
>
> The most analytically interesting finding is not the predictable right-wing outlier but the **convergent diagnosis across ideological lines**: respondents from Canada (center-left), the US (right), and Germany (center) all identify the same proximate obstacle — a disconnect between climate elites and working-class constituencies — while arriving at opposite policy prescriptions.

→ [Full analysis](examples/sample_analysis.json)

## Project structure

```
.
├── agents/
│   ├── orchestrator.py      # Tool-use loop orchestrator
│   ├── persona_agent.py     # Persona generation (structured output)
│   ├── respondent_agent.py  # Response simulation (adaptive thinking)
│   └── analysis_agent.py   # Statistical + qualitative analysis
├── models/
│   ├── persona.py           # Pydantic data models for personas
│   └── survey.py            # Pydantic data models for surveys/responses
├── data/
│   └── sample_survey.json   # Climate change policy survey
├── examples/
│   ├── sample_personas.json    # Sample run: 4 personas
│   ├── sample_responses.json   # Sample run: survey responses
│   └── sample_analysis.json    # Sample run: statistics + analysis
├── config.py                # Configuration dataclass
├── main.py                  # CLI entry point
└── requirements.txt
```

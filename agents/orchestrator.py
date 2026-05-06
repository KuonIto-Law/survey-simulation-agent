import json
import anthropic
from models.persona import Persona
from models.survey import Survey, SurveyResponse
from agents.persona_agent import PersonaAgent
from agents.respondent_agent import RespondentAgent
from agents.analysis_agent import AnalysisAgent
from config import Config

TOOLS = [
    {
        "name": "generate_personas",
        "description": "Generate a diverse set of synthetic personas for the survey study. Call this first.",
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "The survey topic to tailor persona diversity"},
                "n": {"type": "integer", "description": "Number of personas to generate", "default": 8},
            },
            "required": ["topic"],
        },
    },
    {
        "name": "simulate_responses",
        "description": "Simulate survey responses for all generated personas. Requires generate_personas to have been called first.",
        "input_schema": {
            "type": "object",
            "properties": {
                "survey_path": {"type": "string", "description": "Path to the survey JSON file"},
            },
            "required": ["survey_path"],
        },
    },
    {
        "name": "analyze_results",
        "description": "Run statistical and qualitative analysis on the simulated responses.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "export_dataset",
        "description": "Export personas, responses, and analysis to JSON files for reproducibility.",
        "input_schema": {
            "type": "object",
            "properties": {
                "output_prefix": {"type": "string", "description": "Filename prefix for output files", "default": "simulation"},
            },
            "required": [],
        },
    },
]

SYSTEM_PROMPT = """You are the lead researcher orchestrating a computational social science simulation study.
Your job is to coordinate a multi-agent pipeline to:
1. Generate diverse synthetic personas
2. Simulate how each persona would respond to survey questions
3. Analyze the patterns and draw research insights
4. Export the dataset for open-science reproducibility

Use the available tools in sequence. Be thorough and systematic.
After all tools have been called, provide a brief executive summary of the study findings."""


class SimulationOrchestrator:
    def __init__(self, config: Config):
        self.config = config
        self.client = anthropic.Anthropic(api_key=config.anthropic_api_key)
        self._personas: list[Persona] = []
        self._survey: Survey | None = None
        self._responses: list[SurveyResponse] = []
        self._analysis: dict = {}

        self._persona_agent = PersonaAgent(config)
        self._respondent_agent = RespondentAgent(config)
        self._analysis_agent = AnalysisAgent(config)

    def _execute_tool(self, name: str, tool_input: dict) -> str:
        if name == "generate_personas":
            topic = tool_input["topic"]
            n = tool_input.get("n", self.config.num_personas)
            self._personas = self._persona_agent.generate(topic, n)
            return json.dumps({"status": "ok", "personas_generated": len(self._personas), "ids": [p.id for p in self._personas]})

        elif name == "simulate_responses":
            if not self._personas:
                return json.dumps({"status": "error", "message": "No personas available. Call generate_personas first."})
            survey_path = tool_input["survey_path"]
            with open(survey_path) as f:
                raw = json.load(f)
            self._survey = Survey(**raw)
            self._responses = self._respondent_agent.simulate_batch(self._personas, self._survey)
            return json.dumps({"status": "ok", "responses_collected": len(self._responses)})

        elif name == "analyze_results":
            if not self._responses or self._survey is None:
                return json.dumps({"status": "error", "message": "No responses to analyze."})
            self._analysis = self._analysis_agent.analyze(self._survey, self._responses, self._personas)
            preview = self._analysis["narrative_analysis"][:300] + "..."
            return json.dumps({"status": "ok", "analysis_preview": preview})

        elif name == "export_dataset":
            if not self._personas:
                return json.dumps({"status": "error", "message": "Nothing to export yet."})
            prefix = tool_input.get("output_prefix", "simulation")
            out_dir = self.config.output_dir

            personas_path = out_dir / f"{prefix}_personas.json"
            with open(personas_path, "w") as f:
                json.dump([p.model_dump() for p in self._personas], f, indent=2)

            responses_path = out_dir / f"{prefix}_responses.json"
            with open(responses_path, "w") as f:
                json.dump([r.model_dump() for r in self._responses], f, indent=2)

            analysis_path = out_dir / f"{prefix}_analysis.json"
            with open(analysis_path, "w") as f:
                json.dump(self._analysis, f, indent=2, default=str)

            return json.dumps({
                "status": "ok",
                "files": [str(personas_path), str(responses_path), str(analysis_path)],
            })

        return json.dumps({"status": "error", "message": f"Unknown tool: {name}"})

    def _run_tool_loop(self, messages: list[dict]) -> str:
        while True:
            response = self.client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                system=[
                    {
                        "type": "text",
                        "text": SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                tools=TOOLS,
                messages=messages,
            )

            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                text_block = next((b for b in response.content if b.type == "text"), None)
                return text_block.text if text_block else ""

            if response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        result = self._execute_tool(block.name, block.input)
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": result,
                        })
                messages.append({"role": "user", "content": tool_results})

    def run(self, topic: str, survey_path: str, output_prefix: str = "simulation") -> dict:
        user_message = (
            f"Please run a complete survey simulation study.\n\n"
            f"Topic: {topic}\n"
            f"Survey file: {survey_path}\n"
            f"Output prefix: {output_prefix}\n"
            f"Number of personas: {self.config.num_personas}\n\n"
            f"Execute all steps: generate personas, simulate responses, analyze results, and export the dataset."
        )

        messages = [{"role": "user", "content": user_message}]
        summary = self._run_tool_loop(messages)

        return {
            "summary": summary,
            "personas": self._personas,
            "responses": self._responses,
            "analysis": self._analysis,
        }

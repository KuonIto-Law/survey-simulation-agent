import json
import anthropic
from models.persona import Persona
from models.survey import Survey, SurveyResponse, QuestionResponse
from config import Config

RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "responses": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "question_id": {"type": "string"},
                    "answer": {"type": "string"},
                    "reasoning": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["question_id", "answer", "reasoning", "confidence"],
            },
        },
        "overall_notes": {"type": "string"},
    },
    "required": ["responses", "overall_notes"],
}

SYSTEM_PROMPT = """You are simulating survey responses for a computational social science study.
You will be given a detailed persona description and must answer survey questions exactly as that persona would.

Your reasoning must reflect the persona's:
- Political orientation and key issues they care about
- Educational background and media consumption habits
- Personal experiences described in their narrative
- Core values and personality traits

Answer authentically — including any inconsistencies, uncertainties, or emotional reactions that make the persona human.
For Likert scales: provide an integer (1=strongly disagree, 5=strongly agree for 5-point; 1-7 for 7-point).
For multiple choice: provide the exact option text.
For binary questions: "yes" or "no".
For open-ended questions: write as the persona would naturally speak."""


def _build_persona_context(persona: Persona) -> str:
    d = persona.demographics
    p = persona.political_profile
    m = persona.media_profile
    return (
        f"PERSONA: {persona.name} (ID: {persona.id})\n\n"
        f"DEMOGRAPHICS:\n"
        f"  Age: {d.age}, Gender: {d.gender}\n"
        f"  Education: {d.education.replace('_', ' ')}\n"
        f"  Occupation: {d.occupation}\n"
        f"  Location: {d.region}, {d.country} ({d.urban_rural})\n"
        f"  Income: {d.income_bracket.replace('_', ' ')}\n\n"
        f"POLITICAL PROFILE:\n"
        f"  Orientation: {p.orientation.replace('_', ' ')} (strength: {p.strength})\n"
        f"  Key issues: {', '.join(p.key_issues)}\n"
        f"  Party: {p.party_affiliation or 'None/Independent'}\n"
        f"  Voting frequency: {p.voting_frequency}\n\n"
        f"MEDIA & INFORMATION:\n"
        f"  Primary sources: {', '.join(m.primary_sources)}\n"
        f"  Social media use: {m.social_media_use}\n"
        f"  Trust in media: {m.trust_in_media.replace('_', ' ')}\n\n"
        f"CORE VALUES: {', '.join(persona.core_values)}\n"
        f"PERSONALITY: {', '.join(persona.personality_traits)}\n\n"
        f"BACKGROUND:\n{persona.background_narrative}"
    )


def _build_questions_text(survey: Survey) -> str:
    lines = [f"SURVEY: {survey.title}\n{survey.description}\n\nQUESTIONS:"]
    for q in survey.questions:
        lines.append(f"\n[{q.id}] {q.text}")
        lines.append(f"  Type: {q.type}")
        if q.options:
            lines.append(f"  Options: {' | '.join(q.options)}")
        if q.likert_anchors:
            lines.append(f"  Scale: 1={q.likert_anchors[0]} ... {'5' if q.type == 'likert_5' else '7'}={q.likert_anchors[1]}")
    return "\n".join(lines)


class RespondentAgent:
    def __init__(self, config: Config):
        self.config = config
        self.client = anthropic.Anthropic(api_key=config.anthropic_api_key)

    def simulate_response(self, persona: Persona, survey: Survey) -> SurveyResponse:
        persona_ctx = _build_persona_context(persona)
        questions_txt = _build_questions_text(survey)

        user_message = (
            f"{persona_ctx}\n\n"
            f"{'=' * 60}\n\n"
            f"{questions_txt}\n\n"
            f"Answer all questions as this persona. Use adaptive reasoning to deeply consider "
            f"how their background, values, and beliefs shape each response."
        )

        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            thinking={"type": "adaptive"},
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
            output_config={
                "format": {
                    "type": "json_schema",
                    "schema": RESPONSE_SCHEMA,
                }
            },
        )

        text_block = next(b for b in response.content if b.type == "text")
        raw = json.loads(text_block.text)

        def _coerce_answer(r: dict) -> dict:
            ans = r["answer"]
            try:
                r["answer"] = int(ans)
            except (ValueError, TypeError):
                pass
            return r

        question_responses = [QuestionResponse(**_coerce_answer(r)) for r in raw["responses"]]
        return SurveyResponse(
            persona_id=persona.id,
            survey_id=survey.id,
            responses=question_responses,
            overall_notes=raw.get("overall_notes", ""),
        )

    def simulate_batch(self, personas: list[Persona], survey: Survey) -> list[SurveyResponse]:
        return [self.simulate_response(p, survey) for p in personas]

import statistics
import anthropic
from models.persona import Persona
from models.survey import Survey, SurveyResponse
from config import Config

SYSTEM_PROMPT = """You are a computational social scientist analyzing survey simulation results.
Your role is to identify substantive patterns in how different demographic and political groups responded,
highlight polarization, consensus, and surprising findings, and situate results within existing CSS literature.

Focus on:
- Political polarization patterns across questions
- Demographic correlates (age, education, urban/rural divides)
- Consistency vs. contradiction within response clusters
- Methodological observations about the simulation quality

Write in academic prose suitable for a research report. Be specific — cite exact score differences."""


def _compute_statistics(
    survey: Survey, responses: list[SurveyResponse], personas: list[Persona]
) -> dict:
    persona_map = {p.id: p for p in personas}
    stats: dict = {"by_question": {}, "by_group": {}}

    for question in survey.questions:
        qid = question.id
        if question.type not in ("likert_5", "likert_7"):
            continue

        all_answers = []
        by_orientation: dict[str, list[int]] = {}

        for sr in responses:
            resp = next((r for r in sr.responses if r.question_id == qid), None)
            if resp is None or not isinstance(resp.answer, (int, float)):
                continue

            val = int(resp.answer)
            all_answers.append(val)

            p = persona_map.get(sr.persona_id)
            if p:
                orient = p.political_profile.orientation
                by_orientation.setdefault(orient, []).append(val)

        if all_answers:
            stats["by_question"][qid] = {
                "mean": round(statistics.mean(all_answers), 2),
                "stdev": round(statistics.stdev(all_answers), 2) if len(all_answers) > 1 else 0.0,
                "n": len(all_answers),
                "by_orientation": {
                    orient: round(statistics.mean(vals), 2)
                    for orient, vals in by_orientation.items()
                },
            }

    return stats


class AnalysisAgent:
    def __init__(self, config: Config):
        self.config = config
        self.client = anthropic.Anthropic(api_key=config.anthropic_api_key)

    def analyze(
        self,
        survey: Survey,
        responses: list[SurveyResponse],
        personas: list[Persona],
    ) -> dict:
        stats = _compute_statistics(survey, responses, personas)

        stats_summary = []
        for qid, qstats in stats["by_question"].items():
            question = next(q for q in survey.questions if q.id == qid)
            stats_summary.append(
                f"Q{qid} '{question.text[:60]}...': mean={qstats['mean']}, sd={qstats['stdev']}, n={qstats['n']}"
            )
            for orient, mean in qstats["by_orientation"].items():
                stats_summary.append(f"  {orient}: {mean}")

        persona_summary = []
        for sr in responses:
            p = personas[next(i for i, x in enumerate(personas) if x.id == sr.persona_id)]
            persona_summary.append(
                f"- {p.name} ({p.demographics.age}yo, {p.political_profile.orientation}, "
                f"{p.demographics.country}): "
                + ", ".join(
                    f"Q{r.question_id}={r.answer}" for r in sr.responses
                )
            )

        user_message = (
            f"Survey: {survey.title}\n\n"
            f"QUANTITATIVE STATISTICS:\n" + "\n".join(stats_summary) + "\n\n"
            f"INDIVIDUAL RESPONSES SUMMARY:\n" + "\n".join(persona_summary) + "\n\n"
            f"Please write a structured analysis report covering:\n"
            f"1. Overall response patterns and consensus areas\n"
            f"2. Political polarization (compare left vs. right orientations)\n"
            f"3. Demographic correlates (age, education, urban/rural)\n"
            f"4. Notable outliers or unexpected patterns\n"
            f"5. Implications for public opinion research on this topic"
        )

        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            thinking={"type": "adaptive"},
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user_message}],
        )

        text_block = next(b for b in response.content if b.type == "text")
        return {
            "statistics": stats,
            "narrative_analysis": text_block.text,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }

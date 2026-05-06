import json
import random
import anthropic
from models.persona import Persona
from config import Config

PERSONA_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "personas": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string"},
                    "name": {"type": "string"},
                    "demographics": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "age": {"type": "integer"},
                            "gender": {"type": "string", "enum": ["male", "female", "non-binary", "prefer_not_to_say"]},
                            "education": {"type": "string", "enum": ["no_high_school", "high_school", "some_college", "bachelor", "master", "doctorate"]},
                            "occupation": {"type": "string"},
                            "country": {"type": "string"},
                            "region": {"type": "string"},
                            "urban_rural": {"type": "string", "enum": ["urban", "suburban", "rural"]},
                            "income_bracket": {"type": "string", "enum": ["low", "lower_middle", "middle", "upper_middle", "high"]},
                        },
                        "required": ["age", "gender", "education", "occupation", "country", "region", "urban_rural", "income_bracket"],
                    },
                    "political_profile": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "orientation": {"type": "string", "enum": ["far_left", "left", "center_left", "center", "center_right", "right", "far_right"]},
                            "strength": {"type": "string", "enum": ["weak", "moderate", "strong"]},
                            "key_issues": {"type": "array", "items": {"type": "string"}},
                            "party_affiliation": {"type": ["string", "null"]},
                            "voting_frequency": {"type": "string", "enum": ["never", "rarely", "sometimes", "usually", "always"]},
                        },
                        "required": ["orientation", "strength", "key_issues", "party_affiliation", "voting_frequency"],
                    },
                    "media_profile": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "primary_sources": {"type": "array", "items": {"type": "string"}},
                            "social_media_use": {"type": "string", "enum": ["none", "low", "moderate", "high"]},
                            "trust_in_media": {"type": "string", "enum": ["very_low", "low", "moderate", "high", "very_high"]},
                        },
                        "required": ["primary_sources", "social_media_use", "trust_in_media"],
                    },
                    "core_values": {"type": "array", "items": {"type": "string"}},
                    "personality_traits": {"type": "array", "items": {"type": "string"}},
                    "background_narrative": {"type": "string"},
                },
                "required": ["id", "name", "demographics", "political_profile", "media_profile", "core_values", "personality_traits", "background_narrative"],
            },
        }
    },
    "required": ["personas"],
}

SYSTEM_PROMPT = """You are a computational social scientist specializing in demographic modeling and survey methodology.
Your task is to generate realistic, internally coherent synthetic personas for survey simulation research.

Each persona must:
- Have internally consistent demographic, political, and media consumption profiles
- Reflect real-world population diversity (avoid stereotypes while respecting statistical patterns)
- Include a detailed background narrative grounding their worldview
- Represent a range of political orientations, education levels, regions, and life experiences

This data is used for academic research on public opinion formation. Generate personas with scientific rigor."""


class PersonaAgent:
    def __init__(self, config: Config):
        self.config = config
        self.client = anthropic.Anthropic(api_key=config.anthropic_api_key)

    def generate(self, topic: str, n: int | None = None) -> list[Persona]:
        count = n or self.config.num_personas
        rng = random.Random(self.config.seed)
        seed_val = rng.randint(1000, 9999)

        user_message = (
            f"Generate {count} diverse synthetic personas for a survey study on: {topic}\n\n"
            f"Reproducibility seed: {seed_val}\n\n"
            f"Ensure maximum diversity across: political orientation, age (18-80), education, "
            f"occupation, country/region, urban vs rural, and income. "
            f"Each persona must have a coherent background narrative (at least 2 sentences) "
            f"explaining how their experiences shaped their worldview."
        )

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
            messages=[{"role": "user", "content": user_message}],
            output_config={
                "format": {
                    "type": "json_schema",
                    "schema": PERSONA_SCHEMA,
                }
            },
        )

        raw = json.loads(response.content[0].text)
        return [Persona(**p) for p in raw["personas"]]

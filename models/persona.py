from pydantic import BaseModel, Field
from typing import Literal


class Demographics(BaseModel):
    age: int = Field(..., ge=18, le=90)
    gender: Literal["male", "female", "non-binary", "prefer_not_to_say"]
    education: Literal["no_high_school", "high_school", "some_college", "bachelor", "master", "doctorate"]
    occupation: str
    country: str
    region: str
    urban_rural: Literal["urban", "suburban", "rural"]
    income_bracket: Literal["low", "lower_middle", "middle", "upper_middle", "high"]


class PoliticalProfile(BaseModel):
    orientation: Literal["far_left", "left", "center_left", "center", "center_right", "right", "far_right"]
    strength: Literal["weak", "moderate", "strong"]
    key_issues: list[str] = Field(..., min_length=1, max_length=5)
    party_affiliation: str | None = None
    voting_frequency: Literal["never", "rarely", "sometimes", "usually", "always"]


class MediaProfile(BaseModel):
    primary_sources: list[str] = Field(..., min_length=1, max_length=8)
    social_media_use: Literal["none", "low", "moderate", "high"]
    trust_in_media: Literal["very_low", "low", "moderate", "high", "very_high"]


class Persona(BaseModel):
    id: str
    name: str
    demographics: Demographics
    political_profile: PoliticalProfile
    media_profile: MediaProfile
    core_values: list[str] = Field(..., min_length=2, max_length=6)
    personality_traits: list[str] = Field(..., min_length=2, max_length=5)
    background_narrative: str = Field(..., min_length=50)

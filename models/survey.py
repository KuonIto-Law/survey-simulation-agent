from pydantic import BaseModel, Field
from typing import Literal, Union


class SurveyQuestion(BaseModel):
    id: str
    text: str
    type: Literal["likert_5", "likert_7", "multiple_choice", "open_ended", "binary"]
    options: list[str] | None = None
    likert_anchors: tuple[str, str] | None = None


class Survey(BaseModel):
    id: str
    title: str
    description: str
    questions: list[SurveyQuestion]


class QuestionResponse(BaseModel):
    question_id: str
    answer: Union[int, str]
    reasoning: str = Field(..., min_length=20)
    confidence: float = Field(..., ge=0.0, le=1.0)


class SurveyResponse(BaseModel):
    persona_id: str
    survey_id: str
    responses: list[QuestionResponse]
    overall_notes: str = ""

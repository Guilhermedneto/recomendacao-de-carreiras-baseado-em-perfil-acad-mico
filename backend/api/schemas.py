from pydantic import BaseModel, Field
from typing import List


class StudentInput(BaseModel):
    gender: int = Field(..., ge=0, le=1, description="0 = masculino, 1 = feminino")
    part_time_job: int = Field(..., ge=0, le=1, description="0 = nao, 1 = sim")
    absence_days: int = Field(..., ge=0, description="Dias de falta")
    extracurricular_activities: int = Field(..., ge=0, le=1, description="0 = nao, 1 = sim")
    weekly_self_study_hours: int = Field(..., ge=0, description="Horas de estudo autonomo por semana")
    math_score: int = Field(..., ge=0, le=100, description="Nota de matematica")
    history_score: int = Field(..., ge=0, le=100, description="Nota de historia")
    physics_score: int = Field(..., ge=0, le=100, description="Nota de fisica")
    chemistry_score: int = Field(..., ge=0, le=100, description="Nota de quimica")
    biology_score: int = Field(..., ge=0, le=100, description="Nota de biologia")
    english_score: int = Field(..., ge=0, le=100, description="Nota de ingles")
    geography_score: int = Field(..., ge=0, le=100, description="Nota de geografia")

    model_config = {
        "json_schema_extra": {
            "example": {
                "gender": 1,
                "part_time_job": 0,
                "absence_days": 2,
                "extracurricular_activities": 1,
                "weekly_self_study_hours": 20,
                "math_score": 90,
                "history_score": 75,
                "physics_score": 88,
                "chemistry_score": 85,
                "biology_score": 92,
                "english_score": 78,
                "geography_score": 80
            }
        }
    }


class CareerProbability(BaseModel):
    career: str
    probability: float


class PredictionResponse(BaseModel):
    recommended_career: str
    confidence: float = Field(..., description="Confianca da predicao (0 a 1)")
    top_5: List[CareerProbability] = Field(..., description="Top 5 carreiras mais provaveis")

export interface StudentInput {
  gender: number;
  part_time_job: number;
  absence_days: number;
  extracurricular_activities: number;
  weekly_self_study_hours: number;
  math_score: number;
  history_score: number;
  physics_score: number;
  chemistry_score: number;
  biology_score: number;
  english_score: number;
  geography_score: number;
}

export interface CareerProbability {
  career: string;
  probability: number;
}

export interface PredictionResponse {
  recommended_career: string;
  confidence: number;
  top_5: CareerProbability[];
}

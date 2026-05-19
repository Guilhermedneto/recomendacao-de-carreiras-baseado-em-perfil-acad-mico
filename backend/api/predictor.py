import os
import json
import joblib
import numpy as np
import tensorflow as tf
from api.schemas import StudentInput, PredictionResponse, CareerProbability

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVE_DIR  = os.path.join(BASE_DIR, "model", "saved")
PROC_DIR  = os.path.join(BASE_DIR, "data", "processed")

# Carregados uma vez na inicializacao da API
_model         = None
_scaler        = None
_label_encoder = None
_feature_names = None


def load_artifacts():
    global _model, _scaler, _label_encoder, _feature_names

    _model         = tf.keras.models.load_model(os.path.join(SAVE_DIR, "career_model.keras"))
    _scaler        = joblib.load(os.path.join(PROC_DIR, "scaler.pkl"))
    _label_encoder = joblib.load(os.path.join(PROC_DIR, "label_encoder.pkl"))

    with open(os.path.join(PROC_DIR, "feature_names.json")) as f:
        _feature_names = json.load(f)

    print(f"Modelo carregado | {len(_label_encoder.classes_)} carreiras")


def predict(student: StudentInput) -> PredictionResponse:
    values = [getattr(student, feat) for feat in _feature_names]
    X = np.array(values, dtype=np.float32).reshape(1, -1)
    X = _scaler.transform(X)

    probs = _model.predict(X, verbose=0)[0]

    top5_idx = np.argsort(probs)[::-1][:5]
    top5 = [
        CareerProbability(
            career=_label_encoder.classes_[i],
            probability=round(float(probs[i]), 4)
        )
        for i in top5_idx
    ]

    best_idx = int(np.argmax(probs))
    return PredictionResponse(
        recommended_career=_label_encoder.classes_[best_idx],
        confidence=round(float(probs[best_idx]), 4),
        top_5=top5,
    )

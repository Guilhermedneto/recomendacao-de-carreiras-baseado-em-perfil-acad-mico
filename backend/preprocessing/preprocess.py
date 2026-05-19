"""
Passo 1 — Pré-processamento dos dados
--------------------------------------
O que este script faz:
  1. Carrega o dataset bruto
  2. Remove colunas irrelevantes para o modelo (id, nome, email)
  3. Codifica variáveis categóricas (gender, booleans, career_aspiration)
  4. Normaliza as features numéricas (notas, horas de estudo, faltas)
  5. Divide em treino (80%) e teste (20%)
  6. Salva os artefatos em backend/data/processed/

Artefatos gerados:
  - X_train.npy, X_test.npy   → features normalizadas
  - y_train.npy, y_test.npy   → labels codificadas
  - scaler.pkl                → MinMaxScaler para uso no modelo/API
  - label_encoder.pkl         → LabelEncoder para decodificar predições
  - feature_names.json        → ordem exata das features de entrada
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "data", "dataset.csv")
OUT_DIR  = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Carregamento
# ---------------------------------------------------------------------------
df = pd.read_csv(RAW_PATH)
print(f"Dataset carregado: {df.shape[0]} linhas, {df.shape[1]} colunas")

# ---------------------------------------------------------------------------
# 2. Remoção de colunas não preditivas
# ---------------------------------------------------------------------------
df = df.drop(columns=["id", "first_name", "last_name", "email"])

# ---------------------------------------------------------------------------
# 2b. Remoção de registros sem carreira definida
# ---------------------------------------------------------------------------
before = len(df)
df = df[df["career_aspiration"] != "Unknown"].reset_index(drop=True)
print(f"Removidos {before - len(df)} registros 'Unknown' | Restantes: {len(df)}")

# ---------------------------------------------------------------------------
# 3. Codificação de variáveis categóricas e booleanas
# ---------------------------------------------------------------------------
# gender: male → 0 | female → 1
df["gender"] = df["gender"].map({"male": 0, "female": 1})

# booleans (TRUE/FALSE como string ou bool)
for col in ["part_time_job", "extracurricular_activities"]:
    df[col] = df[col].map({True: 1, False: 0, "TRUE": 1, "FALSE": 0})

# target: career_aspiration → inteiro
label_encoder = LabelEncoder()
df["career_aspiration"] = label_encoder.fit_transform(df["career_aspiration"])
print(f"Classes ({len(label_encoder.classes_)}): {list(label_encoder.classes_)}")

# ---------------------------------------------------------------------------
# 4. Separação features / target
# ---------------------------------------------------------------------------
FEATURE_COLS = [
    "gender",
    "part_time_job",
    "absence_days",
    "extracurricular_activities",
    "weekly_self_study_hours",
    "math_score",
    "history_score",
    "physics_score",
    "chemistry_score",
    "biology_score",
    "english_score",
    "geography_score",
]

X = df[FEATURE_COLS].values.astype(np.float32)
y = df["career_aspiration"].values.astype(np.int32)

# ---------------------------------------------------------------------------
# 5. Normalização (MinMaxScaler → valores entre 0 e 1)
# ---------------------------------------------------------------------------
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

# ---------------------------------------------------------------------------
# 6. Divisão treino / teste (80% / 20%, estratificado pela classe)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print(f"Treino : {X_train.shape[0]} amostras")
print(f"Teste  : {X_test.shape[0]} amostras")

# ---------------------------------------------------------------------------
# 7. Persistência dos artefatos
# ---------------------------------------------------------------------------
np.save(os.path.join(OUT_DIR, "X_train.npy"), X_train)
np.save(os.path.join(OUT_DIR, "X_test.npy"),  X_test)
np.save(os.path.join(OUT_DIR, "y_train.npy"), y_train)
np.save(os.path.join(OUT_DIR, "y_test.npy"),  y_test)

joblib.dump(scaler,        os.path.join(OUT_DIR, "scaler.pkl"))
joblib.dump(label_encoder, os.path.join(OUT_DIR, "label_encoder.pkl"))

with open(os.path.join(OUT_DIR, "feature_names.json"), "w") as f:
    json.dump(FEATURE_COLS, f, indent=2)

print(f"\nArtefatos salvos em: {OUT_DIR}")
print("Pré-processamento concluído.")

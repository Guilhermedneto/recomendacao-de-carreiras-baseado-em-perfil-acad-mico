from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import StudentInput, PredictionResponse
from api import predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor.load_artifacts()
    yield


app = FastAPI(
    title="Career Recommendation API",
    description="Recomendacao de carreira baseada em perfil academico usando rede neural.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "Career Recommendation API online"}


@app.get("/careers", tags=["Info"])
def list_careers():
    """Retorna a lista de todas as carreiras que o modelo pode recomendar."""
    return {"careers": list(predictor._label_encoder.classes_)}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(student: StudentInput):
    """
    Recebe o perfil de um aluno e retorna a carreira recomendada
    junto com as 5 mais provaveis e o nivel de confianca.
    """
    try:
        return predictor.predict(student)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

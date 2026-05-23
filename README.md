# Career Compass — Sistema de Recomendação de Carreiras

> Trabalho 01 — Pós-Graduação · Sistemas de Recomendação com Redes Neurais

Sistema completo de recomendação de carreiras baseado em perfil acadêmico, utilizando rede neural treinada com TensorFlow/Keras, API REST em FastAPI e interface web em Angular 19.

---

## Visão Geral

A partir de dados acadêmicos de um aluno (notas por disciplina, horas de estudo, faltas e perfil pessoal), o sistema prediz a carreira profissional mais adequada entre **16 opções**, retornando também as 5 mais prováveis com seus respectivos percentuais de confiança.

```
Perfil do aluno  →  Rede Neural  →  Carreira recomendada + Top 5
```

---

## Resultados do Modelo

| Arquitetura | Acurácia (teste) | Loss |
|---|---|---|
| 128 → 64 → 32 | 65,42% | 1,03 |
| 256 → 128 → 64 → 32 | 75,73% | 0,72 |
| 512 → 256 → 128 → 64 → 32 | 84,72% | 0,55 |
| **1024 → 512 → 256 → 128 → 64 → 32** | **87,54%** | **0,49** |

> Acerto aleatório seria ~6,25% (1/16). O modelo atingiu **87,54%** de acurácia no conjunto de teste.

---

## Dataset

- **Fonte:** `dataset.csv` — 6.000 registros de alunos da Gsling Academy
- **Campos:** id, nome, email, gênero, emprego de meio período, dias de falta, atividades extracurriculares, horas de estudo semanal, notas em 7 disciplinas, aspiração de carreira
- **Pré-processamento:**
  - Removidos 669 registros com `career_aspiration == "Unknown"`
  - **5.331 registros utilizados** no treinamento
  - Divisão: **80% treino (4.264)** / **20% teste (1.067)**
  - Normalização: `MinMaxScaler` (valores entre 0 e 1)
  - Codificação: `LabelEncoder` para as 16 carreiras

### Carreiras disponíveis

| Inglês | Português |
|---|---|
| Accountant | Contador(a) |
| Artist | Artista |
| Banker | Bancário(a) |
| Business Owner | Empresário(a) |
| Construction Engineer | Engenheiro(a) Civil |
| Designer | Designer |
| Doctor | Médico(a) |
| Game Developer | Desenvolvedor(a) de Jogos |
| Government Officer | Servidor(a) Público(a) |
| Lawyer | Advogado(a) |
| Real Estate Developer | Corretor(a) Imobiliário(a) |
| Scientist | Cientista |
| Software Engineer | Engenheiro(a) de Software |
| Stock Investor | Investidor(a) |
| Teacher | Professor(a) |
| Writer | Escritor(a) |

---

## Arquitetura do Projeto

```
trabalho-01-sistema-de-recomendacao/
│
├── dataset.csv                        # Dataset original
│
├── backend/
│   ├── requirements.txt               # Dependências Python
│   │
│   ├── data/
│   │   ├── dataset.csv                # Cópia do dataset
│   │   └── processed/                 # Artefatos gerados pelo pré-processamento
│   │       ├── X_train.npy            # Features de treino (4.264 × 12)
│   │       ├── X_test.npy             # Features de teste  (1.067 × 12)
│   │       ├── y_train.npy            # Labels de treino
│   │       ├── y_test.npy             # Labels de teste
│   │       ├── scaler.pkl             # MinMaxScaler serializado
│   │       ├── label_encoder.pkl      # LabelEncoder serializado
│   │       └── feature_names.json     # Ordem das 12 features de entrada
│   │
│   ├── preprocessing/
│   │   └── preprocess.py              # Limpeza, normalização e split
│   │
│   ├── model/
│   │   ├── train.py                   # Arquitetura, treinamento e gráficos
│   │   └── saved/
│   │       ├── career_model.keras     # Modelo treinado (não versionado)
│   │       ├── training_history.json  # Histórico de loss/acurácia por época
│   │       ├── plot_loss.png          # Gráfico de loss (treino vs validação)
│   │       ├── plot_accuracy.png      # Gráfico de acurácia (treino vs validação)
│   │       └── plot_lr.png            # Gráfico da taxa de aprendizado
│   │
│   └── api/
│       ├── main.py                    # FastAPI — rotas e CORS
│       ├── predictor.py               # Carregamento do modelo e predição
│       └── schemas.py                 # Modelos Pydantic (request/response)
│
└── frontend/
    └── career-compass/                # Aplicação Angular 19
        └── src/app/
            ├── app.component.*        # Componente principal (form + resultado)
            ├── models/
            │   └── career.model.ts    # Interfaces TypeScript
            └── services/
                └── career.service.ts  # Serviço HTTP
```

---

## Rede Neural

### Arquitetura final

```
Input(12) → Dense(1024, ReLU) → BatchNorm → Dropout(0.4)
          → Dense(512,  ReLU) → BatchNorm → Dropout(0.3)
          → Dense(256,  ReLU) → BatchNorm → Dropout(0.2)
          → Dense(128,  ReLU) → BatchNorm → Dropout(0.2)
          → Dense(64,   ReLU) → BatchNorm → Dropout(0.1)
          → Dense(32,   ReLU)
          → Dense(16, Softmax)
```

**Total de parâmetros treináveis:** ~710.000

### Técnicas utilizadas

- **BatchNormalization** — estabiliza e acelera o treinamento
- **Dropout** — regularização para evitar overfitting
- **EarlyStopping** — interrompe ao parar de melhorar (patience=20)
- **ReduceLROnPlateau** — reduz a taxa de aprendizado automaticamente (patience=8)
- **Otimizador:** Adam (lr inicial = 0.001)
- **Loss:** Sparse Categorical Cross-Entropy

### Gráficos de treinamento

Os gráficos são gerados automaticamente após o treinamento em `backend/model/saved/`:

| Gráfico | Descrição |
|---|---|
| `plot_accuracy.png` | Acurácia por época — treino vs validação |
| `plot_loss.png` | Loss por época — treino vs validação |
| `plot_lr.png` | Evolução da taxa de aprendizado |

---

## API REST

Rodando em `http://localhost:8000` · Documentação interativa em `/docs`

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/` | Health check |
| `GET` | `/careers` | Lista as 16 carreiras disponíveis |
| `POST` | `/predict` | Recebe perfil e retorna carreira recomendada |

### Exemplo de requisição

```json
POST /predict
{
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
```

### Exemplo de resposta

```json
{
  "recommended_career": "Doctor",
  "confidence": 0.5015,
  "top_5": [
    { "career": "Doctor",           "probability": 0.5015 },
    { "career": "Software Engineer","probability": 0.4501 },
    { "career": "Scientist",        "probability": 0.0365 },
    { "career": "Banker",           "probability": 0.0055 },
    { "career": "Stock Investor",   "probability": 0.0028 }
  ]
}
```

---

## Como Executar

### Pré-requisitos

- Python 3.11+
- Node.js 18+ e Angular CLI 19
- Git

### 1. Clonar o repositório

```bash
git clone https://github.com/Guilhermedneto/pos-unipds-sistema-recomendacao.git
cd pos-unipds-sistema-recomendacao
```

### 2. Backend — pré-processamento e treinamento

```bash
cd backend

# Instalar dependências
pip install -r requirements.txt

# Pré-processar os dados (gera artefatos em data/processed/)
python preprocessing/preprocess.py

# Treinar o modelo (gera modelo e gráficos em model/saved/)
python model/train.py
```

### 3. Backend — subir a API

```bash
# Ainda dentro de backend/
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

API disponível em `http://localhost:8000`
Documentação Swagger em `http://localhost:8000/docs`

### 4. Frontend — subir a interface

```bash
cd frontend/career-compass

# Instalar dependências
npm install

# Subir servidor de desenvolvimento
ng serve
```

Interface disponível em `http://localhost:4200`

---

## Features da Interface

- **Formulário interativo** com toggles, sliders e cards de notas
- **Indicador de nota** por disciplina (verde ≥80 / amarelo ≥50 / vermelho <50)
- **Estado de loading** com spinner durante a consulta
- **Resultado animado** com carreira recomendada em destaque
- **Top 5 carreiras** com barras de probabilidade animadas
- **Badge de confiança** (Alta / Média / Baixa)
- **Nomes em português** para todas as carreiras

---

## Tecnologias

| Camada | Tecnologia |
|---|---|
| ML / Treinamento | Python 3.13 · TensorFlow 2.21 · Keras |
| Pré-processamento | scikit-learn · pandas · NumPy |
| Visualização | Matplotlib |
| API | FastAPI · Uvicorn · Pydantic |
| Frontend | Angular 19 · TypeScript · SCSS |

---

## Autor

**Guilherme Neto**
Pós-Graduação — Sistemas de Recomendação

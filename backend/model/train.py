"""
Passo 2 - Treinamento da Rede Neural
--------------------------------------
Arquitetura:
  - Entrada : 12 features normalizadas
  - Camada 1: Dense(256, ReLU) + BatchNormalization + Dropout(0.4)
  - Camada 2: Dense(128, ReLU) + BatchNormalization + Dropout(0.3)
  - Camada 3: Dense(64,  ReLU) + BatchNormalization + Dropout(0.2)
  - Camada 4: Dense(32,  ReLU)
  - Saida   : Dense(16, Softmax) -> probabilidade para cada carreira

Tecnicas utilizadas:
  - BatchNormalization: estabiliza e acelera o treinamento
  - Dropout: regularizacao para evitar overfitting
  - EarlyStopping: para o treino quando a val_loss nao melhora
  - ReduceLROnPlateau: reduz a taxa de aprendizado automaticamente

Artefatos gerados em backend/model/saved/:
  - career_model.keras       -> modelo treinado
  - training_history.json    -> historico por epoca
  - plot_loss.png            -> grafico de loss (treino x validacao)
  - plot_accuracy.png        -> grafico de acuracia (treino x validacao)
  - plot_lr.png              -> grafico da taxa de aprendizado
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")  # sem janela interativa, salva direto em arquivo
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ---------------------------------------------------------------------------
# Caminhos
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
SAVE_DIR = os.path.join(BASE_DIR, "model", "saved")
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Carregamento dos dados pre-processados
# ---------------------------------------------------------------------------
X_train = np.load(os.path.join(PROC_DIR, "X_train.npy"))
X_test  = np.load(os.path.join(PROC_DIR, "X_test.npy"))
y_train = np.load(os.path.join(PROC_DIR, "y_train.npy"))
y_test  = np.load(os.path.join(PROC_DIR, "y_test.npy"))

NUM_FEATURES = X_train.shape[1]
NUM_CLASSES  = len(np.unique(y_train))

print(f"Features de entrada : {NUM_FEATURES}")
print(f"Classes (carreiras) : {NUM_CLASSES}")
print(f"Amostras de treino  : {X_train.shape[0]}")
print(f"Amostras de teste   : {X_test.shape[0]}")

# ---------------------------------------------------------------------------
# 2. Arquitetura ampliada
#    12 -> 1024 -> 512 -> 256 -> 128 -> 64 -> 32 -> 16
# ---------------------------------------------------------------------------
def build_model(num_features: int, num_classes: int) -> keras.Model:
    inputs = keras.Input(shape=(num_features,), name="features")

    x = layers.Dense(1024, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(128, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)

    x = layers.Dense(64, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.1)(x)

    x = layers.Dense(32, activation="relu")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="career")(x)

    return keras.Model(inputs=inputs, outputs=outputs, name="career_recommender")

model = build_model(NUM_FEATURES, NUM_CLASSES)
model.summary()

# ---------------------------------------------------------------------------
# 3. Compilacao
# ---------------------------------------------------------------------------
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

# ---------------------------------------------------------------------------
# 4. Callbacks
# ---------------------------------------------------------------------------
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=20,
        restore_best_weights=True,
        verbose=1,
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=8,
        min_lr=1e-6,
        verbose=1,
    ),
]

# ---------------------------------------------------------------------------
# 5. Treinamento
# ---------------------------------------------------------------------------
print("\nIniciando treinamento...\n")
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=200,
    batch_size=32,
    callbacks=callbacks,
    verbose=1,
)

# ---------------------------------------------------------------------------
# 6. Avaliacao no conjunto de teste
# ---------------------------------------------------------------------------
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nResultados no conjunto de TESTE:")
print(f"  Loss    : {loss:.4f}")
print(f"  Acuracia: {accuracy * 100:.2f}%")

# ---------------------------------------------------------------------------
# 7. Graficos de treinamento
# ---------------------------------------------------------------------------
epochs_range = range(1, len(history.history["loss"]) + 1)

STYLE = {
    "train_color": "#4C72B0",
    "val_color":   "#DD8452",
    "bg":          "#F8F9FA",
    "grid":        "#DEE2E6",
}

def save_plot(fig, filename):
    path = os.path.join(SAVE_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafico salvo: {path}")

# --- Loss ---
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor(STYLE["bg"])
ax.set_facecolor(STYLE["bg"])
ax.plot(epochs_range, history.history["loss"],     color=STYLE["train_color"], linewidth=2, label="Treino")
ax.plot(epochs_range, history.history["val_loss"], color=STYLE["val_color"],   linewidth=2, label="Validacao", linestyle="--")
best_epoch = int(np.argmin(history.history["val_loss"])) + 1
ax.axvline(best_epoch, color="gray", linestyle=":", linewidth=1.5, label=f"Melhor epoca ({best_epoch})")
ax.set_title("Loss por Epoca", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Epoca")
ax.set_ylabel("Loss (Cross-Entropy)")
ax.legend()
ax.grid(color=STYLE["grid"], linewidth=0.8)
save_plot(fig, "plot_loss.png")

# --- Acuracia ---
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor(STYLE["bg"])
ax.set_facecolor(STYLE["bg"])
ax.plot(epochs_range, [v * 100 for v in history.history["accuracy"]],     color=STYLE["train_color"], linewidth=2, label="Treino")
ax.plot(epochs_range, [v * 100 for v in history.history["val_accuracy"]], color=STYLE["val_color"],   linewidth=2, label="Validacao", linestyle="--")
ax.axvline(best_epoch, color="gray", linestyle=":", linewidth=1.5, label=f"Melhor epoca ({best_epoch})")
ax.set_title("Acuracia por Epoca", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Epoca")
ax.set_ylabel("Acuracia (%)")
ax.legend()
ax.grid(color=STYLE["grid"], linewidth=0.8)
save_plot(fig, "plot_accuracy.png")

# --- Taxa de aprendizado ---
if "learning_rate" in history.history:
    fig, ax = plt.subplots(figsize=(10, 4))
    fig.patch.set_facecolor(STYLE["bg"])
    ax.set_facecolor(STYLE["bg"])
    ax.plot(epochs_range, history.history["learning_rate"], color="#2CA02C", linewidth=2)
    ax.set_title("Taxa de Aprendizado por Epoca", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Epoca")
    ax.set_ylabel("Learning Rate")
    ax.set_yscale("log")
    ax.grid(color=STYLE["grid"], linewidth=0.8)
    save_plot(fig, "plot_lr.png")

# ---------------------------------------------------------------------------
# 8. Persistencia
# ---------------------------------------------------------------------------
model_path = os.path.join(SAVE_DIR, "career_model.keras")
model.save(model_path)
print(f"Modelo salvo: {model_path}")

history_path = os.path.join(SAVE_DIR, "training_history.json")
with open(history_path, "w") as f:
    json.dump(
        {k: [float(v) for v in vals] for k, vals in history.history.items()},
        f,
        indent=2,
    )
print(f"Historico salvo: {history_path}")
print("\nTreinamento concluido.")

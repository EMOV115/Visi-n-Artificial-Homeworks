"""
Clasificación binaria: Student Depression Dataset
Dataset: https://www.kaggle.com/datasets/hopesb/student-depression-dataset
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import kagglehub
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             precision_recall_curve)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks

# 1. Descargar dataset
print("Descargando dataset...")
path = kagglehub.dataset_download("hopesb/student-depression-dataset")
print("Ruta:", path)

# 2. Buscar el archivo CSV
csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
if not csv_files:
    raise FileNotFoundError("No se encontró archivo CSV en el dataset")
csv_path = os.path.join(path, csv_files[0])
print("Cargando:", csv_path)

# 3. Cargar datos
df = pd.read_csv(csv_path)

target_col = 'Depression'  
if target_col not in df.columns:
    raise ValueError(f"Columna '{target_col}' no encontrada. Columnas disponibles: {df.columns.tolist()}")


X = df.drop(columns=[target_col])
y = df[target_col].values


numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

print(f"Variables numéricas: {numerical_cols}")
print(f"Variables categóricas: {categorical_cols}")

numerical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])


categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ])

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.15/0.85, random_state=42, stratify=y_temp)

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)

print(f"Train: {X_train_processed.shape}, Val: {X_val_processed.shape}, Test: {X_test_processed.shape}")


def crear_modelo(arquitectura, input_dim):
    model = keras.Sequential()
    model.add(layers.Input(shape=(input_dim,)))
    for unidades in arquitectura:
        model.add(layers.Dense(unidades, activation='relu'))
    model.add(layers.Dense(1, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy',
                  metrics=['accuracy', keras.metrics.AUC(name='auc')])
    return model

arquitecturas = [
    [64],
    [128, 64],
    [256, 128, 64]
]
modelos = [crear_modelo(arch, X_train_processed.shape[1]) for arch in arquitecturas]

early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=10,
                                     restore_best_weights=True)
historiales = []
for i, model in enumerate(modelos):
    print(f"\n--- Entrenando modelo {i+1} ---")
    history = model.fit(
        X_train_processed, y_train,
        validation_data=(X_val_processed, y_val),
        epochs=100, batch_size=32,
        callbacks=[early_stop], verbose=1
    )
    historiales.append(history)

resultados = []
umbral_default = 0.5

for i, model in enumerate(modelos):
    print(f"\n=== Modelo {i+1} ===")
    y_proba = model.predict(X_test_processed).ravel()
    y_pred = (y_proba >= umbral_default).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    print(f"Matriz de confusión:\n{cm}")
    print(f"Precisión: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}, PR-AUC: {pr_auc:.4f}")

    resultados.append({
        'modelo': i+1,
        'precision_05': precision,
        'recall_05': recall,
        'f1_05': f1,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'y_proba': y_proba
    })

plt.figure(figsize=(15, 5))

for idx, res in enumerate(resultados):
    y_proba = res['y_proba']
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]

    print(f"\nModelo {idx+1}: Mejor umbral según F1 = {best_threshold:.3f} (F1={best_f1:.4f})")
    res['mejor_umbral'] = best_threshold
    res['precision_opt'] = precisions[best_idx]
    res['recall_opt'] = recalls[best_idx]
    res['f1_opt'] = best_f1

    # Gráfico
    plt.subplot(1, 3, idx+1)
    plt.plot(thresholds, precisions[:-1], 'b-', label='Precisión')
    plt.plot(thresholds, recalls[:-1], 'r-', label='Recall')
    plt.axvline(best_threshold, color='g', linestyle='--', label=f'Umbral óptimo ({best_threshold:.2f})')
    plt.xlabel('Umbral')
    plt.ylabel('Valor')
    plt.title(f'Modelo {idx+1} - Precisión/Recall vs Umbral')
    plt.legend()
    plt.grid(True)

plt.tight_layout()
plt.show()

#  Resumen 
print("\nRESUMEN ")
df_res = pd.DataFrame(resultados)
df_res.drop('y_proba', axis=1, inplace=True)
print(df_res.to_string())
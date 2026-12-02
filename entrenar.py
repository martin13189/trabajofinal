import glob
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split, cross_val_score

from comun import FEATURES, NIVELES, tipo_deporte, nivel_participacion

# 1. Cargar TODOS los CSV de la serie (puedes agregar otros años con el mismo formato)
archivos = sorted(glob.glob("*equipos_part_act_dep*.csv"))
print("Archivos usados:", archivos)
df = pd.concat([pd.read_csv(a, encoding="utf-8-sig") for a in archivos], ignore_index=True)

# 2. Limpieza
df = df.dropna()
df["disciplina"] = df["disciplina"].str.strip()
for c in ["equipos", "hombres", "mujeres", "participantes"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna()
print(f"Registros limpios: {len(df)}")

# 3. Ingeniería de variables
df["tipo_deporte"] = df["disciplina"].apply(tipo_deporte)
df["pct_mujeres"] = (df["mujeres"] / df["participantes"].replace(0, pd.NA)).fillna(0).astype(float)
df["nivel"] = df["participantes"].apply(nivel_participacion)  # variable objetivo

X = df[FEATURES]
y = df["nivel"]
print("Distribución de clases:\n", y.map(NIVELES).value_counts())

# 4. Entrenamiento 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
modelo = RandomForestClassifier(n_estimators=200, random_state=42)
modelo.fit(X_train, y_train)

# 5. Evaluación
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")
print(classification_report(y_test, y_pred, zero_division=0))

cv = cross_val_score(RandomForestClassifier(n_estimators=200, random_state=42), X, y, cv=3)
print(f"Validación cruzada (3 folds): {cv.mean() * 100:.2f}%")

# 6. Exportar modelo final entrenado con todos los datos
modelo.fit(X, y)
joblib.dump(modelo, "modelo_deporte.pkl")
print("✅ Modelo exportado como modelo_deporte.pkl")

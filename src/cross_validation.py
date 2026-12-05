
import pandas as pd
import os
import joblib

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.svm import SVC

# Chemins du projet
BASE_DIR = "C:/Users/Toma/Desktop/tekupIng4/ML/bank_marketing_ml"
DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Charger les données d'entraînement AVANT preprocessing
X_train = pd.read_csv(
    os.path.join(DATA_DIR, "X_train.csv")
)

y_train = pd.read_csv(
    os.path.join(DATA_DIR, "y_train.csv")
).squeeze()

# Charger le préprocesseur créé précédemment
preprocessor = joblib.load(
    os.path.join(MODEL_DIR, "preprocessor.joblib")
)

print("X_train :", X_train.shape)
print("y_train :", y_train.shape)
print("Données chargées avec succès !")

# Créer une validation croisée stratifiée à 5 folds
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)



# Créer une pipeline : preprocessing puis SVM
pipeline_svm = Pipeline([
    ("preprocessing", preprocessor),
    ("model", SVC(
        kernel="linear",
        C=1.0,
        gamma="scale",
        class_weight="balanced",
        random_state=42
    ))
])

# Définir les métriques à calculer
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1"
}

# Effectuer la validation croisée
cv_results = cross_validate(
    pipeline_svm,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    n_jobs=1
)

# Afficher la moyenne des résultats
print("\n===== VALIDATION CROISEE SVM =====")

for metric in scoring.keys():
    scores = cv_results["test_" + metric]

    print(
        metric,
        ":",
        round(scores.mean(), 4),
        "+/-",
        round(scores.std(), 4)
    )

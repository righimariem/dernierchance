
# Importation des bibliothèques nécessaires
import pandas as pd
import os
import joblib

# =====================================================
# 1. CONFIGURATION DU PROJET
# =====================================================

# Chemin principal du projet
BASE_DIR = "C:/Users/Toma/Desktop/tekupIng4/ML/bank_marketing_ml"

# Chemin du dossier contenant les données préparées
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")


# =====================================================
# 2. CHARGEMENT DES DONNEES
# =====================================================

# Chargement des variables explicatives d'entraînement
X_train = joblib.load(
    os.path.join(PROCESSED_DIR, "X_train_processed.joblib")
)
#We use joblib.load() instead of pd.read_csv() because our preprocessed files are .joblib files.

# Chargement des variables explicatives de test
X_test = joblib.load(
    os.path.join(PROCESSED_DIR, "X_test_processed.joblib")
)

# Chargement de la variable cible d'entraînement
y_train = joblib.load(
    os.path.join(PROCESSED_DIR, "y_train_processed.joblib")
)

# Chargement de la variable cible de test
y_test = joblib.load(
    os.path.join(PROCESSED_DIR, "y_test_processed.joblib")
)


# =====================================================
# 3. AFFICHAGE DES INFORMATIONS
# =====================================================

print("TRAINING DATA")
print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("\nTEST DATA")
print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# =====================================================
# 4. IMPORTATION DES ALGORITHMES
# =====================================================

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# =====================================================
# 5. CREATION DES MODELES
# =====================================================

# Modèle 1 : Régression logistique
# class_weight="balanced" permet de mieux gérer le déséquilibre des classes
model_lr = LogisticRegression(
    class_weight="balanced", #Attribue plus d'importance à la classe minoritaire.
    max_iter=1000, #Permet à l'algorithme d'avoir suffisamment d'itérations pour converger.
    random_state=42 #Fixe la graine aléatoire lorsqu'il y a des opérations aléatoires.	Permet de reproduire les mêmes résultats.
)

# Modèle 2 : Arbre de décision
model_dt = DecisionTreeClassifier(
    class_weight="balanced",
    random_state=42
)

# Modèle 3 : Forêt aléatoire
model_rf = RandomForestClassifier(
    class_weight="balanced",
    n_estimators=100, #construit 100 arbres de décision dans la forêt.
    random_state=42,
    n_jobs=-1
)

# =====================================================
# 6. ENTRAINEMENT DES MODELES
# =====================================================

# Apprentissage à partir des données d'entraînement
model_lr.fit(X_train, y_train)
model_dt.fit(X_train, y_train)
model_rf.fit(X_train, y_train)

print("Les trois modèles ont été entraînés avec succès.")

# =====================================================
# 7. PREDICTION
# =====================================================

# Prédictions avec les trois modèles
y_pred_lr = model_lr.predict(X_test)
y_pred_dt = model_dt.predict(X_test)
y_pred_rf = model_rf.predict(X_test)

print("Les prédictions ont été effectuées avec succès.")
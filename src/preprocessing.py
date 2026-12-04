
import pandas as pd
import os
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

import numpy as np
from scipy import sparse

# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = "C:/Users/Toma/Desktop/tekupIng4/ML/bank_marketing_ml"

PROCESSED_DIR = os.path.join(
    BASE_DIR, "data", "processed"
)

MODELS_DIR = os.path.join(
    BASE_DIR, "models"
)

os.makedirs(MODELS_DIR, exist_ok=True)


# =====================================================
# 2. LOAD TRAIN AND TEST DATA
# =====================================================

X_train = pd.read_csv(
    os.path.join(PROCESSED_DIR, "X_train.csv")
)

X_test = pd.read_csv(
    os.path.join(PROCESSED_DIR, "X_test.csv")
)

y_train = pd.read_csv(
    os.path.join(PROCESSED_DIR, "y_train.csv")
).squeeze("columns")

#La méthode .squeeze("columns") transforme un DataFrame qui contient une seule colonne en une Series Pandas.
#Pourquoi ? Parce que la variable cible doit être représentée comme une seule série de valeurs :
#0
#0
#1
#0
#1
#...
#Cela facilite son utilisation avec Scikit-learn.



y_test = pd.read_csv(
    os.path.join(PROCESSED_DIR, "y_test.csv")
).squeeze("columns")


print("=" * 50)
print("DATA LOADED")
print("=" * 50)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)


# =====================================================
# 3. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# =====================================================

numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=["number"]
).columns.tolist()

print("\nNumerical features:")
print(numerical_features)

print("\nCategorical features:")
print(categorical_features)


# =====================================================
# 4. NUMERICAL PREPROCESSING
# =====================================================

numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
#Pourquoi choisir la médiane plutôt que la moyenne ?
#Parce que la médiane est moins sensible aux valeurs extrêmes.


# =====================================================
# 5. CATEGORICAL PREPROCESSING
# =====================================================

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# =====================================================
# 6. COMBINE BOTH PIPELINES
# =====================================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features)
    ]
)


# =====================================================
# 7. FIT ON TRAINING DATA AND TRANSFORM BOTH SETS
# =====================================================

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


# =====================================================
# 8. SAVE PREPROCESSOR AND PROCESSED DATA
# =====================================================

joblib.dump(
    preprocessor,
    os.path.join(MODELS_DIR, "preprocessor.joblib")
)

joblib.dump(
    X_train_processed,
    os.path.join(PROCESSED_DIR, "X_train_processed.joblib")
)

joblib.dump(
    X_test_processed,
    os.path.join(PROCESSED_DIR, "X_test_processed.joblib")
)

joblib.dump(
    y_train,
    os.path.join(PROCESSED_DIR, "y_train_processed.joblib")
)

joblib.dump(
    y_test,
    os.path.join(PROCESSED_DIR, "y_test_processed.joblib")
)


# =====================================================
# 9. DISPLAY RESULTS
# =====================================================

print("\n" + "=" * 50)
print("PREPROCESSING COMPLETED")
print("=" * 50)

print("Original training shape:", X_train.shape)
print("Processed training shape:", X_train_processed.shape)

print("Original test shape:", X_test.shape)
print("Processed test shape:", X_test_processed.shape)

print("\nMissing values before preprocessing:")
print(X_train.isnull().sum().sum())

# Check missing values after preprocessing
if sparse.issparse(X_train_processed):
    missing_values = np.isnan(X_train_processed.data).sum()
else:
    missing_values = np.isnan(X_train_processed).sum()

print("\nMissing values after preprocessing:")
print(missing_values)

print("\nPreprocessor saved successfully!")
print("Processed datasets saved successfully!")

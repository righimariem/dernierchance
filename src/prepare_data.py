
import pandas as pd
import os

from sklearn.model_selection import train_test_split

# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = "C:/Users/Toma/Desktop/tekupIng4/ML/bank_marketing_ml"

DATA_PATH = os.path.join(
    BASE_DIR, "data", "bank_marketing_clean.csv"
)

PROCESSED_DIR = os.path.join(
    BASE_DIR, "data", "processed"
)

os.makedirs(PROCESSED_DIR, exist_ok=True)


# =====================================================
# 2. LOAD CLEANED DATASET
# =====================================================

df = pd.read_csv(DATA_PATH, sep=";")

print("=" * 50)
print("INITIAL DATASET")
print("=" * 50)

print("Shape:", df.shape)


# =====================================================
# 3. CREATE PREVIOUS CONTACT INDICATOR
# =====================================================

# pdays = 999 means no previous contact
df["previously_contacted"] = (
    df["pdays"] != 999
).astype(int)

# Replace the special value 999 with NaN
df["pdays"] = df["pdays"].replace(999, float("nan"))

print("\nPrevious contact distribution:")
print(df["previously_contacted"].value_counts())


# =====================================================
# 4. REMOVE UNAVAILABLE / LEAKAGE FEATURES
# =====================================================

columns_to_drop = ["duration", "campaign"]

df = df.drop(columns=columns_to_drop)

print("\nRemoved columns:", columns_to_drop)


# =====================================================
# 5. SEPARATE FEATURES AND TARGET
# =====================================================

X = df.drop(columns=["y"])

# Encode target
y = df["y"].map({
    "no": 0,
    "yes": 1
})

print("\nTarget distribution:")
print(y.value_counts())


# =====================================================
# 6. TRAIN / TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# =====================================================
# 7. SAVE PREPARED DATA
# =====================================================

X_train.to_csv(
    os.path.join(PROCESSED_DIR, "X_train.csv"),
    index=False
)

X_test.to_csv(
    os.path.join(PROCESSED_DIR, "X_test.csv"),
    index=False
)

y_train.to_csv(
    os.path.join(PROCESSED_DIR, "y_train.csv"),
    index=False
)

y_test.to_csv(
    os.path.join(PROCESSED_DIR, "y_test.csv"),
    index=False
)


# =====================================================
# 8. DISPLAY RESULTS
# =====================================================

print("\n" + "=" * 50)
print("DATA PREPARATION COMPLETED")
print("=" * 50)

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("\ny_train distribution:")
print(y_train.value_counts(normalize=True) * 100)

print("\ny_test distribution:")
print(y_test.value_counts(normalize=True) * 100)

print("\nMissing values in X_train:")
print(X_train.isnull().sum())

print("\nFiles saved in:", PROCESSED_DIR)

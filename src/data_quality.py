
import pandas as pd

# Load dataset
df = pd.read_csv("C:/Users/Toma/Desktop/tekupIng4/ML/bank_marketing_ml/data/bank-additional-full.csv", sep=";")

# 1. Check unknown values
print("========== UNKNOWN VALUES ==========")

for col in df.select_dtypes(include="object").columns:
    count = (df[col] == "unknown").sum()

    if count > 0:
        percentage = count / len(df) * 100
        print(f"{col}: {count} ({percentage:.2f}%)")


# 2. Check duplicate rows
print("\n========== DUPLICATES ==========")
print("Duplicate rows:", df.duplicated().sum())


# 3. Investigate pdays
print("\n========== PDAYS ==========")
print(df["pdays"].value_counts().head(10))


# 4. Investigate target distribution
print("\n========== TARGET ==========")
print(df["y"].value_counts(normalize=True) * 100)


# 5. Check numerical columns
print("\n========== NUMERICAL SUMMARY ==========")
print(df.select_dtypes(include="number").describe().T)

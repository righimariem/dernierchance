
import pandas as pd

# 1. Load original dataset
df = pd.read_csv(
    "C:/Users/Toma/Desktop/tekupIng4/ML/bank_marketing_ml/data/bank-additional-full.csv",
    sep=";"
)

print("Original dataset:", df.shape)

# 2. Count duplicate rows
duplicates = df.duplicated().sum()
print("Duplicate rows found:", duplicates)

# 3. Remove exact duplicates
df_clean = df.drop_duplicates().copy()

# 4. Verify cleaning
print("\nCleaned dataset:", df_clean.shape)
print("Remaining duplicates:", df_clean.duplicated().sum())

# 5. Save cleaned dataset
df_clean.to_csv(
    "C:/Users/Toma/Desktop/tekupIng4/ML/bank_marketing_ml/data/bank_marketing_clean.csv",
    sep=";",
    index=False
)

print("\nCleaned dataset saved successfully!")

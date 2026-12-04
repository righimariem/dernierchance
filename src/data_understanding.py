import pandas as pd
#import numpy as np

# Load dataset
df = pd.read_csv(
    "C:/Users/Toma/Desktop/tekupIng4/ML/bank_marketing_ml/data/bank-additional-full.csv",
    sep=";"
)

# Basic information
print("DATASET SHAPE:")
print(df.shape)

print("\nFIRST 5 ROWS:")
print(df.head())

print("\nDATASET INFORMATION:")
print(df.info())

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nTARGET DISTRIBUTION:")
print(df["y"].value_counts())

print("\nSTATISTICAL SUMMARY:")
print(df.describe())
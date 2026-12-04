
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

BASE_DIR = "C:/Users/Toma/Desktop/tekupIng4/ML/bank_marketing_ml"

DATA_PATH = os.path.join(
    BASE_DIR, "data", "bank_marketing_clean.csv"
)

FIGURES_DIR = os.path.join(
    BASE_DIR, "reports", "figures"
)

# Create figures directory if it doesn't exist
os.makedirs(FIGURES_DIR, exist_ok=True)

# Configure visualization style
sns.set_theme(style="whitegrid")

# =====================================================
# 2. LOAD CLEANED DATASET
# =====================================================

df = pd.read_csv(DATA_PATH, sep=";")

print("=" * 50)
print("DATASET INFORMATION")
print("=" * 50)

print("Dataset shape:", df.shape)
print("Number of observations:", df.shape[0])
print("Number of variables:", df.shape[1])


# =====================================================
# 3. TARGET VARIABLE DISTRIBUTION
# =====================================================

print("\n" + "=" * 50)
print("TARGET DISTRIBUTION")
print("=" * 50)

print(df["y"].value_counts())
print("\nPercentages:")
print((df["y"].value_counts(normalize=True) * 100).round(2))

plt.figure(figsize=(7, 5))

sns.countplot(
    data=df,
    x="y",
    hue="y",
    legend=False
)

plt.title("Distribution of the Target Variable")
plt.xlabel("Subscription")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES_DIR, "target_distribution.png"),
    dpi=300
)
plt.show()


# =====================================================
# 4. SUBSCRIPTION RATE BY JOB
# =====================================================

print("\n" + "=" * 50)
print("SUBSCRIPTION RATE BY JOB")
print("=" * 50)

job_rate = (
    df.groupby("job")["y"]
    .apply(lambda x: (x == "yes").mean() * 100)
    .sort_values(ascending=False)
)

print(job_rate.round(2))

plt.figure(figsize=(10, 6))

sns.barplot(
    x=job_rate.values,
    y=job_rate.index
)

plt.title("Subscription Rate by Job")
plt.xlabel("Subscription Rate (%)")
plt.ylabel("Job")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES_DIR, "subscription_by_job.png"),
    dpi=300
)
plt.show()


# =====================================================
# 5. AGE DISTRIBUTION BY SUBSCRIPTION
# =====================================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="age",
    hue="y",
    bins=30,
    kde=True,
    element="step"
)

plt.title("Age Distribution by Subscription")
plt.xlabel("Age")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES_DIR, "age_distribution.png"),
    dpi=300
)
plt.show()


# =====================================================
# 6. NUMBER OF CONTACTS BY SUBSCRIPTION
# =====================================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="y",
    y="campaign",
    hue="y",
    legend=False
)

plt.title("Number of Contacts During the Campaign")
plt.xlabel("Subscription")
plt.ylabel("Number of Contacts")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES_DIR, "campaign_contacts.png"),
    dpi=300
)
plt.show()


# =====================================================
# 7. PREVIOUS CAMPAIGN OUTCOME
# =====================================================

print("\n" + "=" * 50)
print("SUBSCRIPTION RATE BY PREVIOUS CAMPAIGN OUTCOME")
print("=" * 50)

poutcome_rate = (
    df.groupby("poutcome")["y"]
    .apply(lambda x: (x == "yes").mean() * 100)
    .sort_values(ascending=False)
)

print(poutcome_rate.round(2))

plt.figure(figsize=(8, 5))

sns.barplot(
    x=poutcome_rate.index,
    y=poutcome_rate.values
)

plt.title("Subscription Rate by Previous Campaign Outcome")
plt.xlabel("Previous Campaign Outcome")
plt.ylabel("Subscription Rate (%)")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES_DIR, "poutcome_subscription.png"),
    dpi=300
)
plt.show()


# =====================================================
# 8. CORRELATION BETWEEN NUMERICAL VARIABLES
# =====================================================

numerical_df = df.select_dtypes(include="number")

correlation_matrix = numerical_df.corr()

plt.figure(figsize=(12, 9))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Correlation Matrix of Numerical Variables")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES_DIR, "correlation_matrix.png"),
    dpi=300
)
plt.show()


# =====================================================
# 9. CALL DURATION ANALYSIS
# EXPLORATORY ONLY - WILL NOT BE USED IN MODEL
# =====================================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="y",
    y="duration",
    hue="y",
    legend=False
)

plt.title("Call Duration by Subscription")
plt.xlabel("Subscription")
plt.ylabel("Duration (seconds)")

plt.tight_layout()
plt.savefig(
    os.path.join(FIGURES_DIR, "duration_analysis.png"),
    dpi=300
)
plt.show()


# =====================================================
# 10. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 50)
print("EDA COMPLETED SUCCESSFULLY!")
print("=" * 50)

print("Dataset used:", DATA_PATH)
print("Number of graphs generated: 7")
print("Graphs saved in:", FIGURES_DIR)

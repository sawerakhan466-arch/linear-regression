
# ==========================================
# STEP 1: IMPORT LIBRARIES
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# ==========================================
# STEP 2: LOAD DATASET
# ==========================================

df = pd.read_csv("C:/Users/sawera hussain/Desktop/datasets/Student_Performance.csv")

print("Dataset Loaded Successfully!")
print(df.head())


# ==========================================
# STEP 3: BASIC DATASET INFORMATION
# ==========================================

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe(include="all"))

print("\nColumn Names:")
print(df.columns.tolist())


# ==========================================
# STEP 4: CHECK MISSING VALUES
# ==========================================

print("\nMissing Values:")
print(df.isnull().sum())

print("\nMissing Values Percentage:")
print((df.isnull().sum() / len(df)) * 100)


# ==========================================
# STEP 5: REMOVE DUPLICATE ROWS
# ==========================================

print("\nDuplicate Rows:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("Duplicates Removed!")


# ==========================================
# STEP 6: HANDLE MISSING VALUES
# ==========================================

# Separate numerical and categorical columns

numerical_cols = df.select_dtypes(
    include=np.number
).columns

categorical_cols = df.select_dtypes(
    include=["object", "category", "bool"]
).columns


# Fill numerical missing values with median

for col in numerical_cols:
    df[col] = df[col].fillna(df[col].median())


# Fill categorical missing values with mode

for col in categorical_cols:
    if df[col].isnull().any():
        mode_value = df[col].mode()

        if not mode_value.empty:
            df[col] = df[col].fillna(mode_value[0])


print("\nMissing Values After Handling:")
print(df.isnull().sum())


# ==========================================
# STEP 7: CHECK AND REMOVE EXTRA SPACES
# ==========================================

for col in categorical_cols:
    df[col] = df[col].apply(
        lambda x: x.strip() if isinstance(x, str) else x
    )

print("\nExtra Spaces Removed!")


# ==========================================
# STEP 8: ENCODE CATEGORICAL DATA
# ==========================================

df_encoded = df.copy()

label_encoders = {}

for col in categorical_cols:

    le = LabelEncoder()

    df_encoded[col] = le.fit_transform(
        df_encoded[col].astype(str)
    )

    label_encoders[col] = le


print("\nCategorical Columns Encoded!")
print(df_encoded.head())


# ==========================================
# STEP 9: FEATURE SCALING
# ==========================================

scaler = StandardScaler()

df_scaled = df_encoded.copy()

if len(numerical_cols) > 0:

    df_scaled[numerical_cols] = scaler.fit_transform(
        df_encoded[numerical_cols]
    )


print("\nFeature Scaling Completed!")
print(df_scaled.head())


# ==========================================
# STEP 10: FINAL DATASET CHECK
# ==========================================

print("\nFinal Dataset Shape:")
print(df_scaled.shape)

print("\nRemaining Missing Values:")
print(df_scaled.isnull().sum().sum())

print("\nFinal Dataset Information:")
df_scaled.info()


# ==========================================
# STEP 11: SAVE PREPROCESSED DATASET
# ==========================================

df_scaled.to_csv(
    "preprocessed_dataset.csv",
    index=False
)

print("\nPreprocessed Dataset Saved Successfully!")


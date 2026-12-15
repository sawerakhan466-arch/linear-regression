
# ============================================
# STUDENT PERFORMANCE DATASET
# COMPLETE EDA AND VISUALIZATION
# ============================================

# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Graph style
sns.set_style("whitegrid")

# STEP 2: LOAD DATASET

df = pd.read_csv("C:/Users/sawera hussain/Desktop/datasets/Student_Performance.csv")

print("\n========== DATASET LOADED ==========")
print(df.head())


# STEP 3: DATASET INFORMATION

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe(include="all"))

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())


# STEP 4: CREATE VISUALIZATION FOLDER

os.makedirs("Visualizations", exist_ok=True)


# STEP 5: SEPARATE NUMERICAL AND CATEGORICAL COLUMNS

numerical_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

categorical_cols = df.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumerical Columns:", numerical_cols)
print("\nCategorical Columns:", categorical_cols)


# STEP 6: HISTOGRAMS

if numerical_cols:

    df[numerical_cols].hist(
        figsize=(14, 10),
        bins=20,
        edgecolor="black"
    )

    plt.suptitle("Histograms of Numerical Features")
    plt.tight_layout()

    plt.savefig("Visualizations/histograms.png")
    plt.show()


# STEP 7: BOXPLOTS

if numerical_cols:

    plt.figure(figsize=(14, 7))

    sns.boxplot(data=df[numerical_cols])

    plt.title("Boxplot - Outlier Detection")
    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig("Visualizations/boxplot.png")
    plt.show()


# STEP 8: CORRELATION HEATMAP

if len(numerical_cols) > 1:

    plt.figure(figsize=(10, 7))

    correlation = df[numerical_cols].corr()

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()

    plt.savefig("Visualizations/heatmap.png")
    plt.show()


# STEP 9: CATEGORICAL COUNT PLOTS

for col in categorical_cols:

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x=col
    )

    plt.title(f"Count Plot - {col}")
    plt.xticks(rotation=45)

    plt.tight_layout()

    plt.savefig(
        f"Visualizations/countplot_{col}.png"
    )

    plt.show()


# STEP 10: SCATTER PLOTS

target = "Performance Index"

if target in numerical_cols:

    for col in numerical_cols:

        if col != target:

            plt.figure(figsize=(7, 5))

            sns.scatterplot(
                data=df,
                x=col,
                y=target
            )

            plt.title(f"{col} vs {target}")

            plt.tight_layout()

            plt.savefig(
                f"Visualizations/scatter_{col}.png"
            )

            plt.show()

else:
    print("\nPerformance Index column not found!")


# STEP 11: PAIRPLOT

if len(numerical_cols) >= 2:

    pair = sns.pairplot(
        df[numerical_cols]
    )

    pair.fig.suptitle(
        "Pairplot of Numerical Features",
        y=1.02
    )

    pair.savefig("Visualizations/pairplot.png")

    plt.show()


# STEP 12: MISSING VALUES VISUALIZATION

plt.figure(figsize=(10, 5))

sns.heatmap(
    df.isnull(),
    cbar=False,
    cmap="viridis"
)

plt.title("Missing Values Visualization")

plt.tight_layout()

plt.savefig("Visualizations/missing_values.png")

plt.show()


# STEP 13: FINAL SUMMARY

print("\n========== EDA SUMMARY ==========")

print("Total Rows:", df.shape[0])
print("Total Columns:", df.shape[1])

print("Numerical Features:", len(numerical_cols))
print("Categorical Features:", len(categorical_cols))

print("Total Missing Values:", df.isnull().sum().sum())
print("Total Duplicate Rows:", df.duplicated().sum())

print("\nAll Visualizations Saved Successfully!")

print("Check your Visualizations folder.")

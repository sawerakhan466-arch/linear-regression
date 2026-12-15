
# ==================================================
# STUDENT PERFORMANCE DATASET - MACHINE LEARNING
# LINEAR REGRESSION, KNN, DECISION TREE
# ==================================================


# STEP 1: IMPORT LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# STEP 2: LOAD DATASET

df = pd.read_csv("../Student_Performance.csv")

print("\n========== DATASET LOADED ==========")

print(df.head())
print("\nDataset Shape:", df.shape)


# STEP 3: SELECT FEATURES AND TARGET

target = "Performance Index"

if target not in df.columns:
    raise ValueError(f"Target column '{target}' not found!")

# Remove rows with missing target values
df = df.dropna(subset=[target]).copy()

X = df.drop(columns=[target])
y = pd.to_numeric(df[target], errors="coerce")

# Remove invalid target values
valid_rows = y.notna()

X = X.loc[valid_rows]
y = y.loc[valid_rows]

print("\nFeatures:")
print(X.columns.tolist())

print("\nTarget:", target)


# STEP 4: IDENTIFY NUMERICAL AND CATEGORICAL FEATURES

numerical_cols = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_cols = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumerical Columns:", numerical_cols)
print("\nCategorical Columns:", categorical_cols)


# STEP 5: TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# STEP 6: PREPROCESSING PIPELINES

# Numerical preprocessing for Linear Regression and KNN

numeric_scaled = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# Numerical preprocessing for Decision Tree

numeric_tree = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])


# Categorical preprocessing

categorical_process = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])


def create_preprocessor(numeric_pipeline):

    return ColumnTransformer(transformers=[
        ("num", numeric_pipeline, numerical_cols),
        ("cat", categorical_process, categorical_cols)
    ])


# STEP 7: DEFINE MODELS

models = {

    "Linear Regression": Pipeline(steps=[
        ("preprocessing", create_preprocessor(numeric_scaled)),
        ("model", LinearRegression())
    ]),

    "KNN": Pipeline(steps=[
        ("preprocessing", create_preprocessor(numeric_scaled)),
        ("model", KNeighborsRegressor(n_neighbors=5))
    ]),

    "Decision Tree": Pipeline(steps=[
        ("preprocessing", create_preprocessor(numeric_tree)),
        ("model", DecisionTreeRegressor(
            max_depth=5,
            random_state=42
        ))
    ])

}


# STEP 8: TRAIN AND EVALUATE MODELS

results = []
predictions = {}

# Create output folder
os.makedirs("Model_Results", exist_ok=True)


for name, model in models.items():

    print("\n================================")
    print("MODEL:", name)
    print("================================")

    # Train model
    model.fit(X_train, y_train)

    print("Model Training Completed!")

    # Save trained model
    filename = name.replace(" ", "_")

    joblib.dump(
        model,
        f"Model_Results/{filename}.pkl"
    )

    print(f"{name} saved successfully!")

    # Make predictions
    y_pred = model.predict(X_test)

    predictions[name] = y_pred

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)

    mse = mean_squared_error(y_test, y_pred)

    rmse = np.sqrt(mse)

    r2 = r2_score(y_test, y_pred)

    # Display results
    print("\nMAE:", round(mae, 4))
    print("MSE:", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    # Store results
    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })


    # Actual vs Predicted Visualization

    plt.figure(figsize=(7, 5))

    plt.scatter(y_test, y_pred, alpha=0.6)

    min_value = min(y_test.min(), y_pred.min())
    max_value = max(y_test.max(), y_pred.max())

    plt.plot(
        [min_value, max_value],
        [min_value, max_value],
        linestyle="--"
    )

    plt.xlabel("Actual Performance Index")
    plt.ylabel("Predicted Performance Index")

    plt.title(f"Actual vs Predicted - {name}")

    plt.tight_layout()

    plt.savefig(
        f"Model_Results/{filename}_prediction.png"
    )

    plt.show()

    plt.close()


# STEP 9: MODEL COMPARISON

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")

print(results_df.round(4))

results_df.to_csv(
    "Model_Results/model_comparison.csv",
    index=False
)


# STEP 10: COMPARE R2 SCORES

plt.figure(figsize=(9, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="R2 Score"
)

plt.title("Model Performance Comparison (R2 Score)")
plt.ylabel("R2 Score")

plt.tight_layout()

plt.savefig("Model_Results/model_comparison.png")

plt.show()

plt.close()


# STEP 11: COMPARE ERRORS (MAE)

plt.figure(figsize=(9, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="MAE"
)

plt.title("Model Error Comparison (MAE)")
plt.ylabel("Mean Absolute Error")

plt.tight_layout()

plt.savefig("Model_Results/error_comparison.png")

plt.show()

plt.close()


# STEP 12: BEST MODEL

best_model = results_df.sort_values(
    by="R2 Score",
    ascending=False
).iloc[0]

print("\n========== BEST MODEL ==========")

print("Best Model:", best_model["Model"])
print("R2 Score:", round(best_model["R2 Score"], 4))
print("MAE:", round(best_model["MAE"], 4))


# STEP 13: FINAL CHECK

print("\n========== MODELING COMPLETED ==========")

print("\nGenerated Files:")

for root, dirs, files in os.walk("Model_Results"):

    for file in files:

        print(os.path.join(root, file))


print("\nAll Modeling Tasks Completed Successfully!")

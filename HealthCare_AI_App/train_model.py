
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import LabelEncoder


# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "datasets" / "heart.csv"
MODEL_PATH = BASE_DIR / "knn_heart_model.pkl"


# -----------------------------------------
# 2. LOAD DATASET
# -----------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)
print("Available columns:", df.columns.tolist())


# -----------------------------------------
# 3. IDENTIFY TARGET
# -----------------------------------------

target_column = "HeartDisease"

if target_column not in df.columns:
    raise ValueError(
        f"Target column '{target_column}' not found."
    )

print("Detected target column:", target_column)

# Remove rows with missing target values
df = df.dropna(subset=[target_column]).copy()

X = df.drop(columns=[target_column])
y = df[target_column]


# -----------------------------------------
# 4. PREPARE TARGET
# -----------------------------------------

# Convert target labels into numeric values
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

print("\nTarget classes:", label_encoder.classes_)

if len(label_encoder.classes_) != 2:
    raise ValueError("This project expects a binary target.")


# -----------------------------------------
# 5. IDENTIFY COLUMN TYPES
# -----------------------------------------

categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

print("\nNumerical columns:", numerical_features)
print("Categorical columns:", categorical_features)


# -----------------------------------------
# 6. PREPROCESSING
# -----------------------------------------

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ]
)


# -----------------------------------------
# 7. CREATE KNN MODEL
# -----------------------------------------

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", KNeighborsClassifier(n_neighbors=5))
])


# -----------------------------------------
# 8. SPLIT DATASET
# -----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# -----------------------------------------
# 9. TRAIN MODEL
# -----------------------------------------

print("\nTraining KNN model...")

model.fit(X_train, y_train)

print("Model training completed!")


# -----------------------------------------
# 10. EVALUATE MODEL
# -----------------------------------------

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")
print(f"Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=[str(c) for c in label_encoder.classes_],
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))


# -----------------------------------------
# 11. SAVE MODEL
# -----------------------------------------

artifact = {
    "model": model,
    "features": X.columns.tolist(),
    "classes": label_encoder.classes_.tolist(),
    "label_encoder": label_encoder,
    "target_column": target_column
}

joblib.dump(artifact, MODEL_PATH)

print("\n===================================")
print("Model saved successfully!")
print("Model location:", MODEL_PATH)
print("===================================")

"""
Data Acquisition, Cleaning, and Preprocessing Pipeline
Author: Data Science Project Coordinator
Description: Demonstrates ethical PII masking, deduplication, leak-free train/test
             splitting, and Scikit-Learn ColumnTransformer preprocessing.
"""

import hashlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler


def generate_sample_raw_data(n_samples: int = 500, random_state: int = 42) -> pd.DataFrame:
    """Create a realistic raw dataset with missing values, outliers, duplicates, and PII."""
    rng = np.random.default_rng(random_state)

    data = {
        "customer_id": np.arange(1001, 1001 + n_samples),
        "customer_email": [f"user{i}@example.com" for i in range(1, n_samples + 1)],
        "age": rng.integers(18, 75, size=n_samples).astype(float),
        "annual_income": rng.normal(65000, 18000, size=n_samples),
        "credit_score": rng.integers(500, 850, size=n_samples).astype(float),
        "region": rng.choice(["North", "South", "East", "West", None], size=n_samples, p=[0.24, 0.24, 0.24, 0.23, 0.05]),
        "account_tier": rng.choice(["Basic", "Silver", "Gold", "Platinum"], size=n_samples),
        "churned": rng.choice([0, 1], size=n_samples, p=[0.78, 0.22]),
    }

    df = pd.DataFrame(data)

    # Inject realistic missing values (NaNs)
    df.loc[rng.choice(df.index, size=25, replace=False), "age"] = np.nan
    df.loc[rng.choice(df.index, size=30, replace=False), "annual_income"] = np.nan

    # Inject extreme income outliers
    outlier_indices = rng.choice(df.index, size=8, replace=False)
    df.loc[outlier_indices, "annual_income"] = df.loc[outlier_indices, "annual_income"] * 6.5

    # Inject exact duplicate rows
    duplicates = df.iloc[:10].copy()
    df = pd.concat([df, duplicates], ignore_index=True)

    return df


def anonymize_pii(value: str) -> str:
    """Hash Personally Identifiable Information (PII) using SHA-256 for GDPR/DPDP compliance."""
    if pd.isna(value):
        return value
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:16]


def clean_raw_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Perform structural cleaning, deduplication, and PII masking prior to splitting."""
    cleaned_df = df.copy()

    # 1. Remove exact duplicate records
    initial_rows = len(cleaned_df)
    cleaned_df = cleaned_df.drop_duplicates().reset_index(drop=True)
    print(f"[Cleaning] Removed {initial_rows - len(cleaned_df)} duplicate rows.")

    # 2. Pseudonymize PII column and drop raw identifiers
    cleaned_df["user_hash"] = cleaned_df["customer_email"].apply(anonymize_pii)
    cleaned_df = cleaned_df.drop(columns=["customer_id", "customer_email", "user_hash"])

    # 3. Enforce realistic domain bounds (e.g., age between 18 and 100)
    cleaned_df.loc[(cleaned_df["age"] < 18) | (cleaned_df["age"] > 100), "age"] = np.nan

    return cleaned_df


def build_preprocessing_pipeline(numeric_features: list, categorical_features: list) -> ColumnTransformer:
    """Construct a leak-free Scikit-Learn preprocessing pipeline."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),  # Resilient to extreme outliers
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )

    return preprocessor


def main():
    print("--- Step 1: Acquiring Raw Dataset ---")
    raw_df = generate_sample_raw_data(n_samples=500)
    print(f"Raw dataset shape: {raw_df.shape}")

    print("\n--- Step 2: Cleaning & Ethical PII Governance ---")
    clean_df = clean_raw_dataset(raw_df)

    # Separate features and target
    target_col = "churned"
    X = clean_df.drop(columns=[target_col])
    y = clean_df[target_col]

    # Step 3: Split data BEFORE fitting transformers to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"[Split] Train shape: {X_train.shape}, Test shape: {X_test.shape}")

    # Step 4: Fit and transform features
    numeric_cols = ["age", "annual_income", "credit_score"]
    categorical_cols = ["region", "account_tier"]

    preprocessor = build_preprocessing_pipeline(numeric_cols, categorical_cols)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()
    print(f"\n--- Step 5: Preprocessing Complete ---")
    print(f"Transformed Train Matrix Shape: {X_train_processed.shape}")
    print(f"Transformed Test Matrix Shape:  {X_test_processed.shape}")
    print(f"Output Features ({len(feature_names)}): {list(feature_names)}")


if __name__ == "__main__":
    main()

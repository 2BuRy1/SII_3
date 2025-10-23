from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


DATA_PATH = Path("Student_Performance.csv")
FIGURES_DIR = Path("figures")
TARGET_COLUMN = "Performance Index"


class LinearRegressionOLS:

    def __init__(self) -> None:
        self.coefficients: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionOLS":
        ones = np.ones((X.shape[0], 1))
        X_bias = np.hstack((ones, X))
        xtx = X_bias.T @ X_bias
        xty = X_bias.T @ y
        self.coefficients = np.linalg.pinv(xtx) @ xty
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coefficients is None:
            raise RuntimeError("Model is not fitted yet.")
        ones = np.ones((X.shape[0], 1))
        X_bias = np.hstack((ones, X))
        return X_bias @ self.coefficients


def ensure_output_dirs() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def compute_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    numeric = df.select_dtypes(include=["number"])
    stats = numeric.describe().T
    stats.to_csv(FIGURES_DIR / "descriptive_statistics.csv", float_format="%.3f")

    fig, ax = plt.subplots(figsize=(10, 4 + 0.3 * len(stats)))
    ax.axis("off")
    rounded = stats.loc[:, ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].round(2)
    table = ax.table(
        cellText=rounded.values,
        rowLabels=rounded.index,
        colLabels=rounded.columns,
        cellLoc="center",
        loc="center",
    )
    table.scale(1, 1.4)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "descriptive_statistics_table.png", dpi=300)
    plt.close(fig)
    return stats


def plot_histograms(df: pd.DataFrame) -> None:
    numeric_cols = df.select_dtypes(include=["number"]).columns
    if numeric_cols.empty:
        return
    n_cols = 2
    n_rows = int(np.ceil(len(numeric_cols) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4 * n_rows))
    axes = np.array(axes).reshape(-1)
    for ax, column in zip(axes, numeric_cols):
        ax.hist(df[column], bins=10, color="#4C72B0", edgecolor="white")
        ax.set_title(f"Histogram: {column}")
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")
    for ax in axes[len(numeric_cols):]:
        ax.axis("off")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "histograms.png", dpi=300)
    plt.close(fig)


def plot_boxplots(df: pd.DataFrame) -> None:
    numeric_cols = df.select_dtypes(include=["number"]).columns
    if numeric_cols.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.boxplot([df[col].dropna() for col in numeric_cols], labels=numeric_cols, patch_artist=True)
    ax.set_title("Boxplots of Numeric Features")
    ax.set_ylabel("Value")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "boxplots.png", dpi=300)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    numeric = df.select_dtypes(include=["number"])
    if numeric.empty:
        return
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    cax = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr.index)))
    ax.set_yticklabels(corr.index)
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Correlation Heatmap")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=300)
    plt.close(fig)


def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.copy()
    numeric_cols = df_clean.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [col for col in df_clean.columns if col not in numeric_cols]

    for col in numeric_cols:
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    for col in categorical_cols:
        mode_series = df_clean[col].mode(dropna=True)
        fill_value = mode_series.iloc[0] if not mode_series.empty else "Unknown"
        df_clean[col] = df_clean[col].fillna(fill_value)

    if categorical_cols:
        df_clean = pd.get_dummies(df_clean, columns=categorical_cols, drop_first=True)

    return df_clean


def train_test_split_df(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    rng = np.random.default_rng(random_state)
    indices = np.arange(len(df))
    rng.shuffle(indices)
    test_count = int(len(df) * test_size)
    test_indices = indices[:test_count]
    train_indices = indices[test_count:]
    train_df = df.iloc[train_indices].reset_index(drop=True)
    test_df = df.iloc[test_indices].reset_index(drop=True)
    return train_df, test_df


def standardize_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    mean = train_df.mean()
    std = train_df.std(ddof=0)
    std_replaced = std.replace(0, 1.0)
    train_scaled = (train_df - mean) / std_replaced
    test_scaled = (test_df - mean) / std_replaced
    return train_scaled, test_scaled, mean, std_replaced


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return 1 - ss_res / ss_tot


def prepare_and_evaluate_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_sets: Dict[str, Iterable[str]],
) -> pd.DataFrame:
    results: List[Dict[str, object]] = []

    y_train = train_df[TARGET_COLUMN].to_numpy()
    y_test = test_df[TARGET_COLUMN].to_numpy()

    for model_name, feature_names in feature_sets.items():
        feature_list = list(feature_names)
        missing_features = [name for name in feature_list if name not in train_df.columns]
        if missing_features:
            raise KeyError(f"Features {missing_features} not found for model '{model_name}'.")

        X_train_df = train_df[feature_list]
        X_test_df = test_df[feature_list]
        X_train_scaled, X_test_scaled, mean, std = standardize_features(X_train_df, X_test_df)

        model = LinearRegressionOLS().fit(X_train_scaled.to_numpy(), y_train)
        y_train_pred = model.predict(X_train_scaled.to_numpy())
        y_test_pred = model.predict(X_test_scaled.to_numpy())

        coefficients = {
            feature: weight
            for feature, weight in zip(feature_list, model.coefficients[1:])
        }

        results.append(
            {
                "model": model_name,
                "features": feature_list,
                "train_r2": round(r2_score(y_train, y_train_pred), 4),
                "test_r2": round(r2_score(y_test, y_test_pred), 4),
                "intercept": round(float(model.coefficients[0]), 4),
                "coefficients": {k: round(float(v), 4) for k, v in coefficients.items()},
                "feature_means": {k: round(float(v), 4) for k, v in mean.to_dict().items()},
                "feature_stds": {k: round(float(v), 4) for k, v in std.to_dict().items()},
            }
        )

    return pd.DataFrame(results)


def main() -> None:
    ensure_output_dirs()
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH.resolve()}")

    raw_df = pd.read_csv(DATA_PATH)
    print("Loaded dataset with shape:", raw_df.shape)

    stats = compute_descriptive_statistics(raw_df)
    print("\nDescriptive statistics (numeric features):")
    print(stats.round(2))

    plot_histograms(raw_df)
    plot_boxplots(raw_df)
    plot_correlation_heatmap(raw_df)
    print("\nSaved visualizations to:", FIGURES_DIR.resolve())

    processed_df = preprocess_dataframe(raw_df)
    processed_df["Study_Papers_Interaction"] = (
        processed_df["Hours Studied"] * processed_df["Sample Question Papers Practiced"]
    )

    feature_columns = [col for col in processed_df.columns if col != TARGET_COLUMN]
    print("\nAvailable feature columns after preprocessing:")
    print(feature_columns)

    train_df, test_df = train_test_split_df(processed_df, test_size=0.2, random_state=42)
    print(f"\nTraining samples: {len(train_df)}, Testing samples: {len(test_df)}")

    feature_sets = {
        "Model 1: Study + Previous": ["Hours Studied", "Previous Scores"],
        "Model 2: Add Sleep & Papers": [
            "Hours Studied",
            "Previous Scores",
            "Sleep Hours",
            "Sample Question Papers Practiced",
        ],
        "Model 3: All + Extracurricular + Synthetic": [
            "Hours Studied",
            "Previous Scores",
            "Sleep Hours",
            "Sample Question Papers Practiced",
            "Extracurricular Activities_Yes",
            "Study_Papers_Interaction",
        ],
    }

    results_df = prepare_and_evaluate_models(train_df, test_df, feature_sets)
    print("\nModel comparison (R^2 on train/test):")
    print(results_df[["model", "train_r2", "test_r2"]])

    results_path = FIGURES_DIR / "model_results.csv"
    results_df.to_csv(results_path, index=False)
    print("\nDetailed results saved to:", results_path.resolve())


if __name__ == "__main__":
    main()

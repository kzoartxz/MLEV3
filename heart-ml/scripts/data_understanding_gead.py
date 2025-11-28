"""
This module provides functions for the exploratory data analysis (EDA)
of the 'GEAD' datasets (heart_2020, heart_2022).
"""
import re
from typing import Dict, List, Tuple

import pandas as pd


def harmonize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts all column names in the DataFrame to snake_case.
    e.g., 'HeartDisease' -> 'heart_disease'

    Args:
        df (pd.DataFrame): The DataFrame with original column names.

    Returns:
        pd.DataFrame: The DataFrame with harmonized snake_case column names.
    """
    new_df = df.copy()
    new_cols = {}
    for col in new_df.columns:
        # This regex converts CamelCase and PascalCase to snake_case
        s1 = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", col)
        new_col_name = re.sub("([a-z0-9])([A-Z])", r"\1_\2", s1).lower()
        new_cols[col] = new_col_name
    new_df = new_df.rename(columns=new_cols)
    return new_df


def get_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generates descriptive statistics for the dataset.

    Args:
        df (pd.DataFrame): The GEAD dataset DataFrame.

    Returns:
        pd.DataFrame: A DataFrame containing the summary statistics.
    """
    return df.describe(include="all")


def identify_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Identifies numerical and categorical columns in the DataFrame.

    Args:
        df (pd.DataFrame): The GEAD dataset DataFrame.

    Returns:
        Tuple[List[str], List[str]]: A tuple containing two lists:
                                     - A list of numerical column names.
                                     - A list of categorical column names.
    """
    numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    return numerical_cols, categorical_cols


if __name__ == "__main__":
    # This section is for demonstration and testing
    from data_loading import load_gead_datasets

    print("--- Performing EDA on GEAD Datasets ---")
    gead_dfs = load_gead_datasets()

    for name, df in gead_dfs.items():
        print(f"\n--- EDA for: {name} ---")

        print("\nOriginal Columns:", df.columns.tolist())
        harmonized_df = harmonize_column_names(df)
        print("Harmonized Columns:", harmonized_df.columns.tolist())

        print("\n--- Summary Statistics ---")
        summary = get_summary_statistics(harmonized_df)
        print(summary.transpose())

        print("\n--- Column Types ---")
        num_cols, cat_cols = identify_column_types(harmonized_df)
        print("Numerical Columns:", num_cols)
        print("Categorical Columns:", cat_cols)
        print("-" * 50)
"""
This module provides functions for the exploratory data analysis (EDA)
of the 'Smoking & Drinking' dataset.
"""
from typing import List, Tuple

import pandas as pd


def get_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generates descriptive statistics for the dataset.

    Args:
        df (pd.DataFrame): The smoking/drinking dataset DataFrame.

    Returns:
        pd.DataFrame: A DataFrame containing the summary statistics.
    """
    return df.describe(include="all")


def identify_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Identifies numerical and categorical columns in the DataFrame.

    Args:
        df (pd.DataFrame): The smoking/drinking dataset DataFrame.

    Returns:
        Tuple[List[str], List[str]]: A tuple containing two lists:
                                     - A list of numerical column names.
                                     - A list of categorical column names.
    """
    numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    # Refine by checking uniqueness
    potential_cats = []
    for col in numerical_cols:
        if df[col].nunique() < 10:  # Using a smaller threshold here
            categorical_cols.append(col)
            potential_cats.append(col)

    numerical_cols = [col for col in numerical_cols if col not in potential_cats]

    return numerical_cols, categorical_cols


if __name__ == "__main__":
    # This section is for demonstration and testing
    from data_loading import load_smoking_drinking_dataset

    print("--- Performing EDA on Smoking & Drinking Dataset ---")
    smoking_df = load_smoking_drinking_dataset()

    print("\n--- Summary Statistics ---")
    summary = get_summary_statistics(smoking_df)
    print(summary.transpose())

    print("\n--- Column Types ---")
    num_cols, cat_cols = identify_column_types(smoking_df)
    print("Numerical Columns:", num_cols)
    print("Categorical Columns:", cat_cols)
    print("-" * 30)
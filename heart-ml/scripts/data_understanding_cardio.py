"""
This module provides functions for the exploratory data analysis (EDA)
of the 'Cardio' dataset.
"""
from typing import List, Tuple

import pandas as pd


def get_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generates descriptive statistics for the dataset.

    Args:
        df (pd.DataFrame): The cardio dataset DataFrame.

    Returns:
        pd.DataFrame: A DataFrame containing the summary statistics.
    """
    return df.describe(include="all")


def identify_column_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """
    Identifies numerical and categorical columns in the DataFrame.

    A column is considered categorical if its number of unique values is
    less than a certain threshold (e.g., 20) or if its dtype is 'object'.

    Args:
        df (pd.DataFrame): The cardio dataset DataFrame.

    Returns:
        Tuple[List[str], List[str]]: A tuple containing two lists:
                                     - A list of numerical column names.
                                     - A list of categorical column names.
    """
    numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    # Further refine by checking uniqueness for numerical columns
    # A low number of unique values might indicate a categorical feature
    potential_cats = []
    for col in numerical_cols:
        if df[col].nunique() < 20:
            categorical_cols.append(col)
            potential_cats.append(col)

    numerical_cols = [col for col in numerical_cols if col not in potential_cats]

    # Special case: 'id' is just an identifier, not a feature
    if "id" in numerical_cols:
        numerical_cols.remove("id")

    return numerical_cols, categorical_cols


if __name__ == "__main__":
    # This section is for demonstration and testing
    from data_loading import load_cardio_dataset

    print("--- Performing EDA on Cardio Dataset ---")
    cardio_df = load_cardio_dataset()

    print("\n--- Summary Statistics ---")
    summary = get_summary_statistics(cardio_df)
    print(summary)

    print("\n--- Column Types ---")
    num_cols, cat_cols = identify_column_types(cardio_df)
    print("Numerical Columns:", num_cols)
    print("Categorical Columns:", cat_cols)
    print("-" * 30)


import pandas as pd


def get_data_quality_report(df):
    """Generate a data quality report."""

    report = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Missing Percentage": (
            df.isnull().mean().values * 100
        ).round(2),
        "Unique Values": df.nunique().values
    })

    return report


def remove_duplicates(df):
    """Remove duplicate rows."""

    cleaned_df = df.drop_duplicates()

    return cleaned_df


def handle_missing_values(df, strategy="mean"):
    """Handle missing values."""

    cleaned_df = df.copy()

    for column in cleaned_df.columns:

        if cleaned_df[column].isnull().sum() > 0:

            if pd.api.types.is_numeric_dtype(cleaned_df[column]):

                if strategy == "mean":
                    cleaned_df[column] = cleaned_df[column].fillna(
                        cleaned_df[column].mean()
                    )

                elif strategy == "median":
                    cleaned_df[column] = cleaned_df[column].fillna(
                        cleaned_df[column].median()
                    )

                elif strategy == "zero":
                    cleaned_df[column] = cleaned_df[column].fillna(0)

            else:
                cleaned_df[column] = cleaned_df[column].fillna(
                    cleaned_df[column].mode().iloc[0]
                )

    return cleaned_df


def preprocess_data(df, strategy="mean"):
    """Perform complete data preprocessing."""

    cleaned_df = remove_duplicates(df)

    cleaned_df = handle_missing_values(
        cleaned_df, strategy
    )

    return cleaned_df

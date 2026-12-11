
import pandas as pd


def get_descriptive_statistics(df):
    """Generate descriptive statistics for numerical columns."""

    return df.describe()


def get_correlation_matrix(df):
    """Calculate correlation between numerical columns."""

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.empty:
        return pd.DataFrame()

    return numeric_df.corr()


def get_categorical_summary(df):
    """Generate summary for categorical columns."""

    categorical_df = df.select_dtypes(
        include=["object", "category"]
    )

    if categorical_df.empty:
        return pd.DataFrame()

    summary = []

    for column in categorical_df.columns:
        summary.append({
            "Column": column,
            "Unique Values": categorical_df[column].nunique(),
            "Most Frequent Value": (
                categorical_df[column].mode().iloc[0]
                if not categorical_df[column].mode().empty
                else "N/A"
            )
        })

    return pd.DataFrame(summary)


def get_outlier_summary(df):
    """Identify potential outliers using the IQR method."""

    numeric_df = df.select_dtypes(include="number")
    results = []

    for column in numeric_df.columns:

        q1 = numeric_df[column].quantile(0.25)
        q3 = numeric_df[column].quantile(0.75)

        iqr = q3 - q1

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        outliers = (
            (numeric_df[column] < lower_limit) |
            (numeric_df[column] > upper_limit)
        ).sum()

        results.append({
            "Column": column,
            "Outliers": int(outliers),
            "Lower Limit": lower_limit,
            "Upper Limit": upper_limit
        })

    return pd.DataFrame(results)


import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def train_ml_model(df, target_column):

    """Train a machine learning classification model."""

    if target_column not in df.columns:
        raise ValueError("Invalid target column.")

    data = df.dropna(subset=[target_column]).copy()

    if len(data) < 5:
        raise ValueError("Not enough rows to train the model.")

    X = data.drop(columns=[target_column])
    y = data[target_column]

    # Keep numerical input columns
    X = X.select_dtypes(include="number")

    if X.empty:
        raise ValueError("No numerical feature columns found.")

    if y.nunique() < 2:
        raise ValueError("Target column must contain at least two classes.")

    # Fill missing numerical values
    X = X.fillna(X.median())

    if X.isnull().any().any():
        raise ValueError("Some feature columns cannot be processed.")

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Evaluate model
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_
    )

    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
        output_dict=True
    )

    return model, accuracy, matrix, report, X.columns.tolist()

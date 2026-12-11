
from fastapi import FastAPI

app = FastAPI(
    title="Intelligent Data Analytics Copilot API",
    description="Backend API for the Data Analytics Copilot",
    version="1.0.0"
)

@app.get("/")
def home():
    return {
        "message": "Intelligent Data Analytics Copilot Backend is running!"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }

from pydantic import BaseModel

class DatasetRequest(BaseModel):
    data: list[dict]

@app.post("/dataset/summary")
def dataset_summary(request: DatasetRequest):
    data = request.data

    if not data:
        return {"message": "No dataset records received"}

    columns = list(data[0].keys())

    missing_values = {}

    for column in columns:
        missing_values[column] = sum(
            1 for row in data
            if row.get(column) is None or row.get(column) == ""
        )

    return {
        "total_rows": len(data),
        "total_columns": len(columns),
        "columns": columns,
        "missing_values": missing_values,
        "preview": data[:5]
    }
@app.post("/dataset/statistics")
def dataset_statistics(request: DatasetRequest):

    import pandas as pd

    df = pd.DataFrame(request.data)

    numeric_df = df.select_dtypes(include="number")

    if numeric_df.empty:
        return {"message": "No numerical columns found"}

    statistics = {}

    for column in numeric_df.columns:
        statistics[column] = {
            "mean": float(numeric_df[column].mean()),
            "minimum": float(numeric_df[column].min()),
            "maximum": float(numeric_df[column].max())
        }

    return {
        "statistics": statistics
    }

from pydantic import BaseModel
from typing import Optional


class ChartRequest(BaseModel):
    data: list[dict]
    chart_type: str
    x_column: str
    y_column: Optional[str] = None


@app.post("/dataset/chart-data")
def generate_chart_data(request: ChartRequest):

    import pandas as pd

    df = pd.DataFrame(request.data)

    x = request.x_column
    y = request.y_column
    chart_type = request.chart_type.lower()

    if x not in df.columns:
        return {"error": "Selected X column does not exist"}

    if y is not None and y not in df.columns:
        return {"error": "Selected Y column does not exist"}

    if chart_type == "histogram":

        result = {
            "chart_type": "histogram",
            "x": df[x].dropna().tolist()
        }

    elif chart_type == "bar":

        if y is None:
            return {"error": "Y column is required for bar chart"}

        grouped = (
            df.groupby(x)[y]
            .mean()
            .reset_index()
        )

        result = {
            "chart_type": "bar",
            "x": grouped[x].astype(str).tolist(),
            "y": grouped[y].tolist()
        }

    elif chart_type == "scatter":

        if y is None:
            return {"error": "Y column is required for scatter plot"}

        result = {
            "chart_type": "scatter",
            "x": df[x].tolist(),
            "y": df[y].tolist()
        }

    elif chart_type == "line":

        if y is None:
            return {"error": "Y column is required for line chart"}

        result = {
            "chart_type": "line",
            "x": df[x].tolist(),
            "y": df[y].tolist()
        }

    else:
        return {"error": "Unsupported chart type"}

    return result


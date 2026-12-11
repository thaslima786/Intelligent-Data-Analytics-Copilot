
import plotly.express as px


def create_visualization(df, chart_type, x_column, y_column=None):

    """Create interactive visualizations from uploaded data."""

    if chart_type == "Bar Chart":

        fig = px.bar(
            df,
            x=x_column,
            y=y_column,
            title="Interactive Bar Chart"
        )

    elif chart_type == "Scatter Plot":

        fig = px.scatter(
            df,
            x=x_column,
            y=y_column,
            title="Interactive Scatter Plot"
        )

    elif chart_type == "Line Chart":

        fig = px.line(
            df,
            x=x_column,
            y=y_column,
            title="Interactive Line Chart"
        )

    elif chart_type == "Box Plot":

        fig = px.box(
            df,
            x=x_column,
            y=y_column,
            title="Interactive Box Plot"
        )

    elif chart_type == "Histogram":

        fig = px.histogram(
            df,
            x=x_column,
            title="Interactive Histogram"
        )

    else:
        return None

    return fig

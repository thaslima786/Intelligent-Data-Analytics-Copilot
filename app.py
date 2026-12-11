
import requests
import streamlit as st
import pandas as pd
import plotly.express as px

# --------------------------------
# IMPORT PROJECT MODULES
# --------------------------------

from modules.preprocessing import (
    get_data_quality_report,
    preprocess_data
)

from modules.eda import (
    get_descriptive_statistics,
    get_correlation_matrix,
    get_categorical_summary,
    get_outlier_summary
)

from modules.ai_assistant import ask_ai_assistant
from modules.query_engine import execute_sql_query
from modules.ml_analytics import train_ml_model
from modules.visualization import create_visualization
from modules.report_generator import generate_pdf_report

from database.db import (
    initialize_database,
    save_analysis_record,
    get_analysis_history
)

# --------------------------------
# DATABASE INITIALIZATION
# --------------------------------

initialize_database()

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Intelligent Data Analytics Copilot",
    page_icon="📊",
    layout="wide"
)

# --------------------------------
# PROFESSIONAL DASHBOARD STYLING
# --------------------------------

st.markdown("""
<style>

[data-testid="stAppViewContainer"] {
    background-color: #f5f7fb;
}

h1 {
    color: #172554 !important;
}

h2, h3 {
    color: #1e3a8a !important;
}

[data-testid="stMetric"] {
    background-color: white !important;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #dbeafe;
}

.stButton button {
    background-color: #2563eb !important;
    color: white !important;
    border-radius: 8px;
}

[data-testid="stSidebar"] {
    background-color: #eff6ff !important;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------
# SIDEBAR AND NAVIGATION
# --------------------------------

st.sidebar.title("📊 Analytics Copilot")

try:
    response = requests.get(
        "https://intelligent-data-analytics-api.onrender.com/health",
        timeout=3
    )

    if response.status_code == 200:
        st.sidebar.success("FastAPI Backend Connected")
    else:
        st.sidebar.warning(
            "Backend is not responding correctly"
        )

except requests.exceptions.RequestException:
    st.sidebar.error("FastAPI Backend Disconnected")

st.sidebar.markdown("---")

selected_page = st.sidebar.radio(
    "Navigation",
    [
        "Dataset Upload",
        "Data Preprocessing",
        "Exploratory Data Analysis",
        "AI Data Assistant",
        "SQL Query Engine",
        "Machine Learning",
        "Data Visualization",
        "PDF Report",
        "Database History"
    ]
)

# --------------------------------
# APPLICATION HEADER
# --------------------------------

st.title("📊 Intelligent Data Analytics Copilot")

st.markdown("""
### Your AI-powered data exploration assistant

Upload a CSV or Excel dataset to explore its contents,
understand data quality, generate statistics, and visualize insights.
""")

st.divider()

# --------------------------------
# 1. DATASET UPLOAD
# --------------------------------

if selected_page == "Dataset Upload":
    st.header("1. Upload Your Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xlsx", "xls"]
)

df = None

if uploaded_file is not None:

    try:

        # Read uploaded dataset

        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        # --------------------------------
        # FASTAPI DATASET INTEGRATION
        # --------------------------------

        try:

            dataset_data = df.to_dict(orient="records")

            # Dataset Summary API

            api_response = requests.post(
                "https://intelligent-data-analytics-api.onrender.com/dataset/summary",
                json={"data": dataset_data},
                timeout=10
            )

            if api_response.status_code == 200:

                st.success(
                    "Dataset successfully analyzed by FastAPI!"
                )

                summary = api_response.json()

                st.subheader("📊 FastAPI Dataset Summary")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Total Rows",
                        summary["total_rows"]
                    )

                with col2:
                    st.metric(
                        "Total Columns",
                        summary["total_columns"]
                    )

                with col3:
                    total_missing = sum(
                        summary["missing_values"].values()
                    )

                    st.metric(
                        "Missing Values",
                        total_missing
                    )

                # --------------------------------
                # FASTAPI NUMERICAL STATISTICS
                # --------------------------------

                statistics_response = requests.post(
                    "https://intelligent-data-analytics-api.onrender.com/dataset/statistics",
                    json={"data": dataset_data},
                    timeout=10
                )

                if statistics_response.status_code == 200:

                    statistics_result = (
                        statistics_response.json()
                    )

                    st.subheader("📈 Numerical Statistics")

                    if "statistics" in statistics_result:

                        statistics_data = (
                            statistics_result["statistics"]
                        )

                        statistics_df = pd.DataFrame.from_dict(
                            statistics_data,
                            orient="index"
                        )

                        statistics_df.index.name = "Column Name"

                        statistics_df = (
                            statistics_df.reset_index()
                        )

                        statistics_df = statistics_df.round(3)

                        st.dataframe(
                            statistics_df,
                            use_container_width=True,
                            hide_index=True
                        )

                    else:

                        st.info("No numerical columns found.")

                else:

                    st.warning(
                        "Could not retrieve numerical statistics."
                    )

            else:

                st.warning(
                    "FastAPI could not analyze the dataset."
                )

        except requests.exceptions.RequestException as e:

            st.warning(
                f"Dataset API connection error: {e}"
            )

        # --------------------------------
        # DATASET OVERVIEW
        # --------------------------------

        st.success("Dataset uploaded successfully!")

        st.header("2. Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Rows", df.shape[0])

        with col2:
            st.metric("Total Columns", df.shape[1])

        with col3:
            st.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )

        # --------------------------------
        # DATA PREVIEW
        # --------------------------------

        st.header("3. Dataset Preview")

        st.dataframe(
            df.head(10),
            use_container_width=True
        )

        # --------------------------------
        # COLUMN INFORMATION
        # --------------------------------

        st.header("4. Column Information")

        column_info = pd.DataFrame({
            "Column Name": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isnull().sum().values,
            "Missing Percentage": (
                df.isnull().mean().values * 100
            ).round(2)
        })

        st.dataframe(
            column_info,
            use_container_width=True
        )

        # --------------------------------
        # DESCRIPTIVE STATISTICS
        # --------------------------------

        st.header("5. Descriptive Statistics")

        st.dataframe(
            df.describe(include="all").transpose(),
            use_container_width=True
        )

        # --------------------------------
        # MISSING VALUE ANALYSIS
        # --------------------------------

        st.header("6. Missing Value Analysis")

        missing_data = df.isnull().sum()

        missing_data = missing_data[
            missing_data > 0
        ]

        if not missing_data.empty:

            missing_df = missing_data.reset_index()

            missing_df.columns = [
                "Column",
                "Missing Values"
            ]

            fig = px.bar(
                missing_df,
                x="Column",
                y="Missing Values",
                title="Missing Values by Column"
            )
            st.plotly_chart(
                        fig,
                        width="stretch",
                        key="fastapi_generated_chart"
                    )

            st.success(
                        "Interactive chart displayed successfully!"
                    )
           



        else:

            st.info(
                "Great! No missing values found in this dataset."
            )

        # --------------------------------
        # BASIC DATA VISUALIZATION
        # --------------------------------

        st.header("7. Explore Your Data")

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_columns:

            selected_column = st.selectbox(
                "Select a numerical column",
                numeric_columns
            )

            fig = px.histogram(
                df,
                x=selected_column,
                title=f"Distribution of {selected_column}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "No numerical columns are available for a histogram."
            )

    except Exception as error:

        st.error(
            f"Unable to process this dataset: {error}"
        )

else:

    st.info(
        "Please upload a CSV or Excel file to get started."
    )

# --------------------------------
# 2. DATA PREPROCESSING
# --------------------------------

if (
    df is not None
    and selected_page == "Data Preprocessing"
):

    st.divider()

    st.header("8. Data Preprocessing")

    st.subheader("Data Quality Report")

    quality_report = get_data_quality_report(df)

    st.dataframe(
        quality_report,
        use_container_width=True
    )

    strategy = st.selectbox(
        "Select missing value strategy",
        ["mean", "median", "zero"]
    )

    if st.button("Clean Dataset"):

        cleaned_df = preprocess_data(
            df,
            strategy
        )

        st.success(
            "Dataset cleaned successfully!"
        )

        st.subheader("Cleaned Dataset Preview")

        st.dataframe(
            cleaned_df.head(),
            use_container_width=True
        )

        st.write("Original Rows:", len(df))
        st.write("Cleaned Rows:", len(cleaned_df))

        csv = cleaned_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Cleaned Dataset",
            data=csv,
            file_name="cleaned_dataset.csv",
            mime="text/csv"
        )

# --------------------------------
# 3. EXPLORATORY DATA ANALYSIS
# --------------------------------

if (
    df is not None
    and selected_page == "Exploratory Data Analysis"
):

    st.divider()

    st.header(
        "9. Exploratory Data Analysis (EDA)"
    )

    st.subheader("1. Descriptive Statistics")

    eda_stats = get_descriptive_statistics(df)

    st.dataframe(
        eda_stats,
        use_container_width=True
    )

    st.subheader("2. Correlation Analysis")

    correlation = get_correlation_matrix(df)

    if not correlation.empty:

        fig = px.imshow(
            correlation,
            text_auto=True,
            color_continuous_scale="RdBu",
            title="Feature Correlation Heatmap"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:

        st.info(
            "No numerical columns available for correlation analysis."
        )

    st.subheader("3. Categorical Data Summary")

    categorical_summary = get_categorical_summary(df)

    if not categorical_summary.empty:

        st.dataframe(
            categorical_summary,
            use_container_width=True
        )

    else:

        st.info("No categorical columns found.")

    st.subheader("4. Outlier Detection")

    outlier_summary = get_outlier_summary(df)

    if not outlier_summary.empty:

        st.dataframe(
            outlier_summary,
            use_container_width=True
        )

    else:

        st.info(
            "No numerical columns available for outlier detection."
        )

# --------------------------------
# 4. AI-POWERED DATA ASSISTANT
# --------------------------------

if (
    df is not None
    and selected_page == "AI Data Assistant"
):

    st.divider()

    st.header("10. AI-Powered Data Assistant")

    st.write(
        "Ask questions about your uploaded dataset."
    )

    user_question = st.text_input(
        "Enter your question",
        placeholder="Example: What is the average sepal length?"
    )

    if st.button("Ask AI Assistant"):

        if user_question.strip():

            with st.spinner(
                "AI is analyzing your question..."
            ):

                answer = ask_ai_assistant(
                    user_question,
                    df
                )

            st.subheader("AI Assistant Response")

            st.write(answer)

        else:

            st.warning(
                "Please enter a question."
            )

# --------------------------------
# 5. SQL QUERY ENGINE
# --------------------------------

if (
    df is not None
    and selected_page == "SQL Query Engine"
):

    st.divider()

    st.header(
        "11. SQL-Based Dataset Query Engine"
    )

    st.info(
        "Use the table name: dataset"
    )

    sql_query = st.text_area(
        "Enter your SQL query",
        value="SELECT * FROM dataset LIMIT 10;",
        height=120
    )

    if st.button("Execute SQL Query"):

        with st.spinner("Executing SQL query..."):

            result, error = execute_sql_query(
                df,
                sql_query
            )

        if error:

            st.error(error)

        else:

            st.success(
                "SQL query executed successfully!"
            )

            st.dataframe(
                result,
                use_container_width=True
            )

            st.write(
                "Total Result Rows:",
                len(result)
            )

            csv = result.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Query Results",
                data=csv,
                file_name="sql_query_results.csv",
                mime="text/csv"
            )

# --------------------------------
# 6. MACHINE LEARNING
# --------------------------------

if (
    df is not None
    and selected_page == "Machine Learning"
):

    st.divider()

    st.header("12. Machine Learning Analytics")

    target_column = st.selectbox(
        "Select the target column",
        df.columns,
        key="ml_target_column"
    )

    if st.button("Train Machine Learning Model"):

        try:

            with st.spinner(
                "Training machine learning model..."
            ):

                (
                    model,
                    accuracy,
                    matrix,
                    report,
                    features
                ) = train_ml_model(
                    df,
                    target_column
                )

            st.success(
                "Machine learning model trained successfully!"
            )

            st.metric(
                "Model Accuracy",
                f"{accuracy * 100:.2f}%"
            )

            st.subheader("Confusion Matrix")

            st.dataframe(
                pd.DataFrame(matrix),
                use_container_width=True
            )

            st.subheader("Classification Report")

            st.dataframe(
                pd.DataFrame(report).transpose(),
                use_container_width=True
            )

        except Exception as error:

            st.error(
                f"Model training failed: {error}"
            )

# --------------------------------
# 7. DATA VISUALIZATION

# --------------------------------
# 7. FASTAPI-POWERED DATA VISUALIZATION
# --------------------------------

if (
    df is not None
    and selected_page == "Data Visualization"
):

    st.divider()

    st.header("13. Interactive Data Visualization")

    st.write(
        "Generate interactive charts using the FastAPI backend."
    )

    chart_type = st.selectbox(
        "Select Chart Type",
        [
            "Bar Chart",
            "Scatter Plot",
            "Line Chart",
            "Histogram"
        ]
    )

    x_column = st.selectbox(
        "Select X-axis Column",
        df.columns,
        key="fastapi_chart_x"
    )

    y_column = None

    if chart_type != "Histogram":

        numeric_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if numeric_columns:

            y_column = st.selectbox(
                "Select Y-axis Column",
                numeric_columns,
                key="fastapi_chart_y"
            )

        else:

            st.warning(
                "No numerical columns available."
            )

    if st.button("Generate Chart"):

        try:

            dataset_data = df.to_dict(
                orient="records"
            )

            chart_type_api = {
                "Bar Chart": "bar",
                "Scatter Plot": "scatter",
                "Line Chart": "line",
                "Histogram": "histogram"
            }

            chart_response = requests.post(
                "https://intelligent-data-analytics-api.onrender.com/dataset/chart-data",
                json={
                    "data": dataset_data,
                    "chart_type": chart_type_api[chart_type],
                    "x_column": x_column,
                    "y_column": y_column
                },
                timeout=15
            )

            if chart_response.status_code == 200:

                chart_data = chart_response.json()

                if "error" in chart_data:

                    st.error(chart_data["error"])

                else:

                    st.success(
                        "Chart data received successfully from FastAPI!"
                    )

                    if chart_type == "Bar Chart":

                        fig = px.bar(
                            x=chart_data["x"],
                            y=chart_data["y"],
                            labels={
                                "x": x_column,
                                "y": f"Average {y_column}"
                            },
                            title="FastAPI Bar Chart"
                        )

                    elif chart_type == "Scatter Plot":

                        fig = px.scatter(
                            x=chart_data["x"],
                            y=chart_data["y"],
                            labels={
                                "x": x_column,
                                "y": y_column
                            },
                            title="FastAPI Scatter Plot"
                        )

                    elif chart_type == "Line Chart":

                        fig = px.line(
                            x=chart_data["x"],
                            y=chart_data["y"],
                            labels={
                                "x": x_column,
                                "y": y_column
                            },
                            title="FastAPI Line Chart"
                        )

                    else:

                        fig = px.histogram(
                            x=chart_data["x"],
                            labels={
                                "x": x_column
                            },
                            title="FastAPI Histogram"
                        )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

            else:

                st.error(
                    f"FastAPI chart request failed: "
                    f"{chart_response.status_code}"
                )

        except requests.exceptions.RequestException as error:

            st.error(
                f"Backend connection error: {error}"
            )

        except Exception as error:

            st.error(
                f"Chart generation error: {error}"
            )


# --------------------------------
# 8. PDF REPORT
# --------------------------------

if (
    df is not None
    and selected_page == "PDF Report"
):

    st.divider()

    st.header(
        "14. Automated PDF Report Generation"
    )

    st.write(
        "Generate and download a PDF report of your dataset analysis."
    )

    if st.button("Generate PDF Report"):

        try:

            pdf_report = generate_pdf_report(df)

            st.success(
                "PDF report generated successfully!"
            )

            st.download_button(
                label="Download PDF Report",
                data=pdf_report,
                file_name="data_analysis_report.pdf",
                mime="application/pdf"
            )

        except Exception as error:

            st.error(
                f"PDF report generation failed: {error}"
            )

# --------------------------------
# 9. DATABASE HISTORY
# --------------------------------

if selected_page == "Database History":

    st.divider()

    st.header("15. Database Integration")

    st.write(
        "Save and view your previous dataset analysis history."
    )

    if df is not None and uploaded_file is not None:

        if st.button("Save Analysis to Database"):

            try:

                save_analysis_record(
                    uploaded_file.name,
                    df
                )

                st.success(
                    "Analysis saved successfully!"
                )

            except Exception as error:

                st.error(
                    f"Database error: {error}"
                )

    st.subheader("Analysis History")

    try:

        history = get_analysis_history()

        if history:

            history_df = pd.DataFrame(
                history,
                columns=[
                    "ID",
                    "Filename",
                    "Total Rows",
                    "Total Columns",
                    "Missing Values",
                    "Created At"
                ]
            )

            st.dataframe(
                history_df,
                use_container_width=True
            )

        else:

            st.info(
                "No analysis history available yet."
            )

    except Exception as error:

        st.error(
            f"Unable to load history: {error}"
        )

# --------------------------------
# APPLICATION FOOTER
# --------------------------------

st.divider()

st.caption(
    "Intelligent Data Analytics Copilot | Final Year Project"
)

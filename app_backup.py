
import streamlit as st
import pandas as pd
import plotly.express as px

# --------------------------------
# PAGE CONFIGURATION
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
initialize_database()

st.set_page_config(
    page_title="Intelligent Data Analytics Copilot",
    page_icon="📊",
    layout="wide"
)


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

st.sidebar.title("📊 Analytics Copilot")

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
# PROFESSIONAL DASHBOARD STYLING
# --------------------------------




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
# DATASET UPLOAD
# --------------------------------

st.header("1. Upload Your Dataset")

uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is not None:

    try:
        # Read uploaded dataset
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.success("Dataset uploaded successfully!")

        # --------------------------------
        # DATASET OVERVIEW
        # --------------------------------

        st.header("2. Dataset Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Rows", df.shape[0])

        with col2:
            st.metric("Total Columns", df.shape[1])

        with col3:
            st.metric("Missing Values", int(df.isnull().sum().sum()))

        # --------------------------------
        # DATA PREVIEW
        # --------------------------------

        st.header("3. Dataset Preview")

        st.dataframe(df.head(10), use_container_width=True)

        # --------------------------------
        # DATA TYPES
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

        st.dataframe(column_info, use_container_width=True)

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
        missing_data = missing_data[missing_data > 0]

        if not missing_data.empty:

            missing_df = missing_data.reset_index()
            missing_df.columns = ["Column", "Missing Values"]

            fig = px.bar(
                missing_df,
                x="Column",
                y="Missing Values",
                title="Missing Values by Column"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("Great! No missing values found in this dataset.")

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

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("No numerical columns are available for a histogram.")

    except Exception as error:
        st.error(f"Unable to process this dataset: {error}")

else:
    st.info("Please upload a CSV or Excel file to get started.")

st.divider()

st.caption("Intelligent Data Analytics Copilot | Final Year Project")

# --------------------------------
# 2. DATA PREPROCESSING
# --------------------------------

if uploaded_file is not None:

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

        cleaned_df = preprocess_data(df, strategy)

        st.success("Dataset cleaned successfully!")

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
# 9. EXPLORATORY DATA ANALYSIS
# --------------------------------

if uploaded_file is not None:

    st.divider()
    st.header("9. Exploratory Data Analysis (EDA)")

    # Descriptive Statistics
    st.subheader("1. Descriptive Statistics")

    eda_stats = get_descriptive_statistics(df)

    st.dataframe(
        eda_stats,
        use_container_width=True
    )

    # Correlation Analysis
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
        st.info("No numerical columns available for correlation analysis.")

    # Categorical Summary
    st.subheader("3. Categorical Data Summary")

    categorical_summary = get_categorical_summary(df)

    if not categorical_summary.empty:
        st.dataframe(
            categorical_summary,
            use_container_width=True
        )
    else:
        st.info("No categorical columns found.")

    # Outlier Detection
    st.subheader("4. Outlier Detection")

    outlier_summary = get_outlier_summary(df)

    if not outlier_summary.empty:
        st.dataframe(
            outlier_summary,
            use_container_width=True
        )
    else:
        st.info("No numerical columns available for outlier detection.")

# --------------------------------
# 10. AI-POWERED DATA ASSISTANT
# --------------------------------

if uploaded_file is not None:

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

            with st.spinner("AI is analyzing your question..."):

                answer = ask_ai_assistant(
                    user_question,
                    df
                )

            st.subheader("AI Assistant Response")

            st.write(answer)

        else:
            st.warning("Please enter a question.")

# --------------------------------
# 11. SQL-BASED DATA QUERY ENGINE
# --------------------------------

if uploaded_file is not None:

    st.divider()

    st.header("11. SQL-Based Dataset Query Engine")

    st.write(
        "Run SQL queries on your uploaded dataset."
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
            st.success("SQL query executed successfully!")

            st.subheader("Query Results")

            st.dataframe(
                result,
                use_container_width=True
            )

            st.write("Total Result Rows:", len(result))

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
# 12. MACHINE LEARNING ANALYTICS
# --------------------------------

if uploaded_file is not None:

    st.divider()

    st.header("12. Machine Learning Analytics")

    st.write(
        "Train a machine learning model using your uploaded dataset."
    )

    target_column = st.selectbox(
        "Select the target column",
        df.columns,
        key="ml_target_column"
    )

    if st.button("Train Machine Learning Model"):

        try:

            with st.spinner("Training machine learning model..."):

                model, accuracy, matrix, report, features = train_ml_model(
                    df,
                    target_column
                )

            st.success("Machine learning model trained successfully!")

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

            st.error(f"Model training failed: {error}")

# --------------------------------
# 13. INTERACTIVE DATA VISUALIZATION
# --------------------------------

if uploaded_file is not None:

    st.divider()

    st.header("13. Interactive Data Visualization")

    st.write("Create interactive charts from your dataset.")

    chart_type = st.selectbox(
        "Select Chart Type",
        [
            "Bar Chart",
            "Scatter Plot",
            "Line Chart",
            "Box Plot",
            "Histogram"
        ]
    )

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    x_column = st.selectbox(
        "Select X-axis Column",
        df.columns,
        key="chart_x"
    )

    y_column = None

    if chart_type != "Histogram":

        if numeric_columns:

            y_column = st.selectbox(
                "Select Y-axis Column",
                numeric_columns,
                key="chart_y"
            )

        else:
            st.warning("No numerical columns available.")
            st.stop()

    if st.button("Generate Chart"):

        try:

            fig = create_visualization(
                df,
                chart_type,
                x_column,
                y_column
            )

            if fig is not None:

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.success("Chart generated successfully!")

        except Exception as error:

            st.error(f"Chart generation failed: {error}")

# --------------------------------
# 14. AUTOMATED PDF REPORT GENERATION
# --------------------------------

if uploaded_file is not None:

    st.divider()

    st.header("14. Automated PDF Report Generation")

    st.write(
        "Generate and download a PDF report of your dataset analysis."
    )

    if st.button("Generate PDF Report"):

        try:

            pdf_report = generate_pdf_report(df)

            st.success("PDF report generated successfully!")

            st.download_button(
                label="Download PDF Report",
                data=pdf_report,
                file_name="data_analysis_report.pdf",
                mime="application/pdf"
            )

        except Exception as error:

            st.error(f"PDF report generation failed: {error}")

# --------------------------------
# 15. DATABASE INTEGRATION
# --------------------------------

st.divider()

st.header("15. Database Integration")

st.write("Save and view your previous dataset analysis history.")

if uploaded_file is not None:

    if st.button("Save Analysis to Database"):

        try:

            save_analysis_record(
                uploaded_file.name,
                df
            )

            st.success("Analysis saved successfully!")

        except Exception as error:

            st.error(f"Database error: {error}")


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

        st.info("No analysis history available yet.")

except Exception as error:

    st.error(f"Unable to load history: {error}")








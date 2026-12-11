# 📊 Intelligent Data Analytics Copilot

An AI-powered data analytics web application that helps users upload datasets, clean data, perform exploratory data analysis, generate visualizations, ask questions using AI, and create PDF reports.

## 🚀 Features

- **Dataset Upload:** Upload CSV and Excel files.
- **Data Preprocessing:** Clean and prepare datasets.
- **Exploratory Data Analysis:** Generate descriptive statistics, correlation analysis, and outlier summaries.
- **AI-Powered Assistant:** Ask questions about datasets using Google Gemini.
- **SQL Query Engine:** Analyze datasets using SQL queries.
- **Machine Learning:** Perform predictive analytics.
- **Interactive Visualizations:** Generate interactive charts using Plotly.
- **PDF Report Generation:** Generate downloadable analysis reports.
- **Database Integration:** Save and view previous analysis history.
- **REST API:** Connect the Streamlit frontend with a FastAPI backend.

## 🛠️ Technologies Used

- Python
- Streamlit
- FastAPI
- Pandas
- NumPy
- Plotly
- Scikit-learn
- Google Gemini API
- DuckDB
- SQLite
- ReportLab

## 🏗️ Project Architecture

- `app.py` – Streamlit frontend
- `backend/` – FastAPI backend
- `modules/` – Data analytics and AI modules
- `database/` – Database integration
- `utils/` – Helper functions
- `reports/` – Generated PDF reports

## 🌐 Deployment

- Frontend: Streamlit Community Cloud
- Backend: Render

Backend API: https://intelligent-data-analytics-api.onrender.com

API Documentation: https://intelligent-data-analytics-api.onrender.com/docs

## ⚙️ Run Locally

1. Clone the repository:

   `git clone https://github.com/thaslima786/Intelligent-Data-Analytics-Copilot.git`

2. Open the project folder:

   `cd Intelligent-Data-Analytics-Copilot`

3. Install dependencies:

   `pip install -r requirements.txt`

4. Configure your Gemini API key in your local `.env` file.

5. Start the FastAPI backend:

   `uvicorn backend.main:app --reload`

6. Start Streamlit in another terminal:

   `streamlit run app.py`

## 🔐 Security

Keep API keys and sensitive configuration in environment variables or Streamlit Secrets. Never upload `.env` files or API keys to GitHub.

## 👩‍💻 Author

**Thasleema**

GitHub: https://github.com/thaslima786

## 📌 Project Status

Successfully deployed with Streamlit frontend and FastAPI backend.


import os
from dotenv import load_dotenv
from google import genai
import streamlit as st

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY") or st.secrets.get("GEMINI_API_KEY")


def ask_ai_assistant(question, df):

    if not API_KEY:
        return "Gemini API key not found. Check your .env file."

    try:
        client = genai.Client(api_key=API_KEY)

        dataset_info = df.head(10).to_string()
        statistics = df.describe(include="all").to_string()

        prompt = f"""
        You are an intelligent data analytics assistant.

        Dataset columns:
        {list(df.columns)}

        Dataset preview:
        {dataset_info}

        Dataset statistics:
        {statistics}

        User question:
        {question}

        Give a clear, beginner-friendly answer.
        Use only the available dataset information.
        """

        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        return response.text

    except Exception as error:
        return f"AI Assistant Error: {error}"

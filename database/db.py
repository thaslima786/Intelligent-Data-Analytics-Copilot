
import sqlite3
import os
from datetime import datetime


# Database file location
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "analytics.db")


def get_connection():

    """Create a database connection."""

    return sqlite3.connect(DB_PATH)


def initialize_database():

    """Create the analysis history table."""

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS analysis_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            total_rows INTEGER,
            total_columns INTEGER,
            missing_values INTEGER,
            created_at TEXT
        )
    """)

    connection.commit()
    connection.close()


def save_analysis_record(filename, df):

    """Save dataset analysis information."""

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO analysis_history (
            filename,
            total_rows,
            total_columns,
            missing_values,
            created_at
        )
        VALUES (?, ?, ?, ?, ?)
    """, (
        filename,
        len(df),
        len(df.columns),
        int(df.isnull().sum().sum()),
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    connection.commit()
    connection.close()


def get_analysis_history():

    """Retrieve previous analysis records."""

    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT * FROM analysis_history
        ORDER BY id DESC
    """)

    records = cursor.fetchall()

    connection.close()

    return records

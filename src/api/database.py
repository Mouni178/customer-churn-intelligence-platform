import sqlite3
from pathlib import Path

# Database location
BASE_DIR = Path(__file__).resolve().parents[2]
DATABASE_PATH = BASE_DIR / "data" / "prediction_history.db"


def get_connection():
    """Create a database connection."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DATABASE_PATH)


def create_table():
    """Create prediction history table if it doesn't exist."""
    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prediction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            churn_probability REAL NOT NULL,
            risk_category TEXT NOT NULL,
            recommendation TEXT NOT NULL
        )
    """)

    connection.commit()
    connection.close()


def save_prediction(churn_probability, risk_category, recommendation):
    """Save a customer prediction."""
    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        INSERT INTO prediction_history (
            churn_probability,
            risk_category,
            recommendation
        )
        VALUES (?, ?, ?)
    """, (
        churn_probability,
        risk_category,
        recommendation
    ))

    connection.commit()
    connection.close()


def get_prediction_history():
    """Retrieve all prediction records."""
    connection = get_connection()

    cursor = connection.cursor()

    cursor.execute("""
        SELECT
            id,
            prediction_date,
            churn_probability,
            risk_category,
            recommendation
        FROM prediction_history
        ORDER BY prediction_date DESC
    """)

    records = cursor.fetchall()

    connection.close()

    return records
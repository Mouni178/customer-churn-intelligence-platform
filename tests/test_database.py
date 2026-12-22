import pytest

from src.api import database


@pytest.fixture
def test_database(tmp_path, monkeypatch):
    test_db_path = tmp_path / "test_prediction_history.db"

    monkeypatch.setattr(
        database,
        "DATABASE_PATH",
        test_db_path
    )

    database.create_table()

    return test_db_path


def test_create_table(test_database):
    connection = database.get_connection()

    cursor = connection.cursor()

    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )

    tables = cursor.fetchall()

    connection.close()

    assert ("prediction_history",) in tables


def test_save_prediction(test_database):
    database.save_prediction(
        churn_probability=0.85,
        risk_category="HIGH",
        recommendation="Prioritize retention outreach."
    )

    history = database.get_prediction_history()

    assert len(history) == 1
    assert history[0][2] == 0.85
    assert history[0][3] == "HIGH"


def test_prediction_history_structure(test_database):
    database.save_prediction(
        churn_probability=0.25,
        risk_category="LOW",
        recommendation="Continue regular engagement."
    )

    history = database.get_prediction_history()

    assert len(history[0]) == 5